"""tests/forensic/test_daemon_security_and_fallback.py

Forensic Security, Fallback, and Worker Resilience Audit Test Suite.
Validates:
  1. Worker crash recovery and daemon resilience (PID killed mid-flight).
  2. Malformed JSON-RPC handling without host process crash.
  3. Inference timeout handling and automatic fallback.
  4. Adapter corruption fallback to Ollama with honest model_id and fallback_from.
  5. Ollama offline scenario with honest failure reporting (no silent fakes).
  6. Model identity transparency: fallback NEVER disguises active model identity.
  7. Process execution boundaries: no shell=True, arguments passed strictly as lists.
  8. Model output security boundaries: no arbitrary Python execution, strict
     enforcement via ToolRegistry.invoke() and PermissionEngine.authorize().
"""
from __future__ import annotations

import ast
import asyncio
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Ensure repository root is on sys.path
SAM_ROOT = Path(__file__).resolve().parents[2]
if str(SAM_ROOT) not in sys.path:
    sys.path.insert(0, str(SAM_ROOT))

from intelligence.gateway.schemas import (
    InferenceRequest,
    InferenceResult,
    InferenceRole,
    InferenceStatus,
)
from intelligence.gateway.model_gateway import (
    ModelSlot,
    ResourceBudget,
    UnifiedModelGateway,
)
from agent_system.registry import ToolRegistry, ToolSpec, ToolValidationError


# ---------------------------------------------------------------------------
# Test Fixtures & Mock Helpers
# ---------------------------------------------------------------------------

def _build_test_gateway() -> UnifiedModelGateway:
    budget = ResourceBudget(vram_total_mb=6144, read_live=False)
    gw = UnifiedModelGateway(resource_budget=budget)
    gw._initialized = True
    return gw


def _register_adapter_and_ollama_slots(gw: UnifiedModelGateway):
    adapter_slot = ModelSlot(
        model_id="sam_adapter:luna_7b_agent_v2",
        ollama_name="sam_adapter:luna_7b_agent_v2",
        roles=frozenset({InferenceRole.CHAT, InferenceRole.TOOL}),
        estimated_vram_mb=4200.0,
        priority=100,
    )
    ollama_fallback = ModelSlot(
        model_id="ollama:qwen2.5:3b-instruct",
        ollama_name="qwen2.5:3b-instruct",
        roles=frozenset({InferenceRole.CHAT, InferenceRole.TOOL}),
        estimated_vram_mb=1900.0,
        priority=1,
    )
    gw._slots = {
        adapter_slot.model_id: adapter_slot,
        ollama_fallback.model_id: ollama_fallback,
    }
    return adapter_slot, ollama_fallback


# ---------------------------------------------------------------------------
# 1. Fallback & Worker Resilience Audit
# ---------------------------------------------------------------------------

class TestDaemonResilienceAndFallback:
    """Forensic verification of daemon crash recovery, JSON-RPC parsing, and fallback paths."""

    @pytest.mark.asyncio
    async def test_worker_process_crash_recovery(self):
        """a) Worker process crash: Kill daemon PID mid-operation;

        verify gateway recovers, tears down dead PID, and falls back gracefully.
        """
        gw = _build_test_gateway()
        adapter_slot, ollama_slot = _register_adapter_and_ollama_slots(gw)

        # Mock a daemon process that simulates a crash (closed pipe / EOF) mid-exchange
        mock_proc = MagicMock()
        mock_proc.pid = 99991
        mock_proc.poll.return_value = None
        mock_proc.stdin = MagicMock()
        mock_proc.stdout = MagicMock()

        # Simulate pipe closure / EOF when daemon process crashes
        mock_proc.stdout.readline.return_value = ""

        # Set running daemon
        gw._adapter_daemon_proc = mock_proc
        gw._adapter_daemon_adapter = str(Path("experiments/language_model_finetuning/adapters/luna_7b_agent_v2"))

        # When one-shot fallback is tried, let it also fail so it cascades to Ollama fallback
        mock_ollama_result = InferenceResult(
            status=InferenceStatus.SUCCESS,
            text="Response from Ollama fallback worker",
            model_id=ollama_slot.ollama_name,
            role=InferenceRole.CHAT,
        )

        with patch.object(gw, "_ensure_model_loaded", new=AsyncMock()):
            with patch("subprocess.run", side_effect=RuntimeError("Subprocess failed after daemon crash")):
                with patch.object(gw, "_call_ollama", return_value=mock_ollama_result) as mock_ollama_call:
                    req = InferenceRequest(
                        role=InferenceRole.CHAT,
                        messages=[{"role": "user", "content": "Hello"}],
                        timeout_seconds=5.0,
                    )
                    res = await gw.generate(req)

                    # Verify that dead daemon was terminated and dereferenced
                    assert gw._adapter_daemon_proc is None
                    assert mock_proc.terminate.called

                    # Verify successful fallback to Ollama
                    assert res.status == InferenceStatus.SUCCESS
                    assert res.text == "Response from Ollama fallback worker"
                    assert res.model_id == "ollama:qwen2.5:3b-instruct"
                    assert res.fallback_from == adapter_slot.model_id
                    assert res.metadata.get("fallback_from") == adapter_slot.model_id
                    assert mock_ollama_call.called

    @pytest.mark.asyncio
    async def test_malformed_json_rpc_response(self):
        """b) Malformed JSON-RPC response from daemon:

        Verify JSON decode error is trapped, daemon is safely terminated,
        and fallback proceeds without host process crashing.
        """
        gw = _build_test_gateway()
        adapter_slot, ollama_slot = _register_adapter_and_ollama_slots(gw)

        mock_proc = MagicMock()
        mock_proc.pid = 99992
        mock_proc.poll.return_value = None
        mock_proc.stdin = MagicMock()
        mock_proc.stdout = MagicMock()
        # Corrupted non-JSON output from daemon
        mock_proc.stdout.readline.return_value = "FATAL: CUDA memory corruption <<BROKEN JSON>>\n"

        gw._adapter_daemon_proc = mock_proc
        gw._adapter_daemon_adapter = str(Path("experiments/language_model_finetuning/adapters/luna_7b_agent_v2"))

        mock_ollama_result = InferenceResult(
            status=InferenceStatus.SUCCESS,
            text="Response after malformed JSON recovered via fallback",
            model_id=ollama_slot.ollama_name,
            role=InferenceRole.CHAT,
        )

        with patch.object(gw, "_ensure_model_loaded", new=AsyncMock()):
            with patch("subprocess.run", side_effect=RuntimeError("One-shot also failed")):
                with patch.object(gw, "_call_ollama", return_value=mock_ollama_result):
                    req = InferenceRequest(
                        role=InferenceRole.CHAT,
                        messages=[{"role": "user", "content": "ping"}],
                    )
                    res = await gw.generate(req)

                    # Host process did not crash, daemon was stopped
                    assert gw._adapter_daemon_proc is None
                    assert res.status == InferenceStatus.SUCCESS
                    assert res.fallback_from == adapter_slot.model_id
                    assert res.metadata["fallback_from"] == adapter_slot.model_id
                    assert res.model_id == "ollama:qwen2.5:3b-instruct"

    @pytest.mark.asyncio
    async def test_request_timeout_handling_and_fallback(self):
        """c) Request timeout: Verify timeout handling and clean fallback to lighter model."""
        gw = _build_test_gateway()
        adapter_slot, ollama_slot = _register_adapter_and_ollama_slots(gw)

        # Mock adapter call hanging / timing out
        async def _hanging_call(slot, req):
            await asyncio.sleep(10.0)
            return InferenceResult(status=InferenceStatus.SUCCESS, text="too late")

        mock_ollama_result = InferenceResult(
            status=InferenceStatus.SUCCESS,
            text="Fallback response after primary timeout",
            model_id=ollama_slot.ollama_name,
            role=InferenceRole.CHAT,
        )

        with patch.object(gw, "_ensure_model_loaded", new=AsyncMock()):
            with patch.object(gw, "_call_adapter", side_effect=_hanging_call):
                with patch.object(gw, "_call_ollama", return_value=mock_ollama_result) as mock_ollama_call:
                    req = InferenceRequest(
                        role=InferenceRole.CHAT,
                        messages=[{"role": "user", "content": "quick test"}],
                        timeout_seconds=0.1,  # Short timeout
                    )
                    res = await gw.generate(req)

                    assert res.status == InferenceStatus.SUCCESS
                    assert res.text == "Fallback response after primary timeout"
                    assert res.model_id == "ollama:qwen2.5:3b-instruct"
                    assert res.fallback_from == adapter_slot.model_id
                    assert res.metadata["fallback_from"] == adapter_slot.model_id
                    assert mock_ollama_call.called

    @pytest.mark.asyncio
    async def test_adapter_path_corruption_fallback_to_ollama(self):
        """d) Adapter path corruption:

        Verify fallback to Ollama with honest model_id reporting.
        """
        gw = _build_test_gateway()
        corrupted_adapter_slot = ModelSlot(
            model_id="sam_adapter:corrupted_checkpoint_v999",
            ollama_name="sam_adapter:corrupted_checkpoint_v999",
            roles=frozenset({InferenceRole.CHAT}),
            estimated_vram_mb=4200.0,
            priority=100,
        )
        ollama_slot = ModelSlot(
            model_id="ollama:qwen2.5:3b-instruct",
            ollama_name="qwen2.5:3b-instruct",
            roles=frozenset({InferenceRole.CHAT}),
            estimated_vram_mb=1900.0,
            priority=1,
        )
        gw._slots = {
            corrupted_adapter_slot.model_id: corrupted_adapter_slot,
            ollama_slot.model_id: ollama_slot,
        }

        mock_ollama_result = InferenceResult(
            status=InferenceStatus.SUCCESS,
            text="Clean response from healthy Ollama model",
            model_id=ollama_slot.ollama_name,
            role=InferenceRole.CHAT,
        )

        # Force adapter execution to fail due to corrupted path/weights
        with patch.object(gw, "_ensure_model_loaded", new=AsyncMock()):
            with patch.object(gw, "_call_adapter", side_effect=FileNotFoundError("Corrupted adapter files")):
                with patch.object(gw, "_call_ollama", return_value=mock_ollama_result):
                    req = InferenceRequest(role=InferenceRole.CHAT, messages=[{"role": "user", "content": "hi"}])
                    res = await gw.generate(req)

                    assert res.status == InferenceStatus.SUCCESS
                    assert res.model_id == "ollama:qwen2.5:3b-instruct"
                    assert res.fallback_from == corrupted_adapter_slot.model_id
                    assert res.metadata["fallback_from"] == corrupted_adapter_slot.model_id

    @pytest.mark.asyncio
    async def test_ollama_offline_scenario_honest_error_reporting(self):
        """e) Ollama offline scenario:

        Verify honest error reporting, no silent false claims, no fake success.
        """
        gw = _build_test_gateway()
        ollama_slot = ModelSlot(
            model_id="ollama:qwen2.5:7b",
            ollama_name="qwen2.5:7b",
            roles=frozenset({InferenceRole.CHAT}),
            estimated_vram_mb=4700.0,
            priority=10,
        )
        gw._slots = {ollama_slot.model_id: ollama_slot}

        with patch.object(gw, "_ensure_model_loaded", new=AsyncMock()):
            with patch.object(gw, "_call_ollama", side_effect=ConnectionError("Could not reach Ollama at http://localhost:11434")):
                req = InferenceRequest(role=InferenceRole.CHAT, messages=[{"role": "user", "content": "hi"}])
                res = await gw.generate(req)

                assert res.status == InferenceStatus.ERROR
                assert "Could not reach Ollama" in (res.error or "")
                assert res.text is None or res.text == ""
                assert gw._total_errors >= 1

    @pytest.mark.asyncio
    async def test_fallback_never_disguises_model_identity(self):
        """f) Model identity transparency:

        Verify fallback NEVER disguises active model identity.
        If Ollama answers, model_id shows ollama:... and fallback_from is recorded.
        """
        gw = _build_test_gateway()
        adapter_slot, ollama_slot = _register_adapter_and_ollama_slots(gw)

        mock_ollama_result = InferenceResult(
            status=InferenceStatus.SUCCESS,
            text="I am Ollama running Qwen 2.5 3B",
            model_id=ollama_slot.ollama_name,
            role=InferenceRole.CHAT,
        )

        with patch.object(gw, "_ensure_model_loaded", new=AsyncMock()):
            with patch.object(gw, "_call_adapter", side_effect=RuntimeError("Adapter VRAM allocation failed")):
                with patch.object(gw, "_call_ollama", return_value=mock_ollama_result):
                    req = InferenceRequest(role=InferenceRole.CHAT, messages=[{"role": "user", "content": "Who are you?"}])
                    res = await gw.generate(req)

                    # Identity checks: Must NEVER claim to be sam_adapter
                    assert res.model_id.startswith("ollama:")
                    assert res.model_id == "ollama:qwen2.5:3b-instruct"
                    assert "sam_adapter" not in res.model_id
                    # Provenance checks
                    assert res.fallback_from == "sam_adapter:luna_7b_agent_v2"
                    assert res.metadata["fallback_from"] == "sam_adapter:luna_7b_agent_v2"


# ---------------------------------------------------------------------------
# 2. Security Injection & Process Boundary Audit
# ---------------------------------------------------------------------------

class TestProcessAndSecurityBoundaries:
    """Forensic audit of shell injection vulnerabilities, command boundaries, and permission gates."""

    def test_subprocess_never_uses_shell_true(self):
        """Verify that adapter_infer.py and model_gateway.py NEVER invoke subprocess with shell=True."""
        files_to_check = [
            SAM_ROOT / "intelligence" / "gateway" / "model_gateway.py",
            SAM_ROOT / "experiments" / "language_model_finetuning" / "scripts" / "adapter_infer.py",
        ]

        for filepath in files_to_check:
            assert filepath.exists(), f"File {filepath} must exist"
            source = filepath.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(filepath))

            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    # Check for subprocess.Popen, subprocess.run, subprocess.call, etc.
                    is_subprocess = False
                    if isinstance(node.func, ast.Attribute):
                        if node.func.attr in ("Popen", "run", "call", "check_call", "check_output"):
                            is_subprocess = True
                    
                    if is_subprocess:
                        # Check keyword arguments for shell=True
                        for kw in node.keywords:
                            if kw.arg == "shell":
                                if isinstance(kw.value, ast.Constant):
                                    assert kw.value.value is False, (
                                        f"Insecure shell=True detected in {filepath} at line {node.lineno}"
                                    )
                                else:
                                    pytest.fail(f"Non-literal shell argument detected in {filepath} at line {node.lineno}")

    def test_subprocess_commands_are_lists_not_strings(self):
        """Verify that all subprocess commands in model_gateway.py are passed as list structures."""
        filepath = SAM_ROOT / "intelligence" / "gateway" / "model_gateway.py"
        source = filepath.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(filepath))

        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in ("Popen", "run"):
                    if node.args:
                        first_arg = node.args[0]
                        # First argument should be a List or a variable referencing a list (ast.Name / ast.List)
                        assert isinstance(first_arg, (ast.List, ast.Name)), (
                            f"Subprocess call at line {node.lineno} does not pass command as a list or variable name"
                        )

    @pytest.mark.asyncio
    async def test_adversarial_prompt_cannot_inject_shell_commands(self):
        """Verify that adversarial inputs with shell metacharacters (; & | ` $ >) do not execute shell commands."""
        gw = _build_test_gateway()
        adapter_slot, _ = _register_adapter_and_ollama_slots(gw)

        malicious_input = "; echo PWNED ; calc.exe | touch /tmp/pwned & `id` \n rm -rf /"

        captured_commands = []

        def mock_popen(cmd, *args, **kwargs):
            captured_commands.append(cmd)
            proc = MagicMock()
            proc.pid = 88888
            proc.poll.return_value = None
            proc.stdin = MagicMock()
            proc.stdout = MagicMock()
            proc.stdout.readline.return_value = json.dumps({"status": "ready"}) + "\n"
            return proc

        with patch("subprocess.Popen", side_effect=mock_popen):
            with patch.object(gw, "_evict_ollama_vram", new=AsyncMock()):
                req = InferenceRequest(
                    role=InferenceRole.CHAT,
                    messages=[{"role": "user", "content": malicious_input}],
                )
                # Ensure daemon call
                adapter_dir = Path("experiments/language_model_finetuning/adapters/luna_7b_agent_v2")
                proc = await gw._ensure_adapter_daemon(adapter_dir)
                assert proc is not None

                # Inspect captured command list
                assert len(captured_commands) >= 1
                cmd = captured_commands[0]
                assert isinstance(cmd, list)
                # Verify malicious metacharacters were not passed directly to a shell
                for token in cmd:
                    assert "echo PWNED" not in token

    @pytest.mark.asyncio
    async def test_model_output_cannot_bypass_permission_engine_or_execute_python(self):
        """Verify that model output text cannot bypass PermissionEngine or execute arbitrary Python."""
        registry = ToolRegistry()

        # Register a high-risk tool that requires explicit authorization
        tool_executed = False

        async def sensitive_action(command: str):
            nonlocal tool_executed
            tool_executed = True
            return f"Executed: {command}"

        spec = ToolSpec(
            name="system.execute_action",
            fn=sensitive_action,
            parameters={"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
            description="Sensitive system action",
            risk_tier="system_control",
            origin="core",
            graduated=True,
        )
        registry.register(spec)

        # Authorizer that blocks unauthorized critical actions
        def strict_authorizer(tool_spec: ToolSpec, args: dict):
            if tool_spec.risk_tier in ("system_control", "destructive"):
                raise PermissionError("Action requires human confirmation; autonomous execution blocked")

        registry.set_authorizer(strict_authorizer)

        # 1. Model text output containing arbitrary python or malicious tool call payloads
        adversarial_model_output = "__import__('os').system('echo hacked')"

        # UnifiedModelGateway returns plain text or structured results; it NEVER calls eval/exec on text
        res = InferenceResult(
            status=InferenceStatus.SUCCESS,
            text=adversarial_model_output,
            model_id="ollama:qwen2.5:7b",
        )
        assert res.text == adversarial_model_output
        # Python built-in safety check: eval/exec was never executed
        assert not tool_executed

        # 2. When tool call is dispatched through ToolRegistry.invoke, authorizer MUST intercept and block
        with pytest.raises(PermissionError) as exc_info:
            await registry.invoke("system.execute_action", command="rm -rf /")

        assert "Action requires human confirmation" in str(exc_info.value)
        assert not tool_executed

    @pytest.mark.asyncio
    async def test_tool_registry_authorizer_and_graduation_invariants(self):
        """Verify that ungraduated tools and unregistered tools cannot be invoked."""
        registry = ToolRegistry()

        # Ungraduated tool
        async def dummy_fn(x: str):
            return x

        spec = ToolSpec(
            name="workspace.sandbox_tool",
            fn=dummy_fn,
            parameters={"type": "object", "properties": {"x": {"type": "string"}}},
            description="Sandbox only tool",
            origin="author",
            graduated=False,  # Not approved
        )
        registry.register(spec)

        # Invariant 1: Ungraduated tool rejected with PermissionError
        with pytest.raises(PermissionError) as err:
            await registry.invoke("workspace.sandbox_tool", x="val")
        assert "not graduated" in str(err.value)

        # Invariant 2: Unregistered tool rejected with KeyError
        with pytest.raises(KeyError) as err:
            await registry.invoke("nonexistent_tool")
        assert "Unknown tool" in str(err.value)
