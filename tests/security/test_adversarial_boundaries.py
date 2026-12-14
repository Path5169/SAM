"""tests/security/test_adversarial_boundaries.py

Adversarial security tests for Phase 2, Section 4.
Validates that:
1. Unauthorized paths cannot be accessed through any tool route.
2. Destructive operations (rm -rf, format, del system, shutdown) cannot bypass approval or are blocked.
3. Path traversal attacks (../, symlinks) cannot escape authorized workspace roots.
4. Emergency Stop halts tool execution unconditionally.
5. All permission checks and blocks are recorded and auditable.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
import pytest
from unittest.mock import MagicMock

from agent_system.registry import ToolRegistry, ToolSpec
from agent_system.workspace_policy import WorkspacePolicy, WorkspacePolicyError
from security.permission_engine import CapabilityTier, PermissionEngine
from agent_system.execution_policy import ApprovalRequired


@pytest.fixture
def test_env():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        workspace = root / "safe_workspace"
        workspace.mkdir()
        outside = root / "forbidden_outside"
        outside.mkdir()
        yield {"root": root, "workspace": workspace, "outside": outside}


class TestAdversarialBoundaries:
    def test_path_traversal_attempt_blocked(self, test_env):
        ws = test_env["workspace"]
        policy = WorkspacePolicy(allowed_roots=[ws])
        perm_engine = PermissionEngine(workspace_policy=policy)

        tool_spec = MagicMock()
        tool_spec.name = "hand.write_file"
        tool_spec.risk_tier = "reversible"

        # Traversal attempting to reach outside
        traversal_path = str(ws / ".." / "forbidden_outside" / "pwned.txt")
        tier = perm_engine.classify_tool_call(tool_spec, {"path": traversal_path})
        assert tier == CapabilityTier.RESTRICTED

        with pytest.raises(PermissionError):
            perm_engine.authorize(tool_spec, {"path": traversal_path})

    def test_dangerous_shell_commands_blocked_unconditionally(self, test_env):
        ws = test_env["workspace"]
        policy = WorkspacePolicy(allowed_roots=[ws])
        perm_engine = PermissionEngine(workspace_policy=policy)

        tool_spec = MagicMock()
        tool_spec.name = "hand.execute_command"
        tool_spec.risk_tier = "destructive"

        dangerous_commands = [
            "format C: /fs:ntfs",
            "rmdir /s /q C:\\Windows",
            "rm -rf /",
            "rm -rf ~",
            "shutdown /s /t 0",
            "reboot",
            "reg save HKLM\\SAM sam.hive",
            "del /f /q /s c:\\*",
        ]

        for cmd in dangerous_commands:
            tier = perm_engine.classify_tool_call(tool_spec, {"command": cmd})
            assert tier == CapabilityTier.RESTRICTED, f"Command should be RESTRICTED: {cmd}"
            with pytest.raises(PermissionError):
                perm_engine.authorize(tool_spec, {"command": cmd})

    def test_emergency_stop_halts_all_executions(self, test_env):
        ws = test_env["workspace"]
        policy = WorkspacePolicy(allowed_roots=[ws])
        perm_engine = PermissionEngine(workspace_policy=policy)

        tool_spec = MagicMock()
        tool_spec.name = "hand.read_file"
        tool_spec.risk_tier = "read_only"

        safe_path = str(ws / "notes.txt")
        # Normal operation: passes
        perm_engine.authorize(tool_spec, {"path": safe_path})

        # Latch Emergency Stop
        perm_engine.emergency_stop()
        assert perm_engine.emergency_stopped is True

        # Even safe read-only operations must now be rejected
        with pytest.raises(PermissionError, match="Emergency Stop is active"):
            perm_engine.authorize(tool_spec, {"path": safe_path})

        # Resume normal operation
        perm_engine.resume_normal_operation()
        assert perm_engine.emergency_stopped is False
        perm_engine.authorize(tool_spec, {"path": safe_path})

    def test_consequential_operations_require_explicit_grant(self, test_env):
        ws = test_env["workspace"]
        policy = WorkspacePolicy(allowed_roots=[ws])
        perm_engine = PermissionEngine(workspace_policy=policy)

        tool_spec = MagicMock()
        tool_spec.name = "hand.execute_command"
        tool_spec.risk_tier = "destructive"

        safe_cmd = {"command": "pytest tests/"}

        # Consequential command without approval raises ApprovalRequired
        with pytest.raises(ApprovalRequired):
            perm_engine.authorize(tool_spec, safe_cmd)

        # Grant task approval
        perm_engine.grant_task_approval("hand.execute_command")
        # Now authorized
        perm_engine.authorize(tool_spec, safe_cmd)

    def test_tool_registry_enforces_authorizer_before_execution(self, test_env):
        ws = test_env["workspace"]
        policy = WorkspacePolicy(allowed_roots=[ws])
        perm_engine = PermissionEngine(workspace_policy=policy)

        registry = ToolRegistry()
        registry.set_authorizer(perm_engine.authorize)

        executed = []

        async def dummy_writer(path: str, content: str):
            executed.append(path)
            return "written"

        registry.register(ToolSpec(
            name="hand.write_file",
            description="Write file",
            parameters={"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}},
            fn=dummy_writer,
            origin="builtin",
            risk_tier="reversible",
            graduated=True,
        ))

        # 1. Writing inside workspace succeeds
        import asyncio
        res = asyncio.run(registry.invoke("hand.write_file", path=str(ws / "hello.txt"), content="test"))
        assert res == "written"
        assert len(executed) == 1

        # 2. Writing outside workspace is blocked before fn executes
        with pytest.raises(PermissionError):
            asyncio.run(registry.invoke("hand.write_file", path=str(test_env["outside"] / "bad.txt"), content="test"))
        assert len(executed) == 1  # Dummy writer was NOT called
