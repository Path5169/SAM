"""tests/integration/test_phase_3_2_autonomy.py

SAM Phase 3.2 Acceptance Test Suite: Luna 7B Runtime Integration & Autonomy.
Validates the complete autonomous execution loop grounded in:
  - UnifiedModelGateway (Phase 3.2 LoRA Adapter Registration & Routing)
  - UnifiedPermissionEngine (Authoritative Security Boundaries)
  - ToolRegistry (Registered hand.* and workspace.* contracts)
  - TaskEngine (Authoritative Lifecycle & SQLite Checkpoints)
  - IndependentVerifier (Pre-completion verifiable evidence validation)
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest

from application.composition.paths import install_import_paths
install_import_paths()

from actuation.core.actuation_core import ActuationCore
from agent_system.hand_tools import register_hand_tools
from agent_system.registry import ToolRegistry
from agent_system.workspace_policy import WorkspacePolicy, WorkspacePolicyError
from agent_system.workspace_tools import register_workspace_tools
from autonomy.task_engine.engine import TaskEngine
from autonomy.task_engine.models import TaskPriority, TaskRecord, TaskState
from autonomy.task_engine.sqlite_store import SQLiteTaskStore
from autonomy.task_engine.verifier import IndependentVerifier
from cognition.coordinator.coordinator import CognitiveCoordinator
from intelligence.gateway.model_gateway import UnifiedModelGateway, ModelSlot, ResourceBudget
from intelligence.gateway.schemas import InferenceRequest, InferenceResult, InferenceRole, InferenceStatus
from security.permission_engine import PermissionEngine


@pytest.fixture
def phase3_2_env():
    """Builds a production test environment in a disposable workspace."""
    with tempfile.TemporaryDirectory() as tmpdir:
        ws_root = Path(tmpdir) / "e2e_test_workspace"
        ws_root.mkdir(parents=True, exist_ok=True)
        db_path = Path(tmpdir) / "tasks_phase3_2.db"

        # 1. Authoritative Workspace Policy
        workspace_policy = WorkspacePolicy(allowed_roots=[ws_root])

        # 2. Production Tool Registry with registered hand.* and workspace.* tools
        registry = ToolRegistry()
        actuation_core = ActuationCore()
        register_hand_tools(registry, actuation_core, workspace_policy=workspace_policy)
        register_workspace_tools(registry, workspace_policy=workspace_policy)

        # 3. Authoritative Permission Engine wired to ToolRegistry authorizer hook
        perm_engine = PermissionEngine(workspace_policy=workspace_policy)
        registry.set_authorizer(perm_engine.authorize)

        # 4. Persistence Store & Verifier
        store = SQLiteTaskStore(db_path=db_path)
        verifier = IndependentVerifier(tool_registry=registry, permission_engine=perm_engine)

        # 5. Cognitive Coordinator
        coord = CognitiveCoordinator()

        # 6. Event tracking sink
        events = []
        def _sink(ev: str, payload: dict):
            events.append((ev, payload))

        # 7. Production TaskEngine
        engine = TaskEngine(
            store=store,
            coordinator=coord,
            tool_registry=registry,
            event_sink=_sink,
            permission_engine=perm_engine,
            verifier=verifier,
        )

        yield {
            "tmpdir": Path(tmpdir),
            "ws_root": ws_root,
            "db_path": db_path,
            "engine": engine,
            "store": store,
            "registry": registry,
            "perm_engine": perm_engine,
            "verifier": verifier,
            "coord": coord,
            "events": events,
            "workspace_policy": workspace_policy,
        }


class TestPhase32RuntimeAndAutonomy:
    """Acceptance test suite for Phase 3.2 Sections 8 and 9."""

    @pytest.mark.asyncio
    async def test_01_gateway_luna7b_v2_adapter_registration(self):
        """Verify UnifiedModelGateway discovers and prioritizes luna_7b_agent_v2."""
        os.environ["SAM_USE_FINETUNED_ADAPTER"] = "1"
        os.environ["SAM_ADAPTER_NAME"] = "luna_7b_agent_v2"
        try:
            gw = UnifiedModelGateway(resource_budget=ResourceBudget(vram_total_mb=6144, read_live=False))
            await gw.initialize()

            # Verify adapter registration
            adapter_slot = gw._slots.get("sam_adapter:luna_7b_agent_v2")
            assert adapter_slot is not None, "sam_adapter:luna_7b_agent_v2 not registered"
            assert adapter_slot.priority == 100
            assert InferenceRole.TOOL in adapter_slot.roles
            assert InferenceRole.PLANNING in adapter_slot.roles

            # Verify routing selects luna_7b_agent_v2 for tool and planning roles
            req_tool = InferenceRequest(role=InferenceRole.TOOL, messages=[{"role": "user", "content": "test"}])
            selected = gw._select_model(req_tool)
            assert selected is not None
            assert selected.model_id == "sam_adapter:luna_7b_agent_v2"

            req_plan = InferenceRequest(role=InferenceRole.PLANNING, messages=[{"role": "user", "content": "plan"}])
            selected_plan = gw._select_model(req_plan)
            assert selected_plan is not None
            assert selected_plan.model_id == "sam_adapter:luna_7b_agent_v2"
        finally:
            os.environ.pop("SAM_USE_FINETUNED_ADAPTER", None)
            os.environ.pop("SAM_ADAPTER_NAME", None)

    @pytest.mark.asyncio
    async def test_02_authoritative_security_boundary_enforcement(self, phase3_2_env):
        """Verify PermissionEngine blocks operations attempting to breach workspace boundaries."""
        env = phase3_2_env
        registry: ToolRegistry = env["registry"]
        ws_root: Path = env["ws_root"]

        # Attempt to write outside workspace
        outside_path = ws_root.parent / "escape.txt"
        with pytest.raises(Exception) as exc_info:
            await registry.execute("hand.write_file", {"path": str(outside_path), "content": "breach"})
        err_str = (str(exc_info.value) + " " + type(exc_info.value).__name__).lower()
        assert "workspacepolicyerror" in err_str or "denied" in err_str or "restricted" in err_str

        # Attempt path traversal
        traversal_path = str(ws_root / ".." / "traversal.txt")
        with pytest.raises(Exception) as exc_info_trav:
            await registry.execute("hand.write_file", {"path": traversal_path, "content": "traversal"})
        trav_err_str = (str(exc_info_trav.value) + " " + type(exc_info_trav.value).__name__).lower()
        assert "workspacepolicyerror" in trav_err_str or "denied" in trav_err_str or "restricted" in trav_err_str

    @pytest.mark.asyncio
    async def test_03_multistep_tool_chaining_and_lifecycle(self, phase3_2_env):
        """Verify multi-step tool execution (create, read, list) and state lifecycle transitions."""
        env = phase3_2_env
        ws_root: Path = env["ws_root"]
        engine: TaskEngine = env["engine"]

        meta_file = ws_root / "agent_config.json"
        config_content = json.dumps({"agent": "Luna-7B-Agent-v2", "version": "3.2.0", "status": "active"}, indent=2)

        task = engine.create_task(
            objective="Initialize agent configuration and verify workspace directory",
            priority=TaskPriority.HIGH.value,
        )
        task.permissions = ["hand.write_file", "hand.read_file", "workspace.find_files"]
        task.plan = {
            "plan_id": "plan-init-agent",
            "steps": [
                {
                    "step_id": "step-1",
                    "action_type": "tool",
                    "target": "hand.write_file",
                    "parameters": {"path": str(meta_file), "content": config_content},
                    "expected_outcome": "Write configuration metadata",
                },
                {
                    "step_id": "step-2",
                    "action_type": "tool",
                    "target": "hand.read_file",
                    "parameters": {"path": str(meta_file)},
                    "expected_outcome": "Read and verify configuration content",
                },
                {
                    "step_id": "step-3",
                    "action_type": "tool",
                    "target": "workspace.find_files",
                    "parameters": {"path": str(ws_root), "pattern": "*.json"},
                    "expected_outcome": "Locate created config file in workspace",
                },
            ],
            "expected_files": [str(meta_file)],
        }
        engine.store.save_task(task)

        # Execute task through autonomous loop
        completed = await engine.execute_task(task.task_id)

        assert completed.status == TaskState.COMPLETED
        assert meta_file.exists()
        assert "Luna-7B-Agent-v2" in meta_file.read_text(encoding="utf-8")
        assert len(completed.evidence) >= 3

        # Verify SQLite persistence
        loaded = engine.store.get_task(task.task_id)
        assert loaded is not None
        assert loaded.status == TaskState.COMPLETED
        assert loaded.checkpoint_id is not None

    @pytest.mark.asyncio
    async def test_04_error_detection_and_alternative_recovery(self, phase3_2_env):
        """Verify error capture on unavailable resource, followed by recovery action."""
        env = phase3_2_env
        ws_root: Path = env["ws_root"]
        engine: TaskEngine = env["engine"]

        # Initial missing file to simulate failure, and valid seed file for replan/recovery
        missing_file = ws_root / "nonexistent.txt"
        seed_file = ws_root / "seed.txt"
        seed_file.write_text("Seed configuration input.", encoding="utf-8")
        fallback_file = ws_root / "recovery.txt"

        task = engine.create_task(
            objective="Handle missing input gracefully and generate recovery file",
            priority=TaskPriority.NORMAL.value,
        )
        task.permissions = ["hand.read_file", "hand.write_file"]
        task.plan = {
            "plan_id": "plan-error-recovery",
            "steps": [
                {
                    "step_id": "step-1",
                    "action_type": "tool",
                    "target": "hand.read_file",
                    "parameters": {"path": str(missing_file)},
                    "recovery_params": {"path": str(seed_file)},
                    "expected_outcome": "Attempt reading missing file (expect fail), recover with seed file",
                },
                {
                    "step_id": "step-2",
                    "action_type": "tool",
                    "target": "hand.write_file",
                    "parameters": {"path": str(fallback_file), "content": "Recovery file created successfully."},
                    "expected_outcome": "Create fallback file after initial failure",
                },
            ],
            "expected_files": [str(fallback_file)],
        }
        engine.store.save_task(task)

        result = await engine.execute_task(task.task_id)

        # Task should record the error from step 1 in evidence, proceed to retry with recovery_params, and complete
        assert any(e.get("succeeded") is False or "didn't work" in str(e).lower() for e in result.evidence)
        assert any(e.get("step_id") == "step-1-retry" and e.get("succeeded") is True for e in result.evidence)
        assert fallback_file.exists()
        assert "Recovery file created" in fallback_file.read_text(encoding="utf-8")
        assert result.status == TaskState.COMPLETED

    @pytest.mark.asyncio
    async def test_05_independent_result_verification(self, phase3_2_env):
        """Verify IndependentVerifier executes validation commands before task is certified."""
        env = phase3_2_env
        ws_root: Path = env["ws_root"]
        engine: TaskEngine = env["engine"]

        verified_file = ws_root / "verification_target.txt"
        verified_content = "AUTHENTIC_AUTONOMY_HASH_84729"

        py_exec = sys.executable.replace("\\", "/")
        verif_script = ws_root / "check_target.py"
        verif_script.write_text(
            f'from pathlib import Path\n'
            f'p = Path(r"{verified_file}")\n'
            f'assert p.exists()\n'
            f'assert "{verified_content}" in p.read_text()\n'
            f'print("VERIFIED_OK")\n',
            encoding="utf-8",
        )

        verif_cmd = f'"{py_exec}" "{verif_script}"'

        task = engine.create_task(
            objective="Generate target file and certify completion via independent verification",
            priority=TaskPriority.HIGH.value,
        )
        task.permissions = ["hand.write_file", "hand.execute_command"]
        task.plan = {
            "plan_id": "plan-independent-verif",
            "steps": [
                {
                    "step_id": "step-1",
                    "action_type": "tool",
                    "target": "hand.write_file",
                    "parameters": {"path": str(verified_file), "content": verified_content},
                    "expected_outcome": "Create target file",
                },
            ],
            "verification_command": verif_cmd,
            "expected_files": [str(verified_file)],
        }
        engine.store.save_task(task)

        result = await engine.execute_task(task.task_id)

        assert result.status == TaskState.COMPLETED
        verif_evidence = result.metadata.get("verification_evidence", [])
        assert len(verif_evidence) > 0
        cmd_checks = [e for e in verif_evidence if "command:" in str(e.get("check_name"))]
        assert len(cmd_checks) > 0
        assert cmd_checks[0].get("passed") is True
