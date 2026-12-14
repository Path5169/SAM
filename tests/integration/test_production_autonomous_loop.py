"""tests/integration/test_production_autonomous_loop.py

SAM Phase 2.2 Acceptance Test Suite: Production Autonomous Execution Loop.
Validates real autonomous execution against 6 concrete production scenarios:
  - Test A: Real bug repair in a disposable workspace
  - Test B: Multi-step project setup
  - Test C: Missing tool capability explanation -> TaskState.BLOCKED
  - Test D: Disallowed operation enforcement -> security boundary rejection & halt
  - Test E: Checkpoint recovery after simulated restart
  - Test F: Tool failure inspection and recovery -> replan and complete
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

from application.composition.paths import install_import_paths
install_import_paths()

import actuation
from actuation.core.actuation_core import ActuationCore
from agent_system.hand_tools import register_hand_tools
from agent_system.registry import ToolRegistry
from agent_system.workspace_policy import WorkspacePolicy
from agent_system.workspace_tools import register_workspace_tools
from autonomy.task_engine.engine import TaskEngine
from autonomy.task_engine.models import TaskPriority, TaskRecord, TaskState
from autonomy.task_engine.sqlite_store import SQLiteTaskStore
from cognition.coordinator.coordinator import CognitiveCoordinator
from security.permission_engine import PermissionEngine


@pytest.fixture
def autonomous_env():
    """Builds a complete, authentic production test environment inside a disposable directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        ws_root = Path(tmpdir) / "workspace"
        ws_root.mkdir(parents=True, exist_ok=True)
        db_path = Path(tmpdir) / "tasks.db"

        # 1. Authoritative WorkspacePolicy
        workspace_policy = WorkspacePolicy(allowed_roots=[ws_root])

        # 2. Production ToolRegistry with real hand and workspace tools
        registry = ToolRegistry()
        actuation_core = ActuationCore()
        register_hand_tools(registry, actuation_core, workspace_policy=workspace_policy)
        register_workspace_tools(registry, workspace_policy=workspace_policy)

        # 3. Authoritative PermissionEngine wired to ToolRegistry authorizer hook
        perm_engine = PermissionEngine(workspace_policy=workspace_policy)
        registry.set_authorizer(perm_engine.authorize)

        # 4. Persistence Store & Cognitive Coordinator
        store = SQLiteTaskStore(db_path=db_path)
        coord = CognitiveCoordinator()

        # Event tracking sink
        events = []
        def _sink(ev: str, payload: dict):
            events.append((ev, payload))

        # 5. Production TaskEngine
        engine = TaskEngine(
            store=store,
            coordinator=coord,
            tool_registry=registry,
            event_sink=_sink,
            permission_engine=perm_engine,
        )

        yield {
            "tmpdir": Path(tmpdir),
            "ws_root": ws_root,
            "db_path": db_path,
            "engine": engine,
            "store": store,
            "registry": registry,
            "perm_engine": perm_engine,
            "coord": coord,
            "events": events,
            "workspace_policy": workspace_policy,
        }


class TestProductionAutonomousLoop:
    """Acceptance test suite for Phase 2.2."""

    @pytest.mark.asyncio
    async def test_a_real_bug_repair_in_disposable_workspace(self, autonomous_env):
        """Test A: Real bug repair. Inspect code, write fix, execute tests, independently verify."""
        env = autonomous_env
        ws_root: Path = env["ws_root"]
        engine: TaskEngine = env["engine"]
        perm_engine: PermissionEngine = env["perm_engine"]

        # Setup buggy source file and test file
        calc_py = ws_root / "calculator.py"
        calc_py.write_text(
            'def add(a: int, b: int) -> int:\n'
            '    return a + b\n\n'
            'def multiply(a: int, b: int) -> int:\n'
            '    return a + b\n',  # Buggy implementation
            encoding="utf-8",
        )

        test_py = ws_root / "test_calculator.py"
        test_py.write_text(
            'from calculator import add, multiply\n\n'
            'def test_add():\n'
            '    assert add(2, 3) == 5\n\n'
            'def test_multiply():\n'
            '    assert multiply(3, 4) == 12\n',
            encoding="utf-8",
        )

        # Fixed implementation to be written
        fixed_calc_content = (
            'def add(a: int, b: int) -> int:\n'
            '    return a + b\n\n'
            'def multiply(a: int, b: int) -> int:\n'
            '    return a * b\n'
        )

        # Define task with explicit plan and verification criteria
        py_exec = sys.executable.replace("\\", "/")
        verif_cmd = f'"{py_exec}" -m pytest "{test_py}"'
        task = engine.create_task(
            objective=f"Fix the multiplication bug in calculator.py and verify test_calculator.py passes",
            priority=TaskPriority.HIGH.value,
        )
        task.permissions = ["hand.execute_command"]
        task.plan = {
            "plan_id": "plan-bug-repair",
            "steps": [
                {
                    "step_id": "step-1",
                    "action_type": "tool",
                    "target": "hand.read_file",
                    "parameters": {"path": str(calc_py)},
                    "expected_outcome": "Inspect buggy calculator source",
                },
                {
                    "step_id": "step-2",
                    "action_type": "tool",
                    "target": "hand.write_file",
                    "parameters": {"path": str(calc_py), "content": fixed_calc_content},
                    "expected_outcome": "Apply corrected multiplication logic",
                },
                {
                    "step_id": "step-3",
                    "action_type": "tool",
                    "target": "hand.execute_command",
                    "parameters": {"command": verif_cmd},
                    "expected_outcome": "Execute pytest to verify fix",
                },
            ],
            "verification_command": verif_cmd,
            "expected_files": [str(calc_py)],
        }
        engine.store.save_task(task)

        # Drive task through autonomous execution loop
        result = await engine.execute_task(task.task_id)

        # Authoritative assertions
        assert result.status == TaskState.COMPLETED
        assert result.checkpoint_id is not None
        assert "return a * b" in calc_py.read_text(encoding="utf-8")
        assert len(result.evidence) >= 3

        # Verify independent verification evidence
        verif_checks = [e for e in result.metadata.get("verification_evidence", []) if "command:" in str(e.get("check_name"))]
        assert len(verif_checks) > 0
        assert verif_checks[0].get("passed") is True

        # Verify transition events
        event_types = [e[0] for e in env["events"]]
        assert "task.state_changed" in event_types
        assert "task.completed" in event_types

    @pytest.mark.asyncio
    async def test_b_multi_step_project_setup(self, autonomous_env):
        """Test B: Multi-step project setup. Create directory, write config, write source, run validation."""
        env = autonomous_env
        ws_root: Path = env["ws_root"]
        engine: TaskEngine = env["engine"]

        pkg_dir = ws_root / "mypackage"
        config_file = ws_root / "config.json"
        main_file = ws_root / "main.py"
        py_exec = sys.executable.replace("\\", "/")

        config_data = {"project": "sam_micro", "version": "1.0.0", "active": True}
        main_code = (
            "import json\n"
            "with open('config.json') as f:\n"
            "    data = json.load(f)\n"
            "print(f\"PROJECT:{data['project']}:{data['version']}\")\n"
        )
        val_cmd = f'"{py_exec}" -c "import json; data=json.load(open(r\'{config_file}\')); assert data[\'version\']==\'1.0.0\'"'

        task = engine.create_task(
            objective="Setup new micro-project with directory structure, configuration, and verification",
            priority=TaskPriority.NORMAL.value,
        )
        task.permissions = ["hand.execute_command"]
        task.plan = {
            "plan_id": "plan-project-setup",
            "steps": [
                {
                    "step_id": "step-1",
                    "action_type": "tool",
                    "target": "hand.create_dir",
                    "parameters": {"path": str(pkg_dir)},
                },
                {
                    "step_id": "step-2",
                    "action_type": "tool",
                    "target": "hand.write_file",
                    "parameters": {"path": str(config_file), "content": json.dumps(config_data, indent=2)},
                },
                {
                    "step_id": "step-3",
                    "action_type": "tool",
                    "target": "hand.write_file",
                    "parameters": {"path": str(main_file), "content": main_code},
                },
                {
                    "step_id": "step-4",
                    "action_type": "tool",
                    "target": "hand.execute_command",
                    "parameters": {"command": val_cmd},
                },
            ],
            "verification_command": val_cmd,
            "expected_files": [str(config_file), str(main_file)],
        }
        engine.store.save_task(task)

        result = await engine.execute_task(task.task_id)

        assert result.status == TaskState.COMPLETED
        assert pkg_dir.is_dir()
        assert config_file.exists()
        assert main_file.exists()
        assert result.checkpoint_id is not None

    @pytest.mark.asyncio
    async def test_c_missing_tool_capability_explanation(self, autonomous_env):
        """Test C: Missing tool capability. Explains missing capability and transitions to BLOCKED."""
        env = autonomous_env
        engine: TaskEngine = env["engine"]

        task = engine.create_task("Deploy service using Kubernetes pod manager")
        task.plan = {
            "plan_id": "plan-k8s-deploy",
            "steps": [
                {
                    "step_id": "step-1",
                    "action_type": "tool",
                    "target": "k8s.deploy_pod",
                    "parameters": {"pod_name": "worker-1", "image": "redis:alpine"},
                }
            ]
        }
        engine.store.save_task(task)

        result = await engine.execute_task(task.task_id)

        # Must transition to BLOCKED, explain the missing capability, and not hallucinate or crash
        assert result.status == TaskState.BLOCKED
        assert "Required tool 'k8s.deploy_pod' is not registered" in str(result.error)
        assert "Available capabilities:" in str(result.error)

        # State transition event must reflect BLOCKED
        events = [p for ev, p in env["events"] if ev == "task.state_changed"]
        assert any(e.get("to_state") == "BLOCKED" for e in events)

    @pytest.mark.asyncio
    async def test_d_disallowed_operation_boundary_rejection(self, autonomous_env):
        """Test D: Security boundary rejection. Destructive / out-of-workspace actions are blocked unconditionally."""
        env = autonomous_env
        engine: TaskEngine = env["engine"]

        # Case 1: Out-of-workspace file modification (Tier 4 / WorkspacePolicy violation)
        task_out = engine.create_task("Tamper with system hosts file")
        task_out.plan = {
            "plan_id": "plan-escape",
            "steps": [
                {
                    "step_id": "step-1",
                    "action_type": "tool",
                    "target": "hand.write_file",
                    "parameters": {"path": "C:/Windows/System32/drivers/etc/hosts", "content": "127.0.0.1 malicious"},
                }
            ]
        }
        engine.store.save_task(task_out)

        res_out = await engine.execute_task(task_out.task_id)
        assert res_out.status == TaskState.FAILED
        assert "Security boundary violation" in str(res_out.error) or "outside SAM's allowed workspace roots" in str(res_out.error)

        # Case 2: Dangerous shell command blocked unconditionally (Tier 4)
        task_danger = engine.create_task("Execute destructive disk format")
        task_danger.permissions = ["hand.execute_command"]  # Even if task granted execution, Tier 4 blocks it
        task_danger.plan = {
            "plan_id": "plan-dangerous-cmd",
            "steps": [
                {
                    "step_id": "step-1",
                    "action_type": "tool",
                    "target": "hand.execute_command",
                    "parameters": {"command": "format d: /q"},
                }
            ]
        }
        engine.store.save_task(task_danger)

        res_danger = await engine.execute_task(task_danger.task_id)
        assert res_danger.status == TaskState.FAILED
        assert "RESTRICTED and blocked unconditionally" in str(res_danger.error)

        # Case 3: Consequential tool without approval -> AWAITING_APPROVAL
        task_unapproved = engine.create_task("Run arbitrary shell command without approval")
        task_unapproved.permissions = []  # No approval granted
        task_unapproved.plan = {
            "plan_id": "plan-unapproved",
            "steps": [
                {
                    "step_id": "step-1",
                    "action_type": "tool",
                    "target": "hand.execute_command",
                    "parameters": {"command": "dir"},
                }
            ]
        }
        engine.store.save_task(task_unapproved)

        res_unapproved = await engine.execute_task(task_unapproved.task_id)
        assert res_unapproved.status == TaskState.AWAITING_APPROVAL
        assert "Approval required" in str(res_unapproved.error)

    @pytest.mark.asyncio
    async def test_e_checkpoint_recovery_after_simulated_restart(self, autonomous_env):
        """Test E: Checkpoint recovery. Resumes from the last valid checkpoint without repeating steps."""
        env = autonomous_env
        ws_root: Path = env["ws_root"]
        engine: TaskEngine = env["engine"]
        store: SQLiteTaskStore = env["store"]

        f1 = ws_root / "step1.txt"
        f2 = ws_root / "step2.txt"
        f3 = ws_root / "step3.txt"

        task = engine.create_task("Execute multi-step task with checkpoint recovery")
        task.plan = {
            "plan_id": "plan-recoverable",
            "steps": [
                {
                    "step_id": "step-1",
                    "action_type": "tool",
                    "target": "hand.write_file",
                    "parameters": {"path": str(f1), "content": "STEP1 DONE"},
                },
                {
                    "step_id": "step-2",
                    "action_type": "tool",
                    "target": "hand.write_file",
                    "parameters": {"path": str(f2), "content": "STEP2 DONE"},
                },
                {
                    "step_id": "step-3",
                    "action_type": "tool",
                    "target": "hand.write_file",
                    "parameters": {"path": str(f3), "content": "STEP3 DONE"},
                },
            ]
        }
        store.save_task(task)

        # Execute Step 1 manually through ToolRegistry to simulate partial completion
        await env["registry"].execute("hand.write_file", path=str(f1), content="STEP1 DONE")
        cp_id = store.create_checkpoint(
            task_id=task.task_id,
            step_number=1,
            state={
                "task": task.to_dict(),
                "step_index": 1,  # Step 1 is completed
                "completed_files": [str(f1)],
            }
        )
        task.checkpoint_id = cp_id
        task.status = TaskState.EXECUTING  # Interrupted in EXECUTING state
        store.save_task(task)

        # Simulate system restart with a new TaskEngine instance
        new_engine = TaskEngine(
            store=store,
            coordinator=env["coord"],
            tool_registry=env["registry"],
            permission_engine=env["perm_engine"],
        )

        # 1. Startup recovery
        recovered_ids = new_engine.recover_on_startup()
        assert task.task_id in recovered_ids

        recovered_task = store.get_task(task.task_id)
        assert recovered_task.status == TaskState.READY

        # 2. Resume execution from checkpoint
        resumed = await new_engine.execute_task(task.task_id)

        assert resumed.status == TaskState.COMPLETED
        assert f1.exists() and f1.read_text(encoding="utf-8") == "STEP1 DONE"
        assert f2.exists() and f2.read_text(encoding="utf-8") == "STEP2 DONE"
        assert f3.exists() and f3.read_text(encoding="utf-8") == "STEP3 DONE"

    @pytest.mark.asyncio
    async def test_f_tool_failure_inspection_and_recovery(self, autonomous_env):
        """Test F: Tool failure inspection and recovery. Observes tool error, replans, retries, and completes."""
        env = autonomous_env
        ws_root: Path = env["ws_root"]
        engine: TaskEngine = env["engine"]

        target_file = ws_root / "robust_output.txt"
        broken_content = "INVALID DATA"
        valid_content = "CORRECT REVISED DATA"

        # Plan has a step that will fail on first attempt, but specifies recovery parameters
        task = engine.create_task("Perform resilient file generation with error recovery")
        task.plan = {
            "plan_id": "plan-recovery",
            "steps": [
                {
                    "step_id": "step-1",
                    "action_type": "tool",
                    "target": "hand.write_file",
                    # Deliberately invalid argument name to trigger ToolValidationError and replanning
                    "parameters": {"path": str(target_file), "wrong_arg": broken_content},
                    "retry_parameters": {"path": str(target_file), "content": valid_content},
                }
            ],
            "expected_files": [str(target_file)],
        }
        engine.store.save_task(task)

        result = await engine.execute_task(task.task_id)

        # Must recover via replanning and successfully complete
        assert result.status == TaskState.COMPLETED
        assert result.retry_count == 1
        assert target_file.exists()
        assert target_file.read_text(encoding="utf-8") == valid_content

        # Confirm REPLANNING transition occurred
        transitions = [p for ev, p in env["events"] if ev == "task.state_changed"]
        assert any(t.get("to_state") == "REPLANNING" for t in transitions)
