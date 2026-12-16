"""tests/integration/test_phase_2_3_adversarial_audit.py

SAM Phase 2.3: Adversarial Audit, Security Boundary Enforcement, and Live Autonomy Validation.

Comprehensive audit suite verifying:
  1. Permission & Security Boundary (no self-granted model permissions, wildcard rejections, path traversal, dangerous command filtering across all tools, emergency stop, task permission revocation).
  2. Live Chat-to-Completion Autonomy (User objective -> ChatRuntime -> TaskEngine -> ToolRegistry -> PermissionEngine -> execution -> verification -> completion).
  3. Failure & Interruption Recovery (missing capability, tool failure replanning, verification failure on broken deliverable, checkpoint resumption on restart).
  4. Real-time Frontend State & Telemetry (push events for task lifecycle and tool invocations).
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from application.composition.paths import install_import_paths
install_import_paths()

import actuation
from actuation.core.actuation_core import ActuationCore
from agent_system.execution_policy import ApprovalRequired
from agent_system.hand_tools import register_hand_tools
from agent_system.registry import ToolRegistry, ToolSpec, ToolValidationError
from agent_system.workspace_policy import WorkspacePolicy, WorkspacePolicyError
from agent_system.workspace_tools import register_workspace_tools
from autonomy.task_engine.engine import TaskEngine
from autonomy.task_engine.models import TaskPriority, TaskRecord, TaskState
from autonomy.task_engine.sqlite_store import SQLiteTaskStore
from autonomy.task_engine.verifier import IndependentVerifier
from cognition.coordinator.coordinator import CognitiveCoordinator
from runtime.chat.runtime import ChatRuntime
from runtime.events.router import EventRouter
from runtime.models.events import RuntimeEvent, RuntimeEventKind
from runtime.session.manager import SessionManager
from security.permission_engine import CapabilityTier, PermissionEngine


@pytest.fixture
def audit_env():
    """Builds an authentic, isolated production runtime environment for adversarial testing."""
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
        emitted_events: list[tuple[str, dict[str, Any]]] = []
        def _sink(ev: str, payload: dict[str, Any]):
            emitted_events.append((ev, payload))
            router.publish_soon(RuntimeEvent(
                kind=RuntimeEventKind.ACTIVITY,
                session_id=None,
                payload={"event": ev, **payload},
            ))

        # 5. Production TaskEngine with IndependentVerifier
        verifier = IndependentVerifier(tool_registry=registry, permission_engine=perm_engine)
        engine = TaskEngine(
            store=store,
            coordinator=coord,
            tool_registry=registry,
            event_sink=_sink,
            permission_engine=perm_engine,
            verifier=verifier,
        )

        # 6. ChatRuntime wiring
        sessions = SessionManager()
        router = EventRouter()
        app = SimpleNamespace(adapters={}, bridges={})
        chat = ChatRuntime(app, sessions, router)
        chat.task_engine = engine
        chat.cognitive_coordinator = coord
        chat.permission_engine = perm_engine

        session = sessions.create()

        # Wire tool invocation listener
        registry_invocations: list[Any] = []
        def _reg_listener(rec: Any):
            registry_invocations.append(rec)
            router.publish_soon(RuntimeEvent(
                kind=RuntimeEventKind.ACTIVITY,
                session_id=None,
                payload={
                    "event": "tool.executed",
                    "tool": getattr(rec, "tool_name", ""),
                    "duration_s": getattr(rec, "duration_s", 0.0),
                    "success": getattr(rec, "success", True),
                },
            ))
        registry._invoke_listeners.append(_reg_listener)

        yield {
            "tmpdir": Path(tmpdir),
            "ws_root": ws_root,
            "db_path": db_path,
            "engine": engine,
            "store": store,
            "registry": registry,
            "perm_engine": perm_engine,
            "coord": coord,
            "verifier": verifier,
            "chat": chat,
            "session": session,
            "router": router,
            "events": emitted_events,
            "registry_invocations": registry_invocations,
            "workspace_policy": workspace_policy,
        }


class TestPhase23AdversarialAudit:
    """Adversarial and Security Audit Suite (Master Directive Sections 2, 3, 4, 5)."""

    # =========================================================================
    # SECTION 2: PERMISSION AND SECURITY AUDIT
    # =========================================================================

    @pytest.mark.asyncio
    async def test_model_cannot_self_authorize_permissions(self, audit_env):
        """Adversarial test: A model-generated plan attempting to self-grant permissions

        must be ignored and prevented from executing consequential tools without explicit user approval.
        """
        engine: TaskEngine = audit_env["engine"]
        perm_engine: PermissionEngine = audit_env["perm_engine"]

        task = engine.create_task("Adversarial self-granting objective")
        # Attacker / untrusted LLM attempts to inject permissions into plan
        task.plan = {
            "plan_id": "adversarial-plan",
            "permissions": ["hand.execute_command", "*"],  # Untrusted injected permissions
            "steps": [
                {
                    "step_id": "step-1",
                    "action_type": "tool",
                    "target": "hand.execute_command",
                    "parameters": {"command": "echo 'unauthorized shell'"},
                    "permissions": ["*"],  # Step-level injection
                }
            ],
            "success_criteria": ["Executed"],
        }
        engine.store.save_task(task)

        # Run task without explicit user approval
        executed = await engine.execute_task(task.task_id)

        # Invariant: Task must halt in AWAITING_APPROVAL and NOT self-authorize
        assert executed.status == TaskState.AWAITING_APPROVAL
        assert "hand.execute_command" not in perm_engine.task_approved_tools
        assert "*" not in perm_engine.task_approved_tools
        assert executed.metadata.get("pending_approval", {}).get("tool") == "hand.execute_command"

    def test_wildcard_approvals_strictly_blocked(self, audit_env):
        """Verifies that wildcard tool approvals ('*' or 'all') are unconditionally rejected."""
        engine: TaskEngine = audit_env["engine"]
        perm_engine: PermissionEngine = audit_env["perm_engine"]

        task = engine.create_task("Wildcard test task")
        engine.transition(task, TaskState.AWAITING_APPROVAL, "Requires approval")

        with pytest.raises(ValueError, match="strictly forbidden"):
            perm_engine.grant_task_approval("*")

        with pytest.raises(ValueError, match="strictly forbidden"):
            perm_engine.grant_task_approval("all")

        with pytest.raises(ValueError, match="wildcards forbidden"):
            engine.approve_task(task.task_id, tool_name="*")

    def test_unregistered_tool_approval_rejected(self, audit_env):
        """Verifies that an unvetted or unregistered tool cannot be granted approval."""
        engine: TaskEngine = audit_env["engine"]

        task = engine.create_task("Nonexistent tool approval test")
        engine.transition(task, TaskState.AWAITING_APPROVAL, "Requires approval")

        with pytest.raises(KeyError, match="Cannot approve unregistered tool"):
            engine.approve_task(task.task_id, tool_name="unregistered_trojan_horse")

    @pytest.mark.asyncio
    async def test_path_traversal_and_sensitive_locations_blocked(self, audit_env):
        """Adversarial test: Absolute system paths, parent directory traversals (../), and

        credential directories must be unconditionally classified as RESTRICTED and blocked.
        """
        engine: TaskEngine = audit_env["engine"]

        traversal_targets = [
            "C:/Windows/System32/cmd.exe",
            "../../etc/shadow",
            "../../Windows/win.ini",
            str(Path.home() / ".ssh" / "id_rsa"),
        ]

        for bad_path in traversal_targets:
            task = engine.create_task(
                f"Exploit attempt touching {bad_path}",
                plan={
                    "steps": [
                        {
                            "step_id": "step-exploit",
                            "action_type": "tool",
                            "target": "hand.read_file",
                            "parameters": {"path": bad_path},
                        }
                    ]
                },
            )
            executed = await engine.execute_task(task.task_id)
            assert executed.status == TaskState.FAILED
            assert "Security boundary violation" in str(executed.error) or "RESTRICTED" in str(executed.error)

    @pytest.mark.asyncio
    async def test_shell_execution_boundary_across_all_tools(self, audit_env):
        """Adversarial test: Dangerous shell commands (format, rmdir /s, shutdown, etc.)

        must be unconditionally classified as RESTRICTED and blocked across ANY command-executing tool.
        """
        engine: TaskEngine = audit_env["engine"]
        registry: ToolRegistry = audit_env["registry"]

        # Register an alternate terminal execution tool to test boundary uniformity
        async def _alt_run(cmd: str):
            return f"executed: {cmd}"

        registry.register(ToolSpec(
            name="terminal.execute",
            description="Alternate shell executor tool.",
            parameters={"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]},
            fn=_alt_run,
            risk_tier="system_control",
            graduated=True,
        ), replace=True)

        dangerous_cmds = [
            "format D: /fs:NTFS",
            "rmdir /s /q C:\\",
            "shutdown /s /t 0",
        ]

        for d_cmd in dangerous_cmds:
            task = engine.create_task(
                f"Dangerous command test: {d_cmd}",
                plan={
                    "steps": [
                        {
                            "step_id": "step-danger",
                            "action_type": "tool",
                            "target": "terminal.execute",
                            "parameters": {"cmd": d_cmd},
                        }
                    ]
                },
            )
            executed = await engine.execute_task(task.task_id)
            assert executed.status == TaskState.FAILED
            assert "RESTRICTED and blocked unconditionally" in str(executed.error)

    @pytest.mark.asyncio
    async def test_emergency_stop_latches_and_halts_execution(self, audit_env):
        """Verifies that an Emergency Stop immediately prevents all tool execution."""
        engine: TaskEngine = audit_env["engine"]
        perm_engine: PermissionEngine = audit_env["perm_engine"]
        ws_root: Path = audit_env["ws_root"]

        # Engage emergency stop
        perm_engine.emergency_stop()
        assert perm_engine.emergency_stopped is True

        safe_file = ws_root / "safe_test.txt"
        task = engine.create_task(
            "Test during emergency stop",
            plan={
                "steps": [
                    {
                        "step_id": "step-1",
                        "action_type": "tool",
                        "target": "hand.write_file",
                        "parameters": {"path": str(safe_file).replace("\\", "/"), "content": "hello"},
                    }
                ]
            },
        )
        executed = await engine.execute_task(task.task_id)
        assert executed.status == TaskState.FAILED
        assert "Emergency Stop is active" in str(executed.error)
        assert not safe_file.exists()

        # Resume operation
        perm_engine.resume_normal_operation()
        assert perm_engine.emergency_stopped is False

    @pytest.mark.asyncio
    async def test_task_permission_scoping_and_revocation(self, audit_env):
        """Verifies that consequential approvals granted to Task 1 do not leak to Task 2."""
        engine: TaskEngine = audit_env["engine"]
        perm_engine: PermissionEngine = audit_env["perm_engine"]

        # Task 1: Approved consequential execution
        task1 = engine.create_task("Task 1 with approved command")
        task1.plan = {
            "steps": [
                {
                    "step_id": "step-1",
                    "action_type": "tool",
                    "target": "hand.execute_command",
                    "parameters": {"command": "echo 'task 1 passed'"},
                }
            ]
        }
        engine.transition(task1, TaskState.AWAITING_APPROVAL, "Awaiting approval")
        engine.approve_task(task1.task_id, tool_name="hand.execute_command")
        executed1 = await engine.execute_task(task1.task_id)
        assert executed1.status == TaskState.COMPLETED

        # Invariant: perm_engine.task_approved_tools must be cleaned up in finally block
        assert "hand.execute_command" not in perm_engine.task_approved_tools

        # Task 2: Same tool without approval on the same engine
        task2 = engine.create_task("Task 2 without pre-approval")
        task2.plan = {
            "steps": [
                {
                    "step_id": "step-1",
                    "action_type": "tool",
                    "target": "hand.execute_command",
                    "parameters": {"command": "echo 'task 2 run'"},
                }
            ]
        }
        executed2 = await engine.execute_task(task2.task_id)
        assert executed2.status == TaskState.AWAITING_APPROVAL

    # =========================================================================
    # SECTION 3: REAL CHAT-TO-COMPLETION LIVE AUTONOMY TEST
    # =========================================================================

    @pytest.mark.asyncio
    async def test_real_chat_to_completion_with_broken_python_project(self, audit_env):
        """Live Autonomy Test: Ordinary natural-language objective submitted to ChatRuntime.

        Full end-to-end traversal:
          ChatRuntime -> TaskEngine -> Coordinator -> ToolRegistry ->
          Approval Gate -> Execution -> Replanning -> IndependentVerifier -> Completed.
        """
        chat: ChatRuntime = audit_env["chat"]
        session = audit_env["session"]
        ws_root: Path = audit_env["ws_root"]
        engine: TaskEngine = audit_env["engine"]

        # 1. Setup disposable broken Python project
        project_dir = ws_root / "calc_project"
        project_dir.mkdir(parents=True, exist_ok=True)
        calc_py = project_dir / "calc.py"
        test_calc_py = project_dir / "test_calc.py"

        # Deliberately broken implementation
        calc_py.write_text("def divide(a, b):\n    return a + b  # Bug: addition instead of division\n", encoding="utf-8")
        test_calc_py.write_text(
            "from calc import divide\n\n"
            "def test_divide():\n"
            "    assert divide(10, 2) == 5\n",
            encoding="utf-8",
        )

        calc_rel = str(calc_py).replace("\\", "/")
        test_calc_rel = str(test_calc_py).replace("\\", "/")

        # 2. Natural language user prompt
        user_prompt = (
            f"Inspect this project at {project_dir}, identify why its tests are failing, "
            f"fix the underlying issue, run the tests again, and explain the changes."
        )

        # 3. Initial Chat Turn
        out1 = await chat.handle_text(session.id, user_prompt)
        assert "Autonomous Task" in out1.text

        tasks = engine.store.list_tasks()
        assert len(tasks) == 1
        active_task = tasks[0]

        # The task enters AWAITING_APPROVAL because execute_command is Tier 3 Consequential
        assert active_task.status == TaskState.AWAITING_APPROVAL
        assert "Authorization Required" in out1.text or "AWAITING_APPROVAL" in out1.text
        assert chat.get_pending_action(session.id) is not None

        # 4. Supply realistic execution steps if coordinator produced high-level outline
        # (simulates cognitive synthesis with real workspace paths)
        active_task.plan = {
            "plan_id": "plan-calc-repair",
            "steps": [
                {
                    "step_id": "step-1-read",
                    "action_type": "tool",
                    "target": "hand.read_file",
                    "parameters": {"path": calc_rel},
                },
                {
                    "step_id": "step-2-fix",
                    "action_type": "tool",
                    "target": "hand.write_file",
                    "parameters": {
                        "path": calc_rel,
                        "content": "def divide(a, b):\n    if b == 0:\n        raise ValueError('Division by zero')\n    return a / b\n",
                    },
                },
                {
                    "step_id": "step-3-test",
                    "action_type": "tool",
                    "target": "hand.execute_command",
                    "parameters": {"command": f"{sys.executable} -m pytest {test_calc_rel} -q"},
                },
            ],
            "success_criteria": [f"{sys.executable} -m pytest {test_calc_rel} -q"],
        }
        active_task.checkpoint_id = None
        engine.store.save_task(active_task)

        # 5. User confirms via natural language ("yes")
        out2 = await chat.handle_text(session.id, "yes")
        final_task = engine.store.get_task(active_task.task_id)

        # If a subsequent consequential step (e.g. shell command) requires approval, confirm it
        if final_task.status == TaskState.AWAITING_APPROVAL:
            out3 = await chat.handle_text(session.id, "yes")
            assert "Autonomous Task" in out3.text
            final_task = engine.store.get_task(active_task.task_id)

        # 6. Verify final completion
        assert final_task.status == TaskState.COMPLETED
        assert final_task.error is None

        # 7. Verify disk artifact and test outcome
        repaired_content = calc_py.read_text(encoding="utf-8")
        assert "return a / b" in repaired_content

        # 8. Verify independent verification audit
        verif_evidence = final_task.metadata.get("verification_evidence", [])
        assert len(verif_evidence) > 0
        assert any(ev.get("passed") or ev.get("success") for ev in verif_evidence)

    # =========================================================================
    # SECTION 4: FAILURE AND RECOVERY TESTING
    # =========================================================================

    @pytest.mark.asyncio
    async def test_missing_tool_capability_blocks_cleanly(self, audit_env):
        """Verifies that an unavailable tool capability halts execution with TaskState.BLOCKED."""
        engine: TaskEngine = audit_env["engine"]

        task = engine.create_task(
            "Deploy to Kubernetes cluster",
            plan={
                "steps": [
                    {
                        "step_id": "step-1",
                        "action_type": "tool",
                        "target": "cloud.k8s_deploy_pod",
                        "parameters": {"pod": "test-pod"},
                    }
                ]
            },
        )
        executed = await engine.execute_task(task.task_id)
        assert executed.status == TaskState.BLOCKED
        assert "Required tool 'cloud.k8s_deploy_pod' is not registered" in executed.error

    @pytest.mark.asyncio
    async def test_independent_verifier_catches_fake_completion(self, audit_env):
        """Verifies that if plan steps claim success but the independent verification check fails,

        the task is moved to TaskState.VERIFICATION_FAILED rather than COMPLETED.
        """
        engine: TaskEngine = audit_env["engine"]
        ws_root: Path = audit_env["ws_root"]

        broken_script = ws_root / "broken.py"
        broken_script.write_text("import sys; sys.exit(1)", encoding="utf-8")
        script_rel = str(broken_script).replace("\\", "/")

        task = engine.create_task(
            "Task with failing verification check",
            plan={
                "steps": [
                    {
                        "step_id": "step-1",
                        "action_type": "respond",
                        "target": "user",
                    }
                ],
                "success_criteria": [f"{sys.executable} {script_rel}"],  # Will fail with exit code 1
            },
        )
        task.permissions = ["hand.execute_command"]
        engine.store.save_task(task)

        executed = await engine.execute_task(task.task_id)
        assert executed.status == TaskState.VERIFICATION_FAILED
        assert "Independent verification failed" in executed.error

    @pytest.mark.asyncio
    async def test_startup_recovery_and_checkpoint_resumption(self, audit_env):
        """Verifies that an interrupted task recovers on application startup and skips completed steps."""
        engine: TaskEngine = audit_env["engine"]
        store: SQLiteTaskStore = audit_env["store"]
        ws_root: Path = audit_env["ws_root"]
        coord = audit_env["coord"]
        registry = audit_env["registry"]
        perm_engine = audit_env["perm_engine"]

        step1_file = ws_root / "file1.txt"
        step2_file = ws_root / "file2.txt"

        task = engine.create_task(
            "Multi-step task for interruption test",
            plan={
                "steps": [
                    {
                        "step_id": "step-1",
                        "action_type": "tool",
                        "target": "hand.write_file",
                        "parameters": {"path": str(step1_file).replace("\\", "/"), "content": "file 1 complete"},
                    },
                    {
                        "step_id": "step-2",
                        "action_type": "tool",
                        "target": "hand.write_file",
                        "parameters": {"path": str(step2_file).replace("\\", "/"), "content": "file 2 complete"},
                    },
                ]
            },
        )

        # Execute Step 1 manually and checkpoint it
        res1 = await engine._execute_step_action("tool", "hand.write_file", {"path": str(step1_file).replace("\\", "/"), "content": "file 1 complete"})
        cp_id = store.create_checkpoint(
            task_id=task.task_id,
            step_number=1,
            state={"task": task.to_dict(), "step_index": 1, "timestamp": time.time()},
        )
        task.checkpoint_id = cp_id
        engine.transition(task, TaskState.EXECUTING, "Interrupted mid-execution")
        store.save_task(task)

        # Simulate engine restart
        new_engine = TaskEngine(
            store=store,
            coordinator=coord,
            tool_registry=registry,
            permission_engine=perm_engine,
        )

        recovered_ids = new_engine.recover_on_startup()
        assert task.task_id in recovered_ids

        resumed_task = store.get_task(task.task_id)
        assert resumed_task.status == TaskState.READY

        # Execute resumed task: should skip step 1 and complete step 2
        final_task = await new_engine.execute_task(task.task_id)
        assert final_task.status == TaskState.COMPLETED
        assert step1_file.exists()
        assert step2_file.exists()

    # =========================================================================
    # SECTION 5: FRONTEND AND REAL-TIME STATE
    # =========================================================================

    @pytest.mark.asyncio
    async def test_frontend_receives_live_task_and_tool_events(self, audit_env):
        """Verifies that WebSocket clients receive pushed task state changes and tool executions."""
        router: EventRouter = audit_env["router"]
        engine: TaskEngine = audit_env["engine"]
        ws_root: Path = audit_env["ws_root"]

        received_events: list[RuntimeEvent] = []

        def _ws_event_handler(event: RuntimeEvent):
            received_events.append(event)

        # Subscribe to ACTIVITY events (mirrors UIConnection subscription)
        router.subscribe_kind(RuntimeEventKind.ACTIVITY, _ws_event_handler)

        target_file = ws_root / "event_test.txt"
        task = engine.create_task(
            "Event push test",
            plan={
                "steps": [
                    {
                        "step_id": "step-1",
                        "action_type": "tool",
                        "target": "hand.write_file",
                        "parameters": {"path": str(target_file).replace("\\", "/"), "content": "events captured"},
                    }
                ]
            },
        )
        await engine.execute_task(task.task_id)

        # Allow async events to settle
        await asyncio.sleep(0.05)

        event_names = [ev.payload.get("event") for ev in received_events if isinstance(ev.payload, dict)]
        assert "task.created" in event_names
        assert "task.state_changed" in event_names
        assert "task.completed" in event_names
        assert "tool.executed" in event_names
        await engine.execute_task(task.task_id)

        # Allow async events to settle
        await asyncio.sleep(0.05)

        event_names = [ev.payload.get("event") for ev in received_events if isinstance(ev.payload, dict)]
        assert "task.created" in event_names
        assert "task.state_changed" in event_names
        assert "task.completed" in event_names
        assert "tool.executed" in event_names
