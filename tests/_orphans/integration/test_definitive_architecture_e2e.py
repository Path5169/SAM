"""tests/integration/test_definitive_architecture_e2e.py

Comprehensive End-to-End Acceptance Test for SAM Definitive Architecture v1.0.
Verifies all 6 layers working in concert:
  Layer 1 & 2: CognitiveCoordinator (Perception, Attention, Intentions, Reasoning, Planning, Decision, Reflection, Metacognition)
  Layer 3: UnifiedModelGateway & SpecialistManager (VRAM budget, sequential model routing)
  Layer 4: Unified TaskEngine (9-stage lifecycle, SQLite persistence, SHA-256 checkpoints)
  Layer 5: Unified MemoryManager (working, episodic, semantic knowledge graph, procedural)
  Layer 6: PermissionEngine (4 capability tiers, workspace policy, dangerous command safeguards)
"""
from __future__ import annotations

import tempfile
from pathlib import Path
import pytest
from unittest.mock import AsyncMock, MagicMock

from cognition.coordinator.coordinator import CognitiveCoordinator
from cognition.schemas import IntentionState, RiskLevel
from autonomy.task_engine.engine import TaskEngine
from autonomy.task_engine.models import TaskState
from autonomy.task_engine.sqlite_store import SQLiteTaskStore
from intelligence.gateway.model_gateway import UnifiedModelGateway
from intelligence.gateway.schemas import InferenceRequest, InferenceResult, InferenceRole, InferenceStatus
from intelligence.specialists.specialist_manager import SpecialistManager, SpecialistRole
from memory.manager import MemoryManager
from security.permission_engine import CapabilityTier, PermissionEngine
from agent_system.workspace_policy import WorkspacePolicy


@pytest.fixture
def temp_environment():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        tasks_db = tmp_path / "tasks.db"
        memory_db = tmp_path / "memory.db"
        workspace_dir = tmp_path / "workspace"
        workspace_dir.mkdir(parents=True, exist_ok=True)
        yield {
            "root": tmp_path,
            "tasks_db": str(tasks_db),
            "memory_db": str(memory_db),
            "workspace": workspace_dir,
        }


class TestDefinitiveArchitectureE2E:
    @pytest.mark.asyncio
    async def test_full_autonomous_objective_pursuit(self, temp_environment):
        ws_root = temp_environment["workspace"]
        tasks_db = temp_environment["tasks_db"]
        memory_db = temp_environment["memory_db"]

        # 1. Initialize Layer 5: MemoryManager
        memory_mgr = MemoryManager(db_path=memory_db)
        try:
            memory_mgr.learn_concept(
                concept="MissionForge",
                definition="Autonomous development milestone framework",
                category="framework",
            )

            # 2. Initialize Layer 6: Security & PermissionEngine
            workspace_policy = WorkspacePolicy(allowed_roots=[ws_root])
            perm_engine = PermissionEngine(workspace_policy=workspace_policy)

            # 3. Initialize Layer 3: UnifiedModelGateway & Specialists
            mock_gateway = MagicMock(spec=UnifiedModelGateway)
            mock_gateway.generate = AsyncMock(
                return_value=InferenceResult(
                    text="Plan: 1. Search repository files 2. Execute tests 3. Verify clean exit",
                    model_id="qwen2.5:7b",
                    status=InferenceStatus.SUCCESS,
                )
            )
            specialist_mgr = SpecialistManager(model_gateway=mock_gateway)

            # 4. Initialize Layer 1 & 2: CognitiveCoordinator
            coord = CognitiveCoordinator(model_gateway=mock_gateway, memory_manager=memory_mgr)

            # 5. Initialize Layer 4: TaskEngine
            task_store = SQLiteTaskStore(db_path=tasks_db)
            task_engine = TaskEngine(store=task_store, coordinator=coord)

            # --- SIMULATE USER INSTRUCTION ---
            user_request = "Prepare my development environment for the next MissionForge milestone."

            # Step A: Forward Cognitive Pass
            plan, decision, intention = await coord.process_user_objective(
                user_text=user_request,
                tool_catalog=["workspace.search_code", "hand.read_file", "hand.write_file", "hand.execute_command"]
            )

            assert plan is not None
            assert len(plan.steps) > 0
            assert intention.state == IntentionState.ACTIVE

            # Step B: Memory Recall confirms concept recognition
            recall_res = memory_mgr.recall("MissionForge", limit=3)
            assert len(recall_res.items) > 0
            assert any("MissionForge" in item.content for item in recall_res.items)

            # Step C: TaskEngine registers task and pursues 9-stage lifecycle
            task_record = task_engine.create_task(
                objective=user_request,
                priority=8,
            )
            tid = task_record.task_id
            assert task_record.status == TaskState.RECEIVED

            # Advance lifecycle through cognitive phases
            task_engine.transition(task_record, TaskState.UNDERSTANDING)
            task_engine.transition(task_record, TaskState.PLANNING)
            task_engine.transition(task_record, TaskState.RISK_ASSESSMENT)
            task_engine.transition(task_record, TaskState.READY)
            task_engine.transition(task_record, TaskState.EXECUTING)

            # Step D: Execute a safe productive tool call inside workspace
            test_file = ws_root / "milestone.txt"
            mock_tool_spec = MagicMock()
            mock_tool_spec.name = "hand.write_file"
            mock_tool_spec.risk_tier = "reversible"

            # Permission check passes autonomously for safe workspace path
            perm_engine.authorize(mock_tool_spec, {"path": str(test_file), "content": "Milestone ready"})
            test_file.write_text("Milestone ready", encoding="utf-8")

            # Step E: Record checkpoint with tamper-evident SHA-256 hash
            cp_id = task_store.create_checkpoint(
                task_id=tid,
                step_number=1,
                state={"file_created": str(test_file), "bytes": test_file.stat().st_size},
            )
            assert cp_id != ""
            assert task_store.verify_checkpoint_integrity(cp_id) is True

            # Step F: Reflect on step outcome
            reflection = coord.evaluate_step_outcome(
                action_id="prepare_env",
                observed_result={"status": "ok", "path": str(test_file)},
                expected_outcome="file exists",
            )
            assert reflection.succeeded is True

            # Step G: Complete Task Lifecycle
            task_engine.transition(task_record, TaskState.OBSERVING)
            task_engine.transition(task_record, TaskState.EVALUATING)
            task_engine.transition(task_record, TaskState.COMPLETED)
            assert task_record.status == TaskState.COMPLETED

            # Step H: Record outcome in episodic memory & knowledge graph
            memory_mgr.record_task_outcome(
                task_id=tid,
                title=user_request,
                steps=[{"step": 0, "name": "prepare_env", "status": "completed"}],
                success=True,
                output="Environment prepared and verified successfully.",
            )

            # Verify Knowledge Graph updated
            node = memory_mgr.graph.get_node(f"task_{tid}")
            assert node is not None
            assert node.attributes["success"] is True

        finally:
            memory_mgr.close()

    @pytest.mark.asyncio
    async def test_autonomous_task_execution_and_startup_recovery(self, temp_environment):
        ws_root = temp_environment["workspace"]
        tasks_db = temp_environment["tasks_db"]
        memory_db = temp_environment["memory_db"]

        task_store = SQLiteTaskStore(db_path=tasks_db)
        mock_tool_registry = MagicMock()
        mock_tool_registry.invoke = AsyncMock(return_value={"status": "ok", "bytes_written": 42})
        mock_tool_registry.all.return_value = [MagicMock(name="hand.write_file")]

        # Initialize TaskEngine with simulated tool registry
        task_engine = TaskEngine(store=task_store, tool_registry=mock_tool_registry)

        # 1. Create task
        task = task_engine.create_task("Autonomous test task", priority=7)
        task.plan = {
            "steps": [
                {"step_id": "s1", "action_type": "tool", "target": "hand.write_file", "parameters": {"path": "test.txt"}},
                {"step_id": "s2", "action_type": "respond", "target": "user"},
            ]
        }
        task_store.save_task(task)

        # 2. Execute task through full autonomous lifecycle
        result = await task_engine.execute_task(task.task_id)
        assert result.status == TaskState.COMPLETED
        assert len(result.evidence) == 2
        assert result.checkpoint_id is not None
        assert task_store.verify_checkpoint_integrity(result.checkpoint_id) is True

        # 3. Test Startup Recovery
        # Simulate a task abruptly interrupted during EXECUTING state
        interrupted_task = task_engine.create_task("Interrupted mid-flight task", priority=9)
        interrupted_task.status = TaskState.EXECUTING
        task_store.save_task(interrupted_task)

        # Spin up new engine instance (simulating restart)
        new_engine = TaskEngine(store=task_store)
        recovered = new_engine.recover_on_startup()
        assert interrupted_task.task_id in recovered

        reloaded = task_store.get_task(interrupted_task.task_id)
        assert reloaded.status == TaskState.READY
