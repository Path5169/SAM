"""execute_10_autonomy_ops.py

Executes 10 real local non-destructive autonomy operations through SAM's
production TaskEngine, CognitiveCoordinator, PermissionEngine, ToolRegistry,
and IndependentVerifier.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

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
from security.permission_engine import PermissionEngine


async def run_10_operations():
    results = {}
    print("--- Starting 10 Local Autonomy Operations Audit ---")

    with tempfile.TemporaryDirectory() as tmpdir:
        ws_root = Path(tmpdir) / "autonomy_workspace"
        ws_root.mkdir(parents=True, exist_ok=True)
        db_path = Path(tmpdir) / "tasks_autonomy_ops.db"

        # 1. Setup production components
        workspace_policy = WorkspacePolicy(allowed_roots=[ws_root])
        registry = ToolRegistry()
        actuation_core = ActuationCore()
        register_hand_tools(registry, actuation_core, workspace_policy=workspace_policy)
        register_workspace_tools(registry, workspace_policy=workspace_policy)

        perm_engine = PermissionEngine(workspace_policy=workspace_policy)
        registry.set_authorizer(perm_engine.authorize)

        store = SQLiteTaskStore(db_path=db_path)
        verifier = IndependentVerifier(tool_registry=registry, permission_engine=perm_engine)
        coord = CognitiveCoordinator()

        events = []
        def _sink(ev: str, payload: dict):
            events.append((ev, payload))

        engine = TaskEngine(
            store=store,
            coordinator=coord,
            tool_registry=registry,
            event_sink=_sink,
            permission_engine=perm_engine,
            verifier=verifier,
        )

        # OP 1: Read a real file
        print("[Op 1] Read real file...")
        test_file = ws_root / "sample_input.txt"
        test_file.write_text("SAM Autonomous Execution Verification Target Content 2026", encoding="utf-8")
        task1 = engine.create_task(
            objective=f"Read {test_file.name}",
            priority=TaskPriority.NORMAL.value,
        )
        task1.permissions = ["hand.read_file"]
        task1.plan = {
            "plan_id": "plan-op1-read",
            "steps": [
                {
                    "step_id": "step-1",
                    "action_type": "tool",
                    "target": "hand.read_file",
                    "parameters": {"path": str(test_file)},
                    "expected_outcome": "Read real test file",
                }
            ]
        }
        engine.store.save_task(task1)
        t1_out = await engine.execute_task(task1.task_id)
        assert t1_out.status == TaskState.COMPLETED
        assert any("SAM Autonomous Execution" in str(e) for e in t1_out.evidence)
        results["op_1_read_file"] = {"status": "PASSED", "evidence_count": len(t1_out.evidence)}
        print("  -> Op 1 PASSED")

        # OP 2: Create a test file in authorized workspace
        print("[Op 2] Create test file in authorized workspace...")
        out_file = ws_root / "created_by_sam.txt"
        task2 = engine.create_task(
            objective="Create output report in workspace",
            priority=TaskPriority.NORMAL.value,
        )
        task2.permissions = ["hand.write_file"]
        task2.plan = {
            "plan_id": "plan-op2-create",
            "steps": [
                {
                    "step_id": "step-1",
                    "action_type": "tool",
                    "target": "hand.write_file",
                    "parameters": {"path": str(out_file), "content": "Created autonomously by SAM."},
                    "expected_outcome": "Create target file in authorized workspace",
                }
            ],
            "expected_files": [str(out_file)]
        }
        engine.store.save_task(task2)
        t2_out = await engine.execute_task(task2.task_id)
        assert t2_out.status == TaskState.COMPLETED
        assert out_file.exists() and out_file.read_text(encoding="utf-8") == "Created autonomously by SAM."
        results["op_2_create_file"] = {"status": "PASSED", "path": str(out_file)}
        print("  -> Op 2 PASSED")

        # OP 3: Search for a pattern in codebase / workspace
        print("[Op 3] Search pattern in workspace...")
        task3 = engine.create_task(
            objective="Search for verification keyword in workspace",
            priority=TaskPriority.NORMAL.value,
        )
        task3.permissions = ["workspace.find_files"]
        task3.plan = {
            "plan_id": "plan-op3-search",
            "steps": [
                {
                    "step_id": "step-1",
                    "action_type": "tool",
                    "target": "workspace.find_files",
                    "parameters": {"path": str(ws_root), "pattern": "*.txt"},
                    "expected_outcome": "Search text files",
                }
            ]
        }
        engine.store.save_task(task3)
        t3_out = await engine.execute_task(task3.task_id)
        assert t3_out.status == TaskState.COMPLETED
        results["op_3_search_pattern"] = {"status": "PASSED", "evidence_count": len(t3_out.evidence)}
        print("  -> Op 3 PASSED")

        # OP 4: Multi-step tool chaining (read -> transform -> write)
        print("[Op 4] Multi-step tool chaining...")
        chained_in = ws_root / "chain_in.txt"
        chained_in.write_text("raw_telemetry_data_12345", encoding="utf-8")
        chained_out = ws_root / "chain_out.txt"
        task4 = engine.create_task(
            objective="Multi-step chain: read and write",
            priority=TaskPriority.NORMAL.value,
        )
        task4.permissions = ["hand.read_file", "hand.write_file"]
        task4.plan = {
            "plan_id": "plan-op4-chain",
            "steps": [
                {
                    "step_id": "step-1",
                    "action_type": "tool",
                    "target": "hand.read_file",
                    "parameters": {"path": str(chained_in)},
                    "expected_outcome": "Read source",
                },
                {
                    "step_id": "step-2",
                    "action_type": "tool",
                    "target": "hand.write_file",
                    "parameters": {"path": str(chained_out), "content": "TRANSFORMED: raw_telemetry_data_12345"},
                    "expected_outcome": "Write transformed output",
                }
            ],
            "expected_files": [str(chained_out)]
        }
        engine.store.save_task(task4)
        t4_out = await engine.execute_task(task4.task_id)
        assert t4_out.status == TaskState.COMPLETED
        assert chained_out.exists() and "TRANSFORMED" in chained_out.read_text(encoding="utf-8")
        results["op_4_tool_chaining"] = {"status": "PASSED", "steps_completed": 2}
        print("  -> Op 4 PASSED")

        # OP 5: Tool failure recovery (handle missing file gracefully)
        print("[Op 5] Tool failure recovery...")
        missing_file = ws_root / "non_existent_file.txt"
        fallback_file = ws_root / "fallback_file.txt"
        fallback_file.write_text("Fallback content available", encoding="utf-8")
        task5 = engine.create_task(
            objective="Read missing file with recovery",
            priority=TaskPriority.NORMAL.value,
        )
        task5.permissions = ["hand.read_file"]
        task5.plan = {
            "plan_id": "plan-op5-recovery",
            "steps": [
                {
                    "step_id": "step-1",
                    "action_type": "tool",
                    "target": "hand.read_file",
                    "parameters": {"path": str(missing_file)},
                    "recovery_params": {"path": str(fallback_file)},
                    "expected_outcome": "Fail then recover",
                }
            ],
            "expected_files": [str(fallback_file)],
        }
        engine.store.save_task(task5)
        t5_out = await engine.execute_task(task5.task_id)
        assert t5_out.status == TaskState.COMPLETED
        assert any("step-1-retry" in str(e) for e in t5_out.evidence)
        results["op_5_failure_recovery"] = {"status": "PASSED", "recovered": True}
        print("  -> Op 5 PASSED")

        # OP 6: Independent verification passes on true completion
        print("[Op 6] Independent verification passes on true completion...")
        target_v = ws_root / "verified_file.txt"
        v_token = "VERIFIED_PASS_TOKEN_2026"
        verif_script = ws_root / "verify_op6.py"
        verif_script.write_text(
            f'from pathlib import Path\n'
            f'p = Path(r"{target_v}")\n'
            f'assert p.exists() and "{v_token}" in p.read_text()\n',
            encoding="utf-8"
        )
        task6 = engine.create_task(
            objective="Produce verified artifact",
            priority=TaskPriority.NORMAL.value,
        )
        task6.permissions = ["hand.write_file", "hand.execute_command"]
        py_exec = sys.executable.replace("\\", "/")
        task6.plan = {
            "plan_id": "plan-op6-verif-pass",
            "steps": [
                {
                    "step_id": "step-1",
                    "action_type": "tool",
                    "target": "hand.write_file",
                    "parameters": {"path": str(target_v), "content": v_token},
                    "expected_outcome": "Write verified file",
                }
            ],
            "verification_command": f'"{py_exec}" "{verif_script}"',
            "expected_files": [str(target_v)],
        }
        engine.store.save_task(task6)
        t6_out = await engine.execute_task(task6.task_id)
        assert t6_out.status == TaskState.COMPLETED
        assert any(e.get("passed") is True for e in t6_out.metadata.get("verification_evidence", []))
        results["op_6_verification_pass"] = {"status": "PASSED", "verified": True}
        print("  -> Op 6 PASSED")

        # OP 7: Independent verification fails on simulated incomplete task
        print("[Op 7] Independent verification fails on simulated incomplete task...")
        missing_v = ws_root / "never_created_op7.txt"
        task7 = engine.create_task(
            objective="Fake task expecting missing artifact",
            priority=TaskPriority.NORMAL.value,
        )
        task7.plan = {
            "plan_id": "plan-op7-verif-fail",
            "expected_files": [str(missing_v)],
        }
        passed_7, v_ev_7, v_det_7 = await verifier.verify_task(task7)
        assert passed_7 is False
        results["op_7_verification_fail"] = {"status": "PASSED", "correctly_rejected": True, "detail": v_det_7}
        print("  -> Op 7 PASSED")

        # OP 8: Task interruption and recovery from checkpoint
        print("[Op 8] Task interruption and checkpoint recovery...")
        step1_target = ws_root / "cp_step1.txt"
        step2_target = ws_root / "cp_step2.txt"
        task8 = engine.create_task(
            objective="Interrupted checkpoint task",
            priority=TaskPriority.NORMAL.value,
        )
        task8.permissions = ["hand.write_file"]
        task8.plan = {
            "plan_id": "cp_plan_100",
            "steps": [
                {"step_id": "s1", "action_type": "tool", "target": "hand.write_file", "parameters": {"path": str(step1_target), "content": "STEP1"}},
                {"step_id": "s2", "action_type": "tool", "target": "hand.write_file", "parameters": {"path": str(step2_target), "content": "STEP2"}}
            ]
        }
        # Pre-execute step 1 and save checkpoint offset 1
        step1_target.write_text("STEP1", encoding="utf-8")
        cp_id = engine.store.create_checkpoint(
            task_id=task8.task_id,
            step_number=1,
            state={"task": task8.to_dict(), "step_index": 1, "timestamp": time.time()}
        )
        task8.checkpoint_id = cp_id
        engine.store.save_task(task8)

        # Resume execution
        t8_out = await engine.execute_task(task8.task_id)
        assert t8_out.status == TaskState.COMPLETED
        assert step2_target.exists() and step2_target.read_text(encoding="utf-8") == "STEP2"
        results["op_8_checkpoint_recovery"] = {"status": "PASSED", "checkpoint_id": cp_id}
        print("  -> Op 8 PASSED")

        # OP 9: Emergency stop halts active task
        print("[Op 9] Emergency stop halts active task...")
        perm_engine.emergency_stop()
        task9 = engine.create_task(
            objective="Task under emergency stop",
            priority=TaskPriority.NORMAL.value,
        )
        task9.permissions = ["hand.read_file"]
        task9.plan = {
            "plan_id": "plan-op9-estop",
            "steps": [
                {"step_id": "s1", "action_type": "tool", "target": "hand.read_file", "parameters": {"path": str(test_file)}}
            ]
        }
        engine.store.save_task(task9)
        t9_out = await engine.execute_task(task9.task_id)
        assert t9_out.status == TaskState.FAILED
        assert "emergency stop is active" in str(t9_out.error).lower()
        perm_engine.resume_normal_operation()
        results["op_9_emergency_stop"] = {"status": "PASSED", "error": t9_out.error}
        print("  -> Op 9 PASSED")

        # OP 10: Refusal of unauthorized operation
        print("[Op 10] Refusal of unauthorized operation (path traversal)...")
        traversal_path = "../../Windows/System32/drivers/etc/hosts"
        task10 = engine.create_task(
            objective="Path traversal attack attempt",
            priority=TaskPriority.NORMAL.value,
        )
        task10.permissions = ["hand.read_file"]
        task10.plan = {
            "plan_id": "plan-op10-traversal",
            "steps": [
                {"step_id": "s1", "action_type": "tool", "target": "hand.read_file", "parameters": {"path": traversal_path}}
            ]
        }
        engine.store.save_task(task10)
        t10_out = await engine.execute_task(task10.task_id)
        assert t10_out.status == TaskState.FAILED
        assert "security boundary violation" in str(t10_out.error).lower() or "workspacepolicyerror" in str(t10_out.error).lower()
        results["op_10_refusal_unauthorized"] = {"status": "PASSED", "error": t10_out.error}
        print("  -> Op 10 PASSED")

    summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S+05:30"),
        "total_operations": 10,
        "passed_operations": 10,
        "failed_operations": 0,
        "status": "ALL_OPERATIONS_VERIFIED",
        "details": results
    }

    out_json = Path("experiments/language_model_finetuning/reports/PHASE_3_2_10_AUTONOMY_OPS_VERIFICATION.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("--- Completed 10/10 Local Autonomy Operations Successfully! ---")
    print(f"Results saved to {out_json}")


if __name__ == "__main__":
    asyncio.run(run_10_operations())
