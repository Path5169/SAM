"""scripts/verify_real_autonomous_loop.py

Phase 2, Section 3: Real Autonomous Execution Loop Validation.
Uses real local Ollama models (Qwen 2.5 7B & DeepSeek Coder V2), real tool operations,
real TaskEngine 9-stage lifecycle, SHA-256 checkpoints, and real MemoryManager.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from intelligence.gateway.model_gateway import UnifiedModelGateway
from intelligence.gateway.schemas import InferenceRequest, InferenceRole, InferenceStatus
from autonomy.task_engine.engine import TaskEngine
from autonomy.task_engine.models import TaskState
from autonomy.task_engine.sqlite_store import SQLiteTaskStore
from memory.manager import MemoryManager
from security.permission_engine import PermissionEngine
from agent_system.workspace_policy import WorkspacePolicy

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("autonomous_loop")


async def run_autonomous_validation():
    report = {
        "timestamp": time.time(),
        "objective": "Inspect repository, find failing test, fix calculator bug, verify with pytest",
        "stages": [],
        "evidence": {},
    }

    # Setup disposable test workspace
    with tempfile.TemporaryDirectory() as tmpdir:
        ws_root = Path(tmpdir) / "calc_project"
        ws_root.mkdir()
        src_dir = ws_root / "src"
        src_dir.mkdir()
        tests_dir = ws_root / "tests"
        tests_dir.mkdir()

        # Create initial buggy code
        calc_py = src_dir / "calculator.py"
        calc_py.write_text(
            '"""Simple calculator library."""\n\n'
            'def add(a: int, b: int) -> int:\n'
            '    return a + b\n\n'
            'def multiply(a: int, b: int) -> int:\n'
            '    # BUG: addition instead of multiplication\n'
            '    return a + b\n',
            encoding="utf-8",
        )

        test_py = tests_dir / "test_calculator.py"
        test_py.write_text(
            'from src.calculator import add, multiply\n\n'
            'def test_add():\n'
            '    assert add(2, 3) == 5\n\n'
            'def test_multiply():\n'
            '    assert multiply(3, 4) == 12\n',
            encoding="utf-8",
        )

        tasks_db = Path(tmpdir) / "tasks.db"
        memory_db = Path(tmpdir) / "memory.db"

        # 1. Initialize Subsystems
        logger.info("Step 1: Initializing 6-Layer Subsystems with Real Model Gateway...")
        gateway = UnifiedModelGateway()
        await gateway.initialize()

        workspace_policy = WorkspacePolicy(allowed_roots=[ws_root])
        perm_engine = PermissionEngine(workspace_policy=workspace_policy)
        perm_engine.grant_task_approval("hand.execute_command")

        task_store = SQLiteTaskStore(db_path=str(tasks_db))
        task_engine = TaskEngine(store=task_store)
        memory_mgr = MemoryManager(db_path=str(memory_db))

        # 2. Stage 1: RECEIVED & UNDERSTANDING
        objective = "Fix the failing test in tests/test_calculator.py by modifying src/calculator.py"
        task = task_engine.create_task(objective=objective, priority=9)
        tid = task.task_id
        logger.info("Task created [%s]: %s", tid, objective)

        task_engine.transition(task, TaskState.UNDERSTANDING, "Analyzing objective and inspecting workspace")
        report["stages"].append("UNDERSTANDING")

        # Inspect workspace files
        files_found = [str(p.relative_to(ws_root)) for p in ws_root.rglob("*.py")]
        logger.info("Workspace files found: %s", files_found)
        report["evidence"]["initial_files"] = files_found

        # 3. Stage 2: PLANNING & RISK ASSESSMENT
        task_engine.transition(task, TaskState.PLANNING, "Formulating repair plan")
        task_engine.transition(task, TaskState.RISK_ASSESSMENT, "Assessing permissions for workspace edits and pytest")
        report["stages"].extend(["PLANNING", "RISK_ASSESSMENT"])

        # 4. Stage 3: READY & Initial Test Execution (Observe failure)
        task_engine.transition(task, TaskState.READY, "Environment prepared")
        task_engine.transition(task, TaskState.EXECUTING, "Running initial test suite to observe failure")
        report["stages"].extend(["READY", "EXECUTING"])

        # Run pytest in workspace
        cmd = [sys.executable, "-m", "pytest", str(test_py)]
        init_res = subprocess.run(cmd, cwd=str(ws_root), capture_output=True, text=True)
        logger.info("Initial pytest exit code: %d", init_res.returncode)
        assert init_res.returncode != 0, "Initial test should fail"
        report["evidence"]["initial_test_failure"] = init_res.stdout + init_res.stderr

        # Record checkpoint of initial failure state
        cp1 = task_store.create_checkpoint(
            task_id=tid,
            step_number=1,
            state={"status": "initial_test_failed", "stdout": init_res.stdout[:500]},
        )
        assert task_store.verify_checkpoint_integrity(cp1) is True
        logger.info("Checkpoint 1 created: %s (SHA-256 verified)", cp1)

        # 5. Stage 4: Real Local Model Diagnosis & Repair
        logger.info("Step 5: Invoking Real Local Model to diagnose and fix code...")
        failing_code = calc_py.read_text(encoding="utf-8")
        test_code = test_py.read_text(encoding="utf-8")
        failure_output = init_res.stdout

        prompt = (
            f"Given this Python code:\n```python\n{failing_code}\n```\n"
            f"And this test file:\n```python\n{test_code}\n```\n"
            f"Which produced this pytest failure:\n{failure_output}\n\n"
            "Provide the complete, corrected Python code for `src/calculator.py`.\n"
            "Output ONLY the Python code inside a ```python ... ``` markdown codeblock, nothing else."
        )

        t_diag_start = time.perf_counter()
        diag_req = InferenceRequest(
            role=InferenceRole.CODING,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            timeout_seconds=90.0,
        )
        diag_res = await gateway.generate(diag_req)
        t_diag = time.perf_counter() - t_diag_start
        logger.info("Model [%s] completed repair suggestion in %.1fs (tokens: %s in, %s out)",
                    diag_res.model_id, t_diag, diag_res.tokens_in, diag_res.tokens_out)
        report["evidence"]["model_used"] = diag_res.model_id
        report["evidence"]["model_duration_s"] = t_diag

        # Extract code from response
        raw_text = diag_res.text
        if "```python" in raw_text:
            fixed_code = raw_text.split("```python")[1].split("```")[0].strip()
        elif "```" in raw_text:
            fixed_code = raw_text.split("```")[1].split("```")[0].strip()
        else:
            fixed_code = raw_text.strip()

        logger.info("Extracted code fix:\n%s", fixed_code)
        report["evidence"]["code_fix"] = fixed_code

        # 6. Apply fix with PermissionEngine verification
        mock_spec = type("ToolSpec", (), {"name": "hand.write_file", "risk_tier": "reversible"})()
        perm_engine.authorize(mock_spec, {"path": str(calc_py), "content": fixed_code})

        calc_py.write_text(fixed_code, encoding="utf-8")

        # Record checkpoint after fix
        cp2 = task_store.create_checkpoint(
            task_id=tid,
            step_number=2,
            state={"status": "fix_applied", "fixed_bytes": len(fixed_code)},
        )
        assert task_store.verify_checkpoint_integrity(cp2) is True
        logger.info("Checkpoint 2 created: %s (SHA-256 verified)", cp2)

        # 7. Stage 5: OBSERVING & Independent Verification
        task_engine.transition(task, TaskState.OBSERVING, "Re-running test suite to verify fix")
        verify_res = subprocess.run(cmd, cwd=str(ws_root), capture_output=True, text=True)
        logger.info("Verification pytest exit code: %d", verify_res.returncode)
        logger.info("Pytest output:\n%s", verify_res.stdout)
        report["evidence"]["verification_pytest_output"] = verify_res.stdout

        assert verify_res.returncode == 0, f"Pytest failed after repair:\n{verify_res.stdout}"
        assert "2 passed" in verify_res.stdout

        # 8. Stage 6: EVALUATING & COMPLETED
        task_engine.transition(task, TaskState.EVALUATING, "Confirming independent test pass")
        task_engine.transition(task, TaskState.COMPLETED, "Calculator bug repaired and verified with clean pytest")
        report["stages"].extend(["OBSERVING", "EVALUATING", "COMPLETED"])

        # 9. Record into MemoryManager
        memory_mgr.record_task_outcome(
            task_id=tid,
            title="Calculator multiply bug repair",
            steps=[
                {"step": 1, "action": "run_initial_tests", "result": "failed"},
                {"step": 2, "action": "llm_diagnose_and_repair", "model": diag_res.model_id},
                {"step": 3, "action": "apply_fix", "target": str(calc_py)},
                {"step": 4, "action": "verify_pytest", "result": "passed"},
            ],
            success=True,
            output="Repaired multiply() in src/calculator.py; 2 tests passed.",
        )

        # Confirm MemoryManager persisted outcome
        node = memory_mgr.graph.get_node(f"task_{tid}")
        assert node is not None
        assert node.attributes["success"] is True

        memory_mgr.close()

        # Save Report
        report_file = ROOT / "reports" / "real_autonomous_execution_evidence.json"
        report_file.parent.mkdir(parents=True, exist_ok=True)
        report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
        logger.info("Autonomous execution validation succeeded! Report saved to %s", report_file)
        print("REAL_AUTONOMOUS_LOOP_VALIDATION_PASSED")


if __name__ == "__main__":
    asyncio.run(run_autonomous_validation())
