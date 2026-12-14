"""tests/integration/test_real_autonomous_loop.py

Automated integration test for Phase 2: Real Autonomous Execution Loop.
Verifies the complete 6-layer autonomous development loop on a controlled Python project.
"""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import pytest

from intelligence.gateway.model_gateway import UnifiedModelGateway
from intelligence.gateway.schemas import InferenceRequest, InferenceRole, InferenceStatus
from autonomy.task_engine.engine import TaskEngine
from autonomy.task_engine.models import TaskState
from autonomy.task_engine.sqlite_store import SQLiteTaskStore
from memory.manager import MemoryManager
from security.permission_engine import PermissionEngine
from agent_system.workspace_policy import WorkspacePolicy


@pytest.fixture
def workspace_env():
    with tempfile.TemporaryDirectory() as tmpdir:
        ws_root = Path(tmpdir) / "project"
        ws_root.mkdir()
        src_dir = ws_root / "src"
        src_dir.mkdir()
        tests_dir = ws_root / "tests"
        tests_dir.mkdir()

        calc_py = src_dir / "calculator.py"
        calc_py.write_text(
            'def add(a: int, b: int) -> int:\n'
            '    return a + b\n\n'
            'def multiply(a: int, b: int) -> int:\n'
            '    return a + b\n',  # Buggy: should be *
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

        yield {
            "root": ws_root,
            "calc_py": calc_py,
            "test_py": test_py,
            "tasks_db": str(tasks_db),
            "memory_db": str(memory_db),
        }


class TestRealAutonomousLoop:
    @pytest.mark.asyncio
    async def test_real_autonomous_repair_loop(self, workspace_env):
        ws_root = workspace_env["root"]
        calc_py = workspace_env["calc_py"]
        test_py = workspace_env["test_py"]
        tasks_db = workspace_env["tasks_db"]
        memory_db = workspace_env["memory_db"]

        gateway = UnifiedModelGateway()
        await gateway.initialize()

        workspace_policy = WorkspacePolicy(allowed_roots=[ws_root])
        perm_engine = PermissionEngine(workspace_policy=workspace_policy)
        perm_engine.grant_task_approval("hand.execute_command")

        task_store = SQLiteTaskStore(db_path=tasks_db)
        task_engine = TaskEngine(store=task_store)
        memory_mgr = MemoryManager(db_path=memory_db)

        try:
            # 1. Register task & lifecycle
            task = task_engine.create_task("Fix calculator multiply bug", priority=8)
            tid = task.task_id

            task_engine.transition(task, TaskState.UNDERSTANDING)
            task_engine.transition(task, TaskState.PLANNING)
            task_engine.transition(task, TaskState.RISK_ASSESSMENT)
            task_engine.transition(task, TaskState.READY)
            task_engine.transition(task, TaskState.EXECUTING)

            # 2. Observe initial test failure
            cmd = [sys.executable, "-m", "pytest", str(test_py)]
            init_res = subprocess.run(cmd, cwd=str(ws_root), capture_output=True, text=True)
            assert init_res.returncode != 0, "Initial test must fail"

            # Checkpoint 1
            cp1 = task_store.create_checkpoint(
                task_id=tid, step_number=1, state={"phase": "failure_observed"}
            )
            assert task_store.verify_checkpoint_integrity(cp1) is True

            # 3. Model diagnosis
            prompt = (
                f"Fix this code so multiply(3, 4) == 12:\n"
                f"```python\n{calc_py.read_text(encoding='utf-8')}\n```\n"
                "Output ONLY the corrected Python code in a ```python ... ``` codeblock."
            )
            diag_req = InferenceRequest(
                role=InferenceRole.CODING,
                messages=[{"role": "user", "content": prompt}],
                timeout_seconds=90.0,
            )
            diag_res = await gateway.generate(diag_req)
            assert diag_res.status == InferenceStatus.SUCCESS

            raw_text = diag_res.text
            if "```python" in raw_text:
                fixed_code = raw_text.split("```python")[1].split("```")[0].strip()
            elif "```" in raw_text:
                fixed_code = raw_text.split("```")[1].split("```")[0].strip()
            else:
                fixed_code = raw_text.strip()

            # 4. Authorized write
            mock_spec = type("ToolSpec", (), {"name": "hand.write_file", "risk_tier": "reversible"})()
            perm_engine.authorize(mock_spec, {"path": str(calc_py), "content": fixed_code})
            calc_py.write_text(fixed_code, encoding="utf-8")

            # Checkpoint 2
            cp2 = task_store.create_checkpoint(
                task_id=tid, step_number=2, state={"phase": "fix_applied"}
            )
            assert task_store.verify_checkpoint_integrity(cp2) is True

            # 5. Independent verification
            task_engine.transition(task, TaskState.OBSERVING)
            verify_res = subprocess.run(cmd, cwd=str(ws_root), capture_output=True, text=True)
            assert verify_res.returncode == 0, f"Tests must pass after fix:\n{verify_res.stdout}"

            # 6. Complete task & record memory
            task_engine.transition(task, TaskState.EVALUATING)
            task_engine.transition(task, TaskState.COMPLETED)
            assert task.status == TaskState.COMPLETED

            memory_mgr.record_task_outcome(
                task_id=tid,
                title="Calculator bug repair",
                steps=[{"step": 1, "status": "repaired"}],
                success=True,
                output="Verified with clean pytest",
            )
            assert memory_mgr.graph.get_node(f"task_{tid}") is not None

        finally:
            memory_mgr.close()
