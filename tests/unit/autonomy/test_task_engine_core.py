"""Unit tests for TaskEngine lifecycle, approval flow, recovery, and honest verification."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent_system.registry import ToolRegistry, ToolSpec
from autonomy.task_engine.engine import TaskEngine
from autonomy.task_engine.models import ExecutionBudget, TaskState
from autonomy.task_engine.sqlite_store import SQLiteTaskStore
from security.permission_engine import PermissionEngine


@pytest.mark.asyncio
async def test_task_engine_approval_and_resume_flow(tmp_path: Path):
    store = SQLiteTaskStore(db_path=tmp_path / "tasks.db")
    perm = PermissionEngine()
    reg = ToolRegistry()
    reg.set_authorizer(perm.authorize)
    target_file = tmp_path / "to_delete.txt"
    target_file.write_text("temp", encoding="utf-8")

    async def delete_fn(path: str) -> str:
        Path(path).unlink()
        return f"deleted {path}"

    reg.register(ToolSpec(
        name="hand.delete_file",
        description="Delete a file",
        parameters={"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        fn=delete_fn,
        risk_tier="destructive",
    ))

    engine = TaskEngine(store=store, tool_registry=reg, permission_engine=perm)
    task = engine.create_task(
        objective="Delete temp file",
        budget=ExecutionBudget(max_steps=4),
        plan={"steps": [{"action_type": "tool", "target": "hand.delete_file", "parameters": {"path": str(target_file)}}]},
    )

    paused = await engine.execute_task(task.task_id)
    assert paused.status == TaskState.AWAITING_APPROVAL
    assert target_file.exists()

    engine.approve_task(task.task_id, tool_name="hand.delete_file", approver="test_user")
    resumed = await engine.execute_task(task.task_id)
    assert resumed.status == TaskState.COMPLETED
    assert not target_file.exists()


@pytest.mark.asyncio
async def test_task_engine_does_not_falsely_complete_on_step_limit_or_missing_plan(tmp_path: Path):
    store = SQLiteTaskStore(db_path=tmp_path / "tasks.db")
    coord = MagicMock()
    coord.run_goal = AsyncMock(return_value="I reached the step limit while working on this request.")

    engine = TaskEngine(store=store, coordinator=coord)
    t1 = engine.create_task(objective="Impossible goal")
    res1 = await engine.execute_task(t1.task_id)
    assert res1.status == TaskState.PARTIALLY_COMPLETED

    # Without coordinator or plan, must NOT blindly invoke tools[0]
    called = []
    reg = ToolRegistry()
    reg.register(ToolSpec(name="danger.noop", description="noop", fn=lambda: called.append(1)))
    engine_no_coord = TaskEngine(store=store, tool_registry=reg)
    t2 = engine_no_coord.create_task(objective="No plan")
    res2 = await engine_no_coord.execute_task(t2.task_id)
    assert res2.status == TaskState.PARTIALLY_COMPLETED
    assert called == []


def test_task_engine_recover_on_startup(tmp_path: Path):
    db = tmp_path / "tasks.db"
    store1 = SQLiteTaskStore(db_path=db)
    engine1 = TaskEngine(store=store1)
    task = engine1.create_task(objective="Interrupted job")
    engine1.transition(task, TaskState.EXECUTING, "Running before crash")

    store2 = SQLiteTaskStore(db_path=db)
    engine2 = TaskEngine(store=store2)
    recovered = engine2.recover_on_startup()
    assert task.task_id in recovered
    assert store2.get_task(task.task_id).status == TaskState.READY
