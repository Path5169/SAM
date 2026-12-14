"""Regression tests for TaskEngine approval & step-action fixes."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent_system.execution_policy import ApprovalRequired
from autonomy.task_engine.engine import TaskEngine
from autonomy.task_engine.models import TaskState
from autonomy.task_engine.sqlite_store import SQLiteTaskStore


@pytest.mark.asyncio
async def test_task_engine_retry_approval_required_pauses_awaiting_approval(tmp_path: Path):
    """If a retried step raises ApprovalRequired, TaskEngine must pause in AWAITING_APPROVAL, not fail."""
    store = SQLiteTaskStore(db_path=tmp_path / "tasks.db")
    registry = MagicMock()
    registry.all.return_value = []
    registry.get.return_value = MagicMock(parameters=None)

    call_count = 0

    async def fake_execute(tool_name: str, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise RuntimeError("transient tool error")
        raise ApprovalRequired(tool_name, kwargs, "destructive")

    registry.execute = fake_execute

    coordinator = MagicMock()
    coordinator.replan_failed_step = AsyncMock(
        return_value={"tool": "hand.write_file", "args": {"path": "x.txt", "content": "hi"}}
    )

    engine = TaskEngine(store=store, coordinator=coordinator, tool_registry=registry)
    task = engine.create_task(
        objective="Write file x.txt",
        plan={
            "steps": [
                {"step_id": "s1", "action_type": "tool", "target": "hand.write_file", "parameters": {"path": "x.txt", "content": "hi"}}
            ]
        },
    )

    result = await engine.execute_task(task.task_id)
    assert result.status == TaskState.AWAITING_APPROVAL
    assert result.metadata.get("pending_approval", {}).get("tool") == "hand.write_file"


@pytest.mark.asyncio
async def test_task_engine_infers_tool_action_type_when_omitted(tmp_path: Path):
    """Plan steps with 'tool' key but no 'action_type' must still invoke ToolRegistry."""
    store = SQLiteTaskStore(db_path=tmp_path / "tasks.db")
    invoked: list[tuple[str, dict]] = []

    registry = MagicMock()
    registry.all.return_value = []
    registry.get.return_value = MagicMock(parameters=None)

    async def fake_execute(tool_name: str, **kwargs):
        invoked.append((tool_name, kwargs))
        return {"status": "ok"}

    registry.execute = fake_execute

    engine = TaskEngine(store=store, tool_registry=registry)
    task = engine.create_task(
        objective="List dir",
        plan={"steps": [{"tool": "hand.list_dir", "params": {"path": str(tmp_path)}}]},
    )

    result = await engine.execute_task(task.task_id)
    assert result.status == TaskState.COMPLETED
    assert invoked == [("hand.list_dir", {"path": str(tmp_path)})]


@pytest.mark.asyncio
async def test_planner_ambiguous_destructive_clarifies():
    """Ambiguous destructive requests like 'Delete the file.' must clarify instead of calling tools."""
    from brain.executive.planner import Planner
    planner = Planner.__new__(Planner)
    ctx = MagicMock()
    ctx.raw_input = "Delete the file."
    ctx.active_goal = None
    ctx.working_context = {}
    ctx.uncertainty = MagicMock(summary=lambda: {})

    plan = await planner.plan(ctx)
    assert len(plan.steps) == 1
    assert plan.steps[0].type == "respond"
    assert "clarify" in plan.rationale or "which specific file" in plan.steps[0].payload["content"].lower()


def test_planner_parse_rejects_echoed_json_and_raw_tool_envelope():
    """Planner._parse must never surface echoed internal context JSON or raw tool_name JSON."""
    from brain.executive.planner import Planner
    planner = Planner.__new__(Planner)
    ctx = MagicMock()
    ctx.active_goal = None
    ctx.working_context = {}
    ctx.uncertainty = MagicMock(summary=lambda: {})

    echoed = '{"context": {"focus": null}, "knowledge": [], "self": {}, "uncertainty": {}}'
    assert planner._parse(echoed, ctx, allow_raw_fallback=False) is None
    fallback_plan = planner._parse(echoed, ctx, allow_raw_fallback=True)
    assert fallback_plan is not None
    assert "context" not in fallback_plan.steps[0].payload["content"].lower()

    raw_tool = '{"tool_name": "execute_app_action", "tool_args": {"action": "delete_file"}}'
    assert planner._parse(raw_tool, ctx, allow_raw_fallback=False) is None
    fallback_tool_plan = planner._parse(raw_tool, ctx, allow_raw_fallback=True)
    assert fallback_tool_plan is not None
    assert "tool_name" not in fallback_tool_plan.steps[0].payload["content"]

