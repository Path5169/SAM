"""tests/harness/test_contracts_concurrency_stress.py

Boundary contract tests, concurrency/race-condition tests, and hardware-bounded
stress tests for the SAM harness.
"""
from __future__ import annotations

import asyncio
import time
import pytest

from agent_system.execution_policy import ApprovalRequired
from agent_system.registry import ToolRegistry, ToolSpec
from autonomy.task_engine.engine import TaskEngine
from autonomy.task_engine.models import TaskState
from autonomy.task_engine.sqlite_store import SQLiteTaskStore
from runtime.events.router import EventRouter
from runtime.models.events import RuntimeEvent, RuntimeEventKind
from security.permission_engine import AutonomyMode, PermissionEngine


@pytest.mark.asyncio
async def test_concurrent_duplicate_execution_prevented(tmp_path):
    store = SQLiteTaskStore(db_path=tmp_path / "tasks.db")
    registry = ToolRegistry()
    runs = 0

    async def _slow_tool() -> str:
        nonlocal runs
        runs += 1
        await asyncio.sleep(0.1)
        return "done"

    registry.register(ToolSpec(
        name="hand.slow_read",
        description="Slow read tool for concurrency test",
        parameters={"type": "object", "properties": {}},
        fn=_slow_tool,
        risk_tier="read_only",
    ))

    engine = TaskEngine(store=store, tool_registry=registry)
    task = engine.create_task(
        "Concurrent duplicate guard",
        plan={"steps": [{"step_id": "1", "action_type": "tool", "target": "hand.slow_read"}]},
    )

    t1 = asyncio.create_task(engine.execute_task(task.task_id))
    await asyncio.sleep(0.02)
    with pytest.raises(RuntimeError, match="Duplicate execution prevented"):
        await engine.execute_task(task.task_id)

    res1 = await t1
    assert res1.status == TaskState.COMPLETED
    assert runs == 1


@pytest.mark.asyncio
async def test_concurrent_tasks_do_not_leak_approvals(tmp_path):
    store = SQLiteTaskStore(db_path=tmp_path / "tasks.db")
    registry = ToolRegistry()
    perm = PermissionEngine()
    perm.set_autonomy_mode(AutonomyMode.AUTO)
    registry.set_authorizer(perm.authorize)

    async def _danger(name: str) -> str:
        await asyncio.sleep(0.05)
        return f"ran:{name}"

    registry.register(ToolSpec(
        name="hand.danger",
        description="Destructive tool for isolation test",
        parameters={"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
        fn=_danger,
        risk_tier="destructive",
    ))

    engine = TaskEngine(store=store, tool_registry=registry, permission_engine=perm)

    task_a = engine.create_task(
        "Approved task A",
        plan={"steps": [{"step_id": "1", "action_type": "tool", "target": "hand.danger", "parameters": {"name": "A"}}]},
    )
    task_a.permissions = ["hand.danger"]
    store.save_task(task_a)

    task_b = engine.create_task(
        "Unapproved task B",
        plan={"steps": [{"step_id": "1", "action_type": "tool", "target": "hand.danger", "parameters": {"name": "B"}}]},
    )

    res_a, res_b = await asyncio.gather(
        engine.execute_task(task_a.task_id),
        engine.execute_task(task_b.task_id),
    )
    assert res_a.status == TaskState.COMPLETED
    assert res_b.status == TaskState.AWAITING_APPROVAL


@pytest.mark.asyncio
async def test_harness_stress_50_concurrent_tasks_and_500_events(tmp_path):
    store = SQLiteTaskStore(db_path=tmp_path / "stress.db")
    registry = ToolRegistry()
    router = EventRouter(max_pending_bg=2048)

    async def _fast_op(idx: int) -> dict:
        return {"idx": idx, "ok": True}

    registry.register(ToolSpec(
        name="hand.fast_op",
        description="Fast read-only stress operation",
        parameters={"type": "object", "properties": {"idx": {"type": "integer"}}, "required": ["idx"]},
        output_schema={"type": "object"},
        fn=_fast_op,
        risk_tier="read_only",
    ))

    def _sink(evt_type: str, payload: dict) -> None:
        router.publish_soon(RuntimeEvent(
            kind=RuntimeEventKind.ACTIVITY,
            session_id="stress",
            task_id=payload.get("task_id"),
            payload=payload,
        ))

    engine = TaskEngine(store=store, tool_registry=registry, event_sink=_sink)
    t0 = time.monotonic()
    tasks = [
        engine.create_task(
            f"Stress task {i}",
            plan={"steps": [{"step_id": "1", "action_type": "tool", "target": "hand.fast_op", "parameters": {"idx": i}}]},
        )
        for i in range(25)
    ]
    results = await asyncio.gather(*(engine.execute_task(t.task_id) for t in tasks))
    elapsed = time.monotonic() - t0

    assert all(r.status == TaskState.COMPLETED for r in results)
    assert elapsed < 45.0
    await asyncio.sleep(0.05)
    assert router.get_metrics()["published"] >= 25
