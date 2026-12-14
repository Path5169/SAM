"""tests/harness/test_state_machine_and_recovery.py

Comprehensive tests for TaskEngine strict state machine, parameter-bound
approvals, budget enforcement, and crash recovery reconciliation.
"""
from __future__ import annotations

import asyncio
import pytest

from agent_system.execution_policy import ApprovalRequired
from agent_system.registry import ToolRegistry, ToolSpec
from autonomy.task_engine.engine import TaskEngine
from autonomy.task_engine.models import (
    ExecutionBudget,
    InvalidStateTransitionError,
    TaskState,
)
from autonomy.task_engine.sqlite_store import SQLiteTaskStore
from security.permission_engine import AutonomyMode, PermissionEngine


@pytest.mark.asyncio
async def test_invalid_state_transitions_rejected(tmp_path):
    store = SQLiteTaskStore(db_path=tmp_path / "tasks.db")
    engine = TaskEngine(store=store)
    task = engine.create_task("Test strict transitions")

    # Cannot jump directly from RECEIVED to COMPLETED
    with pytest.raises(InvalidStateTransitionError):
        engine.transition(task, TaskState.COMPLETED, "illegal jump")

    # Cannot jump from EXECUTING to COMPLETED without VERIFYING
    engine.transition(task, TaskState.PLANNING, "plan")
    engine.transition(task, TaskState.READY, "ready")
    engine.transition(task, TaskState.EXECUTING, "exec")
    with pytest.raises(InvalidStateTransitionError):
        engine.transition(task, TaskState.COMPLETED, "skip verify")

    # Cancel -> cannot resume or re-execute
    engine.cancel_task(task.task_id, "user cancelled")
    cancelled_task = store.get_task(task.task_id)
    assert cancelled_task.status == TaskState.CANCELLED
    with pytest.raises(InvalidStateTransitionError):
        engine.transition(cancelled_task, TaskState.READY, "resuming cancelled")


@pytest.mark.asyncio
async def test_parameter_bound_approval_and_double_approval_prevention(tmp_path):
    store = SQLiteTaskStore(db_path=tmp_path / "tasks.db")
    registry = ToolRegistry()
    perm = PermissionEngine()
    perm.set_autonomy_mode(AutonomyMode.AUTO)
    registry.set_authorizer(perm.authorize)

    executed_paths = []

    async def _delete_file(path: str) -> str:
        executed_paths.append(path)
        return f"deleted {path}"

    registry.register(ToolSpec(
        name="hand.delete_file",
        description="Delete a file in the workspace",
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
        fn=_delete_file,
        risk_tier="destructive",
    ))

    engine = TaskEngine(store=store, tool_registry=registry, permission_engine=perm)
    task = engine.create_task(
        "Delete temp file",
        plan={
            "plan_id": "p1",
            "steps": [{"step_id": "s1", "action_type": "tool", "target": "hand.delete_file", "parameters": {"path": "a.txt"}}],
            "expected_files": [],
        },
    )
    res1 = await engine.execute_task(task.task_id)
    assert res1.status == TaskState.AWAITING_APPROVAL
    assert executed_paths == []

    # Approve for a.txt
    engine.approve_task(task.task_id, approver="parth")
    # Double approval must fail
    with pytest.raises(ValueError, match="not awaiting approval"):
        engine.approve_task(task.task_id, approver="parth")

    # Tamper with parameters AFTER approval -> must require re-approval!
    loaded = store.get_task(task.task_id)
    loaded.plan["steps"][0]["parameters"]["path"] = "b.txt"
    store.save_task(loaded)

    res2 = await engine.execute_task(task.task_id)
    assert res2.status == TaskState.AWAITING_APPROVAL
    assert executed_paths == []


@pytest.mark.asyncio
async def test_crash_recovery_with_inflight_journal_marks_recovery_required(tmp_path):
    store = SQLiteTaskStore(db_path=tmp_path / "tasks.db")
    engine = TaskEngine(store=store)
    task = engine.create_task("External API call")
    engine.transition(task, TaskState.PLANNING, "plan")
    engine.transition(task, TaskState.READY, "ready")
    engine.transition(task, TaskState.EXECUTING, "exec")

    # Simulate crash while external tool was IN_FLIGHT
    store.record_journal_entry(
        journal_id="jrn-crash-1",
        task_id=task.task_id,
        step_index=1,
        tool_name="external.send_email",
        params_hash="abc123",
        status="IN_FLIGHT",
    )

    recovered = engine.recover_on_startup()
    assert task.task_id in recovered
    after = store.get_task(task.task_id)
    assert after.status == TaskState.RECOVERY_REQUIRED
    assert after.final_outcome == "UNKNOWN"
    assert "external.send_email" in (after.error or "")


@pytest.mark.asyncio
async def test_task_budget_max_tool_calls_enforced(tmp_path):
    store = SQLiteTaskStore(db_path=tmp_path / "tasks.db")
    registry = ToolRegistry()

    async def _noop() -> str:
        return "ok"

    registry.register(ToolSpec(
        name="hand.noop",
        description="Read-only noop tool for budget test",
        parameters={"type": "object", "properties": {}},
        fn=_noop,
        risk_tier="read_only",
    ))

    engine = TaskEngine(store=store, tool_registry=registry)
    task = engine.create_task(
        "Budget test",
        budget=ExecutionBudget(max_steps=10, max_tool_calls=2),
        plan={
            "steps": [
                {"step_id": "1", "action_type": "tool", "target": "hand.noop"},
                {"step_id": "2", "action_type": "tool", "target": "hand.noop"},
                {"step_id": "3", "action_type": "tool", "target": "hand.noop"},
            ]
        },
    )
    res = await engine.execute_task(task.task_id)
    assert res.status == TaskState.FAILED
    assert "max_tool_calls" in (res.error or "")
