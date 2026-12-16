"""Regression tests for honest task evidence (BUG-027, BUG-021) and shutdown (BUG-008/026)."""
from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

from agent_system.registry import ToolRegistry, ToolSpec
from autonomy.task_engine import SQLiteTaskStore, TaskEngine, TaskState


def _run(coro):
    return asyncio.run(coro)


def test_failed_status_result_is_not_recorded_as_passed():
    async def _run_test():
        with tempfile.TemporaryDirectory() as tmpdir:
            store = SQLiteTaskStore(db_path=Path(tmpdir) / "tasks.db")
            registry = ToolRegistry()
            registry.register(ToolSpec(
                name="fake.send",
                description="fake mail tool",
                fn=lambda **_: {"status": "failed", "error": "SMTP auth rejected"},
            ))
            engine = TaskEngine(store=store, tool_registry=registry)
            task = engine.create_task(
                "Send mail",
                plan={"steps": [{"tool": "fake.send", "parameters": {}}]},
            )
            result = await engine.execute_task(task.task_id)
            assert result.status == TaskState.PARTIALLY_COMPLETED
            assert result.evidence
            assert result.evidence[0]["passed"] is False
            assert "failed" in result.evidence[0]["detail"].lower()

    _run(_run_test())


def test_unconfirmed_result_stays_passed_with_honest_detail():
    async def _run_test():
        with tempfile.TemporaryDirectory() as tmpdir:
            store = SQLiteTaskStore(db_path=Path(tmpdir) / "tasks.db")
            registry = ToolRegistry()
            registry.register(ToolSpec(
                name="fake.prose",
                description="fake prose tool",
                fn=lambda **_: "I could not send that email",
            ))
            engine = TaskEngine(store=store, tool_registry=registry)
            task = engine.create_task(
                "Send mail",
                plan={"steps": [{"tool": "fake.prose", "parameters": {}}]},
            )
            result = await engine.execute_task(task.task_id)
            assert result.status == TaskState.COMPLETED
            assert result.evidence[0]["passed"] is True
            assert "unconfirmed" in result.evidence[0]["detail"].lower()

    _run(_run_test())


def test_verification_required_without_proof_fails_evidence():
    async def _run_test():
        with tempfile.TemporaryDirectory() as tmpdir:
            store = SQLiteTaskStore(db_path=Path(tmpdir) / "tasks.db")
            registry = ToolRegistry()
            registry.register(ToolSpec(
                name="fake.verify",
                description="fake verified tool",
                fn=lambda **_: {"success": True},
                verification_required=True,
            ))
            engine = TaskEngine(store=store, tool_registry=registry)
            task = engine.create_task(
                "Verify action",
                plan={"steps": [{"tool": "fake.verify", "parameters": {}}]},
            )
            result = await engine.execute_task(task.task_id)
            assert result.status == TaskState.PARTIALLY_COMPLETED
            assert result.evidence[0]["passed"] is False
            assert "proof" in result.evidence[0]["detail"].lower()

    _run(_run_test())


def test_shutdown_marks_executing_task_ready():
    async def _run_test():
        with tempfile.TemporaryDirectory() as tmpdir:
            store = SQLiteTaskStore(db_path=Path(tmpdir) / "tasks.db")
            engine = TaskEngine(store=store)
            task = engine.create_task("Long task")
            engine.transition(task, TaskState.EXECUTING, "Executing task")
            affected = await engine.shutdown()
            assert task.task_id in affected
            reloaded = store.get_task(task.task_id)
            assert reloaded.status == TaskState.READY
            assert reloaded.metadata["last_transition_reason"] == "Runtime shutdown"

    _run(_run_test())
