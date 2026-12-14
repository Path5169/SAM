"""Tests for autonomy.task_engine: models, SQLite store, and engine lifecycle."""
from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
import pytest
from unittest.mock import MagicMock

from autonomy.task_engine import (
    ExecutionBudget,
    SQLiteTaskStore,
    TaskEngine,
    TaskPriority,
    TaskRecord,
    TaskState,
)
from cognition import CognitiveCoordinator


class TestSQLiteTaskStore:
    def test_save_and_retrieve_task(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "tasks.db"
            store = SQLiteTaskStore(db_path=db_path)

            task = TaskRecord(
                objective="Prepare development environment",
                description="Setup milestone context",
                priority=TaskPriority.HIGH.value,
            )
            store.save_task(task)

            loaded = store.get_task(task.task_id)
            assert loaded is not None
            assert loaded.objective == "Prepare development environment"
            assert loaded.status == TaskState.RECEIVED
            assert loaded.priority == TaskPriority.HIGH.value

    def test_checkpoint_tamper_detection(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "tasks.db"
            store = SQLiteTaskStore(db_path=db_path)

            task = TaskRecord(objective="Checkpoint test")
            store.save_task(task)

            cp_id = store.create_checkpoint(
                task_id=task.task_id,
                step_number=1,
                state={"action": "created_file", "path": "test.py"},
            )
            assert cp_id is not None

            # Valid restore
            state = store.restore_checkpoint(cp_id)
            assert state["action"] == "created_file"

            # Tamper with checkpoint in database
            with store._connection() as conn:
                conn.execute(
                    "UPDATE checkpoints SET state_json = '{\"action\": \"tampered\"}' WHERE checkpoint_id = ?",
                    (cp_id,)
                )

            # Restoring tampered checkpoint must raise ValueError
            with pytest.raises(ValueError, match="tampered"):
                store.restore_checkpoint(cp_id)


def test_task_engine_lifecycle_execution():
    async def _run():
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "tasks.db"
            store = SQLiteTaskStore(db_path=db_path)

            # Mock tool registry with a working tool
            mock_registry = MagicMock()
            mock_spec = MagicMock()
            mock_spec.name = "hand.read_file"
            mock_registry.all.return_value = [mock_spec]

            async def _fake_invoke(name, **kwargs):
                return {"content": "file data", "succeeded": True}
            mock_registry.invoke = _fake_invoke

            events = []
            def _sink(ev, payload):
                events.append((ev, payload))

            coord = CognitiveCoordinator()
            engine = TaskEngine(
                store=store,
                coordinator=coord,
                tool_registry=mock_registry,
                event_sink=_sink,
            )

            # Create task
            task = engine.create_task("Inspect files and report")
            assert task.status == TaskState.RECEIVED

            # Execute task through all lifecycle phases
            completed = await engine.execute_task(task.task_id)
            assert completed.status == TaskState.COMPLETED
            assert len(completed.evidence) > 0
            assert completed.checkpoint_id is not None

            # Check that events were emitted
            event_types = [e[0] for e in events]
            assert "task.created" in event_types
            assert "task.state_changed" in event_types
            assert "task.completed" in event_types

    asyncio.run(_run())


def test_task_engine_cancellation():
    async def _run():
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "tasks.db"
            store = SQLiteTaskStore(db_path=db_path)
            engine = TaskEngine(store=store)

            task = engine.create_task("Long running mission")
            engine.cancel_task(task.task_id, reason="User requested stop")

            loaded = store.get_task(task.task_id)
            assert loaded.status == TaskState.CANCELLED

    asyncio.run(_run())


def test_task_engine_startup_recovery():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "tasks.db"
        store = SQLiteTaskStore(db_path=db_path)

        # Create tasks that were interrupted mid-execution
        t1 = TaskRecord(objective="Interrupted task", status=TaskState.EXECUTING)
        t2 = TaskRecord(objective="Already done", status=TaskState.COMPLETED)
        store.save_task(t1)
        store.save_task(t2)

        engine = TaskEngine(store=store)
        recovered = engine.recover_on_startup()
        assert t1.task_id in recovered
        assert t2.task_id not in recovered

        # Recovered task should now be in READY state
        reloaded = store.get_task(t1.task_id)
        assert reloaded.status == TaskState.READY
