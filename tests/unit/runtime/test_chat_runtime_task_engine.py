"""Tests for ChatRuntime integration with Layer 4 TaskEngine."""
from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from types import SimpleNamespace
import pytest

from autonomy.task_engine.models import TaskState
from autonomy.task_engine.engine import TaskEngine
from autonomy.task_engine.sqlite_store import SQLiteTaskStore
from runtime.chat.runtime import ChatRuntime
from runtime.events.router import EventRouter
from runtime.session.manager import SessionManager


@pytest.fixture
def chat_with_task_engine():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "tasks.db"
        store = SQLiteTaskStore(db_path=str(db_path))
        task_engine = TaskEngine(store=store)

        sessions = SessionManager()
        router = EventRouter()
        app = SimpleNamespace(adapters={}, bridges={})

        chat = ChatRuntime(app, sessions, router)
        chat.task_engine = task_engine

        session = sessions.create()

        yield {
            "chat": chat,
            "session": session,
            "task_engine": task_engine,
            "store": store,
            "router": router,
        }


class TestChatRuntimeTaskEngineIntegration:
    @pytest.mark.asyncio
    async def test_explicit_task_command_promotes_to_task_engine(self, chat_with_task_engine):
        chat = chat_with_task_engine["chat"]
        session = chat_with_task_engine["session"]
        task_engine = chat_with_task_engine["task_engine"]

        out = await chat.handle_text(session.id, "/task Run unit tests and generate report")

        assert "Autonomous Task" in out.text
        assert "Run unit tests and generate report" in out.text
        assert "COMPLETED" in out.text

        tasks = task_engine.store.list_tasks()
        assert len(tasks) == 1
        assert tasks[0].objective == "Run unit tests and generate report"

    @pytest.mark.asyncio
    async def test_task_list_command(self, chat_with_task_engine):
        chat = chat_with_task_engine["chat"]
        session = chat_with_task_engine["session"]
        task_engine = chat_with_task_engine["task_engine"]

        task_engine.create_task("Fix parser bug")
        task_engine.create_task("Verify security boundaries")

        out = await chat.handle_text(session.id, "/tasks")

        assert "Autonomous Tasks:" in out.text
        assert "Fix parser bug" in out.text
        assert "Verify security boundaries" in out.text

    @pytest.mark.asyncio
    async def test_task_status_and_cancel_commands(self, chat_with_task_engine):
        chat = chat_with_task_engine["chat"]
        session = chat_with_task_engine["session"]
        task_engine = chat_with_task_engine["task_engine"]

        task = task_engine.create_task("Long running migration")
        tid = task.task_id

        status_out = await chat.handle_text(session.id, f"/task status {tid}")
        assert f"Task [{tid}]" in status_out.text
        assert "Long running migration" in status_out.text

        cancel_out = await chat.handle_text(session.id, f"/task cancel {tid}")
        assert f"Task `[{tid}]` cancelled." in cancel_out.text
        assert task_engine.store.get_task(tid).status == TaskState.CANCELLED

    @pytest.mark.asyncio
    async def test_natural_language_development_objective_promotes(self, chat_with_task_engine):
        chat = chat_with_task_engine["chat"]
        session = chat_with_task_engine["session"]
        task_engine = chat_with_task_engine["task_engine"]

        out = await chat.handle_text(session.id, "Prepare my development environment for the next milestone")

        assert "Autonomous Task" in out.text
        assert "Prepare my development environment" in out.text
        
        tasks = task_engine.store.list_tasks()
        assert any("Prepare my development environment" in t.objective for t in tasks)
