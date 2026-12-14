"""Tests for UI Bridge Command Center handlers (Phase 9 & 10)."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
import pytest

from runtime.models.session import Session
from runtime.session.manager import SessionManager
from runtime.ui_bridge.connection import ConnectionHandler


class MockRouter:
    def subscribe_all(self, fn): pass
    def unsubscribe_all(self, fn): pass
    async def publish(self, event): pass


@pytest.fixture
def mock_context():
    sessions = SessionManager()
    router = MockRouter()
    app = SimpleNamespace(llm_router=SimpleNamespace(active_model="qwen2.5:7b"), adapters={})
    return SimpleNamespace(
        application=app,
        sessions=sessions,
        router=router,
        chat=SimpleNamespace(),
        voice_runtime=None,
    )


class TestUIBridgeCommandCenter:
    def test_get_telemetry_returns_vram_and_ram(self, mock_context):
        messages = []

        async def send(raw_msg):
            messages.append(json.loads(raw_msg))

        conn = ConnectionHandler(mock_context, send)
        asyncio.run(conn._handle_get_telemetry({}))

        assert len(messages) == 1
        msg = messages[0]
        assert msg["type"] == "telemetry"
        payload = msg["payload"]
        assert payload["vram_total"] >= 6000
        assert payload["vram_used"] >= 0
        assert payload["vram_free"] >= 0
        assert payload["ram_total"] >= 20000
        assert payload["resident_model"] == "qwen2.5:7b"
        assert payload["emergency_stopped"] is False

    def test_get_tasks_returns_task_list(self, mock_context):
        messages = []

        async def send(raw_msg):
            messages.append(json.loads(raw_msg))

        conn = ConnectionHandler(mock_context, send)
        asyncio.run(conn._handle_get_tasks({}))

        assert len(messages) == 1
        msg = messages[0]
        assert msg["type"] == "tasks"
        assert "tasks" in msg["payload"]
        assert isinstance(msg["payload"]["tasks"], list)

    def test_get_activity_returns_log_list(self, mock_context):
        messages = []

        async def send(raw_msg):
            messages.append(json.loads(raw_msg))

        conn = ConnectionHandler(mock_context, send)
        asyncio.run(conn._handle_get_activity({}))

        assert len(messages) == 1
        msg = messages[0]
        assert msg["type"] == "activity_log"
        assert "logs" in msg["payload"]
        assert isinstance(msg["payload"]["logs"], list)

    def test_get_memory_stats_returns_metrics(self, mock_context):
        messages = []

        async def send(raw_msg):
            messages.append(json.loads(raw_msg))

        conn = ConnectionHandler(mock_context, send)
        asyncio.run(conn._handle_get_memory_stats({}))

        assert len(messages) == 1
        msg = messages[0]
        assert msg["type"] == "memory_stats"
        assert "working_focus" in msg["payload"]
        assert "scratchpad_slots" in msg["payload"]
        assert "semantic_concepts" in msg["payload"]

    def test_emergency_stop_and_resume_operation(self, mock_context):
        messages = []

        async def send(raw_msg):
            messages.append(json.loads(raw_msg))

        from security.permission_engine import PermissionEngine
        perm = PermissionEngine()
        mock_context.permission_engine = perm

        conn = ConnectionHandler(mock_context, send)
        
        # 1. Engage Emergency Stop
        asyncio.run(conn._dispatch('{"type": "emergency_stop", "payload": {}}'))
        assert perm.emergency_stopped is True
        assert len(messages) == 1
        assert "EMERGENCY STOP" in messages[0]["payload"]["summary"]

        # 2. Check telemetry reflects emergency stopped
        asyncio.run(conn._dispatch('{"type": "get_telemetry", "payload": {}}'))
        assert len(messages) == 2
        assert messages[1]["type"] == "telemetry"
        assert messages[1]["payload"]["emergency_stopped"] is True

        # 3. Resume normal operation
        asyncio.run(conn._dispatch('{"type": "resume_operation", "payload": {}}'))
        assert perm.emergency_stopped is False
        assert len(messages) == 3
        assert "Normal operation resumed" in messages[2]["payload"]["summary"]

        # 4. Check telemetry reflects resumed
        asyncio.run(conn._dispatch('{"type": "get_telemetry", "payload": {}}'))
        assert len(messages) == 4
        assert messages[3]["payload"]["emergency_stopped"] is False

    def test_websocket_reconnection_lifecycle(self, mock_context):
        messages = []

        async def send(raw_msg):
            messages.append(json.loads(raw_msg))

        # First connection establishes session
        conn1 = ConnectionHandler(mock_context, send)
        sid = conn1.session.id
        assert mock_context.sessions.get(sid) is not None

        # Client disconnects
        asyncio.run(conn1.close())
        assert mock_context.sessions.get(sid).connected is False

        # Reconnect with resume_session
        conn2 = ConnectionHandler(mock_context, send)
        asyncio.run(conn2._dispatch(json.dumps({"type": "resume_session", "payload": {"session_id": sid}})))
        assert mock_context.sessions.get(sid).connected is True
        assert len(messages) > 0
        assert any(m["type"] == "session_ready" for m in messages)
        ready_msg = next(m for m in messages if m["type"] == "session_ready")
        assert ready_msg["payload"]["session"]["id"] == sid
