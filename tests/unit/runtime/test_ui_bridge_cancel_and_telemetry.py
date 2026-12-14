"""Regression tests for ConnectionHandler non-blocking dispatch, cancel_generation, and telemetry."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from runtime.events.router import EventRouter
from runtime.session.manager import SessionManager
from runtime.ui_bridge.connection import ConnectionHandler


@pytest.mark.asyncio
async def test_send_message_does_not_block_cancel_or_ping():
    sent: list[dict] = []

    async def _send(raw: str) -> None:
        sent.append(json.loads(raw))

    sessions = SessionManager()
    router = EventRouter()
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def slow_handle_text(session_id: str, text: str, attachments=None):
        started.set()
        try:
            await asyncio.sleep(10.0)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    chat = SimpleNamespace(handle_text=slow_handle_text)
    app = SimpleNamespace(adapters={}, llm_router=None)
    ctx = SimpleNamespace(
        application=app,
        sessions=sessions,
        router=router,
        chat=chat,
        voice_runtime=None,
        model_gateway=None,
        permission_engine=None,
    )

    conn = ConnectionHandler(ctx, _send, client_meta={"remote": ("127.0.0.1", 12345)})
    await conn.open()

    # Dispatch slow send_message with non_blocking_chat=True (as ConnectionHandler.run does)
    await conn._dispatch(json.dumps({"type": "send_message", "payload": {"text": "hello"}}), non_blocking_chat=True)
    await asyncio.wait_for(started.wait(), timeout=2.0)

    # Ping must still be answered immediately while chat is running
    await conn._dispatch(json.dumps({"type": "ping", "payload": {}}))
    assert any(m.get("type") == "pong" for m in sent)

    # Cancel generation must cancel the active chat task
    await conn._dispatch(json.dumps({"type": "cancel_generation", "payload": {}}))
    await asyncio.wait_for(cancelled.wait(), timeout=2.0)
    await conn.close()


@pytest.mark.asyncio
async def test_telemetry_reports_synced_model_without_fake_vram():
    sent: list[dict] = []

    async def _send(raw: str) -> None:
        sent.append(json.loads(raw))

    llm_router = MagicMock()
    llm_router.describe.return_value = {"backend": "unified_model_gateway", "model": "qwen2.5:3b-instruct"}
    app = SimpleNamespace(adapters={}, llm_router=llm_router)
    ctx = SimpleNamespace(
        application=app,
        sessions=SessionManager(),
        router=EventRouter(),
        chat=SimpleNamespace(),
        voice_runtime=None,
        model_gateway=SimpleNamespace(_default_model="qwen2.5:7b", _current_resident_model=None),
        permission_engine=SimpleNamespace(emergency_stopped=False, autonomy_mode="auto"),
    )

    conn = ConnectionHandler(ctx, _send)
    await conn._handle_get_telemetry({})
    tel = next(m["payload"] for m in sent if m.get("type") == "telemetry")
    assert tel["resident_model"] == "qwen2.5:3b-instruct"
    assert tel["autonomy_mode"] == "auto"
    assert tel["emergency_stopped"] is False
