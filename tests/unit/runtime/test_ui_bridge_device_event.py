"""tests/unit/runtime/test_ui_bridge_device_event.py

Unit tests for ConnectionHandler._handle_device_event -- the intake path a
paired companion device (phone client) uses to report calls/messages/
notifications, mirroring the pattern in test_ui_bridge_plugins.py.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from runtime.events.router import EventRouter
from runtime.models.events import RuntimeEventKind
from runtime.session.manager import SessionManager
from runtime.ui_bridge.connection import ConnectionHandler


class _FakeContext:
    def __init__(self):
        self.sessions = SessionManager()
        self.router = EventRouter()
        self.application = SimpleNamespace()


def _handler() -> tuple[ConnectionHandler, list[str]]:
    sent: list[str] = []

    async def _send(text: str) -> None:
        sent.append(text)

    handler = ConnectionHandler(_FakeContext(), _send)
    return handler, sent


@pytest.mark.asyncio
async def test_device_event_publishes_to_router_and_acks():
    handler, sent = _handler()
    received = []
    handler._context.router.subscribe_all(lambda evt: received.append(evt))

    await handler._handle_device_event({
        "device_id": "pixel-8",
        "event_type": "call_ringing",
        "app_package": "com.android.dialer",
        "title": "Incoming call",
        "text": "+1555...",
        "timestamp": 1234.5,
    })

    assert len(received) == 1
    event = received[0]
    assert event.kind == RuntimeEventKind.DEVICE_EVENT
    assert event.payload["device_id"] == "pixel-8"
    assert event.payload["event_type"] == "call_ringing"

    assert len(sent) == 1
    ack = json.loads(sent[0])
    assert ack["type"] == "device_event_ack"
    assert ack["payload"]["device_id"] == "pixel-8"


@pytest.mark.asyncio
async def test_device_event_missing_device_id_is_bad_payload():
    handler, sent = _handler()

    await handler._handle_device_event({"event_type": "call_ringing"})

    assert len(sent) == 1
    err = json.loads(sent[0])
    assert err["type"] == "error"
    assert err["payload"]["code"] == "bad_payload"


@pytest.mark.asyncio
async def test_device_event_missing_event_type_is_bad_payload():
    handler, sent = _handler()

    await handler._handle_device_event({"device_id": "pixel-8"})

    assert len(sent) == 1
    err = json.loads(sent[0])
    assert err["type"] == "error"
    assert err["payload"]["code"] == "bad_payload"


@pytest.mark.asyncio
async def test_device_event_reaches_dispatch_by_type_string():
    """End-to-end through _dispatch (not calling the handler directly),
    proving 'device_event' is wired into the reflective _handle_<type>
    lookup and not just callable in isolation."""
    handler, sent = _handler()

    await handler._dispatch(json.dumps({
        "type": "device_event",
        "payload": {"device_id": "pixel-8", "event_type": "sms_received"},
    }))

    assert len(sent) == 1
    ack = json.loads(sent[0])
    assert ack["type"] == "device_event_ack"
