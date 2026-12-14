"""runtime/tests/test_ui_bridge_plugins.py

Unit tests for the three WS handlers added in Slice 6
(ConnectionHandler._handle_get_plugins / _handle_enable_plugin /
_handle_disable_plugin) -- the missing link between the real
plugin_system (wired into boot in Slice 5) and a connected UI client,
following the exact same dispatch/response shape `get_health` already
uses (see protocol.py's CLIENT_MESSAGE_TYPES and connection.py's
_handle_get_health for the pattern this mirrors).

Uses the real SessionManager/EventRouter (both dependency-free) and a
minimal fake application carrying a real plugin_system.PluginManager
registered with the real youtube_studio component_registry plugin -- so these
tests exercise the actual enable/disable/status machinery, not a
mocked stand-in for it.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agent_system.registry import ToolRegistry
from plugin_system import PluginManager
from plugins.youtube_studio.plugin import PLUGIN as YOUTUBE_PLUGIN
from runtime.events.router import EventRouter
from runtime.session.manager import SessionManager
from runtime.ui_bridge.connection import ConnectionHandler


class _FakeContext:
    def __init__(self, plugin_manager):
        self.sessions = SessionManager()
        self.router = EventRouter()
        self.application = SimpleNamespace(plugin_manager=plugin_manager)


def _real_plugin_manager() -> PluginManager:
    # youtube_studio declares requires_components=["model_orchestrator"]
    # (see plugins/youtube_studio/plugin.py) -- a stand-in object is
    # enough for enable() to succeed; nothing in the component_registry's four
    # capabilities actually calls it yet.
    manager = PluginManager(
        tool_registry=ToolRegistry(),
        components={"model_orchestrator": object()},
    )
    manager.register(YOUTUBE_PLUGIN)
    return manager


def _handler(plugin_manager=None) -> tuple[ConnectionHandler, list[str]]:
    sent: list[str] = []

    async def _send(text: str) -> None:
        sent.append(text)

    ctx = _FakeContext(plugin_manager)
    handler = ConnectionHandler(ctx, _send)
    return handler, sent


@pytest.mark.asyncio
async def test_get_plugins_returns_real_status_rows():
    handler, sent = _handler(_real_plugin_manager())

    await handler._handle_get_plugins({})

    msg = json.loads(sent[-1])
    assert msg["type"] == "plugins"
    ids = [row["id"] for row in msg["payload"]["plugins"]]
    assert ids == ["youtube_studio"]
    assert msg["payload"]["plugins"][0]["enabled"] is False


@pytest.mark.asyncio
async def test_get_plugins_empty_when_plugin_manager_absent():
    """No plugin_manager this boot (agent_system didn't bootstrap, see
    _compose_plugins()'s skip path) -> empty list, not an error."""
    handler, sent = _handler(plugin_manager=None)

    await handler._handle_get_plugins({})

    msg = json.loads(sent[-1])
    assert msg["type"] == "plugins"
    assert msg["payload"]["plugins"] == []


@pytest.mark.asyncio
async def test_enable_plugin_round_trip():
    handler, sent = _handler(_real_plugin_manager())

    await handler._handle_enable_plugin({"plugin_id": "youtube_studio"})

    msg = json.loads(sent[-1])
    assert msg["type"] == "plugins"
    row = next(r for r in msg["payload"]["plugins"] if r["id"] == "youtube_studio")
    assert row["enabled"] is True

    await handler._handle_disable_plugin({"plugin_id": "youtube_studio"})
    msg2 = json.loads(sent[-1])
    row2 = next(r for r in msg2["payload"]["plugins"] if r["id"] == "youtube_studio")
    assert row2["enabled"] is False


@pytest.mark.asyncio
async def test_enable_plugin_missing_id_is_a_bad_payload_error():
    handler, sent = _handler(_real_plugin_manager())

    await handler._handle_enable_plugin({})

    msg = json.loads(sent[-1])
    assert msg["type"] == "error"
    assert msg["payload"]["code"] == "bad_payload"


@pytest.mark.asyncio
async def test_enable_unknown_plugin_reports_handler_error():
    handler, sent = _handler(_real_plugin_manager())

    await handler._handle_enable_plugin({"plugin_id": "does_not_exist"})

    msg = json.loads(sent[-1])
    assert msg["type"] == "error"
    assert msg["payload"]["code"] == "handler_error"
