"""A lost desktop connection must stop receiving periodic health events."""

import asyncio
from types import SimpleNamespace

from runtime.events.router import EventRouter
from runtime.models.events import RuntimeEvent, RuntimeEventKind
from runtime.session.manager import SessionManager
from runtime.ui_bridge.connection import ConnectionHandler


def test_closed_websocket_is_unsubscribed_after_first_failed_send():
    async def scenario():
        router = EventRouter()
        calls = []

        async def send(_message):
            calls.append(1)
            raise ConnectionError("peer disconnected")

        connection = ConnectionHandler(
            SimpleNamespace(router=router, sessions=SessionManager()), send
        )
        router.subscribe_all(connection._on_runtime_event)
        for _ in range(3):
            await router.publish(RuntimeEvent(kind=RuntimeEventKind.COMPONENT_HEALTH, session_id=None, payload={}))
        assert len(calls) == 1
        assert connection._on_runtime_event not in router._all_subs

    asyncio.run(scenario())
