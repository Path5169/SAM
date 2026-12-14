"""runtime.events.bridge_events: subscribes to the real EventBus's
domain channels (registered by
application/composition/communication/events.py's
register_domain_channels) and republishes what it sees onto runtime's
own EventRouter as RuntimeEvents.

This is the one place runtime touches event_bus.* concrete
behavior directly (via EventBusPort.subscribe, the same Protocol
brain.contracts.IBus's real implementation -- cross_links.BrainBusAdapter
-- already depends on). It is read-only: runtime subscribes, it never
publishes onto the real bus, since runtime is a consumer of application
telemetry, not an component inside the application.

Channel -> RuntimeEventKind mapping is deliberately conservative: only
channels communication/events.py actually defines and that something
in the application actually publishes to are bridged. Channels nothing
publishes to yet (e.g. "skin", "digestive") are still subscribed --
harmless if silent -- so a future component wiring starts flowing to the
UI with no runtime change required.
"""
from __future__ import annotations

import logging
from typing import Any

from ..models.events import RuntimeEvent, RuntimeEventKind
from .router import EventRouter

logger = logging.getLogger("runtime.events.bridge")

# Mirrors communication/events.py's ALL_DOMAIN_CHANNELS keys exactly --
# not redeclared as a separate constant there, just reused by name
# here so a channel rename in that module is a visible diff here too.
_CHANNEL_TO_KIND: dict[str, RuntimeEventKind] = {
    "brain": RuntimeEventKind.THOUGHT_PROGRESS,
    "memory": RuntimeEventKind.MEMORY_EVENT,
    "component_health": RuntimeEventKind.COMPONENT_HEALTH,
    # knowledge_graph: forwarded as NOTICE so diagnostics + future
    # subscribers can see KG events without a dedicated RuntimeEventKind.
    # (The event payload's "type" field carries ConceptCreated etc.)
    # knowledge_acquisition: KAMS's "learn X" pipeline. Mapped to the same
    # THOUGHT_PROGRESS kind as "brain" so the UI's existing live-progress
    # handling covers it -- a learning session is just a longer-running
    # thought, from the UI's point of view.
    "knowledge_acquisition": RuntimeEventKind.THOUGHT_PROGRESS,
}

SUBSCRIBER_ID = "runtime"


class EventBusEventBridge:
    """One instance per running runtime; attach() subscribes to every
    domain channel that exists at attach-time, detach() removes all of
    runtime's subscriptions in one call (EventBusPort.detach_component,
    the same lifecycle-cleanup method every adapter's on_shutdown uses).
    """

    def __init__(self, event_bus: Any, router: EventRouter) -> None:
        self._ns = event_bus
        self._router = router
        self._attached = False

    def attach(self) -> list[str]:
        from application.composition.communication.events import ALL_DOMAIN_CHANNELS  # real module, real vocabulary

        attached: list[str] = []
        for channel_name in ALL_DOMAIN_CHANNELS:
            if not self._ns.channels.exists(channel_name):
                continue
            self._ns.subscribe(SUBSCRIBER_ID, channel_name, self._make_handler(channel_name))
            attached.append(channel_name)
        self._attached = True
        logger.info("runtime event bridge attached to channels: %s", attached)
        return attached

    def detach(self) -> int:
        if not self._attached:
            return 0
        count = self._ns.detach_component(SUBSCRIBER_ID)
        self._attached = False
        return count

    def _make_handler(self, channel_name: str):
        kind = _CHANNEL_TO_KIND.get(channel_name, RuntimeEventKind.NOTICE)

        async def handler(event: Any) -> None:
            # event is a real event_bus.events.event.Event
            session_id = None
            payload = event.payload if isinstance(event.payload, dict) else {"value": event.payload}
            if "session_id" in payload:
                session_id = payload.get("session_id")
            runtime_event = RuntimeEvent(
                kind=kind,
                session_id=session_id,
                payload={
                    "channel": channel_name,
                    "type": event.type,
                    "source": event.source,
                    **payload,
                },
                source=f"event_bus:{channel_name}",
            )
            await self._router.publish(runtime_event)

        return handler
