from __future__ import annotations

import logging

from ..integration.event_bus_interface import EventBusInterface
from ..integration.reflex_engine_interface import ReflexEngineInterface
from ..models.perception_event import PerceptionEvent

logger = logging.getLogger(__name__)


class MockEventBus(EventBusInterface):
    """
    Lightweight stand-in for the real Event Bus.

    In production, the actual Event Bus component implements this
    interface and handles cross-component transport. This mock simply
    records and logs events for demonstration purposes.
    """

    def __init__(self) -> None:
        self.delivered_events: list[PerceptionEvent] = []

    def transmit(self, event: PerceptionEvent) -> None:
        self.delivered_events.append(event)
        logger.info(
            "[EventBus→Brain] %s/%s from %s",
            event.sense_type.value, event.signal_type, event.source_module,
        )


class MockReflexEngine(ReflexEngineInterface):
    """
    Lightweight stand-in for the real Reflex Engine.

    In production, the actual Reflex Engine component implements this
    interface and owns reflex decision-making and execution. This mock
    simply records and logs reflex triggers for demonstration purposes.
    """

    def __init__(self) -> None:
        self.triggered_reflexes: list[PerceptionEvent] = []

    def trigger_reflex(self, event: PerceptionEvent) -> None:
        self.triggered_reflexes.append(event)
        logger.warning(
            "[ReflexEngine] REFLEX triggered by %s (%s)",
            event.signal_type, event.reflex_priority.name,
        )
