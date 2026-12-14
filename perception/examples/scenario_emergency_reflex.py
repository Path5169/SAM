"""
Scenario: Emergency Sensory Trigger

Critical stimulus detected → Sensory event → Reflex Engine reflex pathway →
Brain notification afterward
"""
from __future__ import annotations

import logging
import time

from ..core.perception_core import PerceptionCore
from ..modules.system_awareness.system_awareness_module import (
    SystemAwarenessModule, OSEventBackend,
)
from .mock_adapters import MockEventBus, MockReflexEngine

logging.basicConfig(level=logging.INFO, format="%(message)s")


class FakeOSBackend(OSEventBackend):
    """Emits one critical event, then nothing."""

    def __init__(self) -> None:
        self._fired = False

    def poll_events(self) -> list[dict]:
        if not self._fired:
            self._fired = True
            return [{
                "type": "critical_error",
                "data": {"code": "THERMAL_LIMIT_EXCEEDED", "severity": "critical"},
            }]
        return []


def run() -> None:
    event_bus = MockEventBus()
    reflex_engine = MockReflexEngine()
    core = PerceptionCore(event_bus, reflex_engine)

    system_awareness = SystemAwarenessModule()
    system_awareness.attach_backend(FakeOSBackend())
    core.attach_module(system_awareness)

    core.initialize()
    time.sleep(0.2)
    core.shutdown()

    print(f"\nReflexes triggered at Reflex Engine: {len(reflex_engine.triggered_reflexes)}")
    print(f"Events also delivered to Brain (after the fact): {len(event_bus.delivered_events)}")
    for event in event_bus.delivered_events:
        print(f"  - {event.signal_type}: {event.payload} [priority={event.reflex_priority.name}]")


if __name__ == "__main__":
    run()
