"""
Scenario: Duplicate Input Suppression

Repeated identical input → Noise reduction → Single structured event generated
"""
from __future__ import annotations

import logging
import time

from ..core.perception_core import PerceptionCore
from ..modules.input_awareness.input_awareness_module import (
    InputAwarenessModule, InputEventBackend,
)
from .mock_adapters import MockEventBus, MockReflexEngine

logging.basicConfig(level=logging.INFO, format="%(message)s")


class FakeInputBackend(InputEventBackend):
    """Emits the same key_press event repeatedly in rapid succession."""

    def __init__(self, repeats: int) -> None:
        self._remaining = repeats

    def poll_events(self) -> list[dict]:
        if self._remaining > 0:
            self._remaining -= 1
            return [{"type": "key_press", "data": {"key": "A"}}]
        return []


def run() -> None:
    event_bus = MockEventBus()
    reflex_engine = MockReflexEngine()
    core = PerceptionCore(event_bus, reflex_engine)

    input_awareness = InputAwarenessModule()
    input_awareness.attach_backend(FakeInputBackend(repeats=20))
    core.attach_module(input_awareness)

    core.initialize()
    time.sleep(0.3)
    core.shutdown()

    snapshot = core.diagnostics.snapshot()
    print(f"\nSignals received: {snapshot.signals_received}")
    print(f"Noise suppressed: {snapshot.noise_suppressed}")
    print(f"Change suppressed: {snapshot.change_suppressed}")
    print(f"Events generated:  {snapshot.events_generated}")


if __name__ == "__main__":
    run()
