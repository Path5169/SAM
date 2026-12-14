"""
Scenario: Voice Input

Microphone captures audio → Auditory module → Structured audio event → Brain
"""
from __future__ import annotations

import logging
import time

from ..core.perception_core import PerceptionCore
from ..modules.auditory.auditory_module import AuditoryModule, AudioCaptureBackend
from .mock_adapters import MockEventBus, MockReflexEngine

logging.basicConfig(level=logging.INFO, format="%(message)s")


class FakeMicrophoneBackend(AudioCaptureBackend):
    """Yields a few distinct audio chunks, then silence."""

    def __init__(self) -> None:
        self._chunks = [
            {"sample_rate": 16000, "channels": 1, "duration_ms": 20, "frame_id": 1},
            {"sample_rate": 16000, "channels": 1, "duration_ms": 20, "frame_id": 2},
        ]
        self._index = 0

    def read_chunk(self) -> dict | None:
        if self._index < len(self._chunks):
            chunk = self._chunks[self._index]
            self._index += 1
            return chunk
        return None  # silence


def run() -> None:
    event_bus = MockEventBus()
    reflex_engine = MockReflexEngine()
    core = PerceptionCore(event_bus, reflex_engine)

    auditory = AuditoryModule()
    auditory.attach_backend(FakeMicrophoneBackend())
    core.attach_module(auditory)

    core.initialize()
    time.sleep(0.2)
    core.shutdown()

    print(f"\nEvents delivered to Brain: {len(event_bus.delivered_events)}")
    for event in event_bus.delivered_events:
        print(f"  - {event.signal_type}: {event.payload}")


if __name__ == "__main__":
    run()
