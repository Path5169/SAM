"""
Scenario: Screen Change

Screen update → Vision detects change → Normalization →
Event Bus → Brain perception event
"""
from __future__ import annotations

import logging
import time

from ..core.perception_core import PerceptionCore
from ..modules.vision.vision_module import VisionModule, ScreenCaptureBackend
from .mock_adapters import MockEventBus, MockReflexEngine

logging.basicConfig(level=logging.INFO, format="%(message)s")


class FakeScreenBackend(ScreenCaptureBackend):
    """Returns a fixed sequence of frames, then repeats the last one."""

    def __init__(self, frames: list[dict]) -> None:
        self._frames = frames
        self._index = 0

    def capture(self) -> dict | None:
        frame = self._frames[min(self._index, len(self._frames) - 1)]
        self._index += 1
        return frame


def run() -> None:
    event_bus = MockEventBus()
    reflex_engine = MockReflexEngine()
    core = PerceptionCore(event_bus, reflex_engine)

    vision = VisionModule()
    vision.attach_backend(FakeScreenBackend([
        {"width": 1920, "height": 1080, "checksum": "frame_a"},
        {"width": 1920, "height": 1080, "checksum": "frame_a"},  # identical, suppressed
        {"width": 1920, "height": 1080, "checksum": "frame_b"},  # change
    ]))
    core.attach_module(vision)

    core.initialize()
    time.sleep(0.3)
    core.shutdown()

    print(f"\nEvents delivered to Brain: {len(event_bus.delivered_events)}")
    for event in event_bus.delivered_events:
        print(f"  - {event.signal_type}: {event.payload}")


if __name__ == "__main__":
    run()
