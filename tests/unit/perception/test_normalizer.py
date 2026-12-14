from __future__ import annotations

import unittest

from perception.models.perception_signal import PerceptionSignal
from perception.models.perception_event import SenseType, ReflexPriority
from perception.processing.normalizer import Normalizer


class TestNormalizer(unittest.TestCase):
    def setUp(self) -> None:
        self.normalizer = Normalizer()

    def test_normalizes_dict_payload(self) -> None:
        signal = PerceptionSignal(
            raw_data={"width": 100, "height": 200},
            source_module="vision",
            signal_type="screen_frame",
        )
        event = self.normalizer.normalize(signal)
        self.assertEqual(event.sense_type, SenseType.VISION)
        self.assertEqual(event.payload, {"width": 100, "height": 200})
        self.assertEqual(event.reflex_priority, ReflexPriority.NONE)

    def test_wraps_non_dict_payload(self) -> None:
        signal = PerceptionSignal(
            raw_data=b"\x00\x01",
            source_module="auditory",
            signal_type="audio_chunk",
        )
        event = self.normalizer.normalize(signal)
        self.assertEqual(event.payload, {"data": b"\x00\x01"})

    def test_assigns_critical_reflex_priority(self) -> None:
        signal = PerceptionSignal(
            raw_data={"code": "X"},
            source_module="system_awareness",
            signal_type="critical_error",
        )
        event = self.normalizer.normalize(signal)
        self.assertEqual(event.reflex_priority, ReflexPriority.CRITICAL)
        self.assertTrue(event.is_reflex_candidate)

    def test_unknown_module_maps_to_unknown_sense(self) -> None:
        signal = PerceptionSignal(
            raw_data={},
            source_module="not_a_real_module",
            signal_type="whatever",
        )
        event = self.normalizer.normalize(signal)
        self.assertEqual(event.sense_type, SenseType.UNKNOWN)


if __name__ == "__main__":
    unittest.main()
