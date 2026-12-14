from __future__ import annotations

import unittest

from perception.models.perception_signal import PerceptionSignal
from perception.processing.change_detector import ChangeDetector


class TestChangeDetector(unittest.TestCase):
    def setUp(self) -> None:
        self.detector = ChangeDetector()

    def test_first_signal_is_always_a_change(self) -> None:
        signal = PerceptionSignal(
            raw_data={"checksum": "a"}, source_module="vision", signal_type="screen_frame"
        )
        self.assertTrue(self.detector.is_change(signal))

    def test_identical_signal_is_suppressed(self) -> None:
        signal_a = PerceptionSignal(
            raw_data={"checksum": "a"}, source_module="vision", signal_type="screen_frame"
        )
        signal_b = PerceptionSignal(
            raw_data={"checksum": "a"}, source_module="vision", signal_type="screen_frame"
        )
        self.assertTrue(self.detector.is_change(signal_a))
        self.assertFalse(self.detector.is_change(signal_b))

    def test_different_payload_is_a_change(self) -> None:
        signal_a = PerceptionSignal(
            raw_data={"checksum": "a"}, source_module="vision", signal_type="screen_frame"
        )
        signal_b = PerceptionSignal(
            raw_data={"checksum": "b"}, source_module="vision", signal_type="screen_frame"
        )
        self.assertTrue(self.detector.is_change(signal_a))
        self.assertTrue(self.detector.is_change(signal_b))

    def test_different_channels_tracked_independently(self) -> None:
        vision_signal = PerceptionSignal(
            raw_data={"checksum": "a"}, source_module="vision", signal_type="screen_frame"
        )
        audio_signal = PerceptionSignal(
            raw_data={"checksum": "a"}, source_module="auditory", signal_type="audio_chunk"
        )
        self.assertTrue(self.detector.is_change(vision_signal))
        self.assertTrue(self.detector.is_change(audio_signal))

    def test_reset_channel_forces_next_to_be_change(self) -> None:
        signal = PerceptionSignal(
            raw_data={"checksum": "a"}, source_module="vision", signal_type="screen_frame"
        )
        self.assertTrue(self.detector.is_change(signal))
        self.assertFalse(self.detector.is_change(signal))
        self.detector.reset_channel("vision", "screen_frame")
        self.assertTrue(self.detector.is_change(signal))


if __name__ == "__main__":
    unittest.main()
