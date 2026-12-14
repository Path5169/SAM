from __future__ import annotations

import unittest

from perception.models.perception_signal import PerceptionSignal
from perception.processing.noise_reducer import NoiseReducer


class TestNoiseReducer(unittest.TestCase):
    def setUp(self) -> None:
        self.reducer = NoiseReducer()

    def test_first_signal_is_accepted(self) -> None:
        signal = PerceptionSignal(
            raw_data={"key": "A"}, source_module="input_awareness", signal_type="key_press"
        )
        self.assertFalse(self.reducer.should_suppress(signal))

    def test_rapid_repeat_is_suppressed(self) -> None:
        signal = PerceptionSignal(
            raw_data={"key": "A"}, source_module="input_awareness", signal_type="key_press"
        )
        self.assertFalse(self.reducer.should_suppress(signal))
        self.assertTrue(self.reducer.should_suppress(signal))

    def test_unbounced_signal_type_never_suppressed(self) -> None:
        signal = PerceptionSignal(
            raw_data={"frame": 1}, source_module="auditory", signal_type="audio_chunk"
        )
        self.assertFalse(self.reducer.should_suppress(signal))
        self.assertFalse(self.reducer.should_suppress(signal))


if __name__ == "__main__":
    unittest.main()
