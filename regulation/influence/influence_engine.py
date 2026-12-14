"""Converts signal state into concrete, named influence values that other
components read. This is a stateless translator: it holds no history and makes
no decisions of its own. RegulationCore calls compute() once per tick.
"""
from dataclasses import dataclass
from ..signals.signal import SignalType
from ..modes.mode import Mode


@dataclass(frozen=True)
class InfluenceSnapshot:
    """Read-only modulation output. None of these values are commands -
    consuming components decide how, or whether, to act on them."""

    focus_modulation: float          # Brain: bias toward sustained attention
    exploration_modulation: float    # Brain: bias toward novelty-seeking
    caution_modulation: float        # Brain: bias toward conservative deliberation
    perception_sensitivity: float    # Perception: gain on incoming signal weighting
    noise_tolerance: float           # Perception: threshold below which signals are ignored
    reflex_sensitivity: float        # Reflex Engine: gain applied to existing reflex thresholds
    execution_conservatism: float    # Actuation: bias toward smaller, safer actions
    action_pacing: float             # Actuation: bias toward slower, stabilized execution
    mode: Mode


class InfluenceEngine:
    def compute(self, signals: dict[SignalType, float], mode: Mode) -> InfluenceSnapshot:
        alertness = signals[SignalType.ALERTNESS]
        focus = signals[SignalType.FOCUS]
        exploration = signals[SignalType.EXPLORATION]
        caution = signals[SignalType.CAUTION]
        stability = signals[SignalType.STABILITY]
        adaptability = signals[SignalType.ADAPTABILITY]

        return InfluenceSnapshot(
            focus_modulation=self._clamp(focus),
            exploration_modulation=self._clamp(exploration * (1 - 0.5 * caution)),
            caution_modulation=self._clamp(caution),
            perception_sensitivity=self._clamp(0.4 + 0.6 * alertness),
            noise_tolerance=self._clamp(1.0 - alertness),
            reflex_sensitivity=self._clamp(0.3 + 0.7 * alertness),
            execution_conservatism=self._clamp(caution * (1 - 0.3 * adaptability)),
            action_pacing=self._clamp(1.0 - (1.0 - stability) * 0.5),
            mode=mode,
        )

    @staticmethod
    def _clamp(value: float) -> float:
        return max(0.0, min(1.0, value))
