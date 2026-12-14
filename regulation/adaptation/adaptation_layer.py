"""Gradually adjusts trigger sensitivity based on observed frequency.

If a trigger kind fires often, its effect on signals is gradually scaled
down (habituation) so the application doesn't stay pinned at an extreme from
repeated, possibly redundant, signals. If it stops firing, sensitivity
relaxes back toward normal. This is tendency-shaping, not cognition.
"""
from dataclasses import dataclass
from ..triggers.trigger_framework import TriggerSource


@dataclass
class SensitivityState:
    sensitivity: float = 1.0
    occurrence_rate_ema: float = 0.0  # exponential moving average of "did this fire this tick"


class AdaptationLayer:
    def __init__(self, ema_alpha: float = 0.05, min_sensitivity: float = 0.4,
                 max_sensitivity: float = 1.2, habituation_rate: float = 0.6):
        self._ema_alpha = ema_alpha
        self._min_sensitivity = min_sensitivity
        self._max_sensitivity = max_sensitivity
        self._habituation_rate = habituation_rate
        self._states: dict[tuple[TriggerSource, str], SensitivityState] = {}

    def record_occurrence(self, source: TriggerSource, kind: str) -> None:
        state = self._states.setdefault((source, kind), SensitivityState())
        state.occurrence_rate_ema = (1 - self._ema_alpha) * state.occurrence_rate_ema + self._ema_alpha
        self._recompute(state)

    def tick(self) -> None:
        """Call once per application tick so the rate decays for triggers that stopped firing."""
        for state in self._states.values():
            state.occurrence_rate_ema *= (1 - self._ema_alpha)
            self._recompute(state)

    def _recompute(self, state: SensitivityState) -> None:
        target = 1.0 - self._habituation_rate * state.occurrence_rate_ema
        state.sensitivity = max(self._min_sensitivity, min(self._max_sensitivity, target))

    def sensitivity_for(self, source: TriggerSource, kind: str) -> float:
        state = self._states.get((source, kind))
        return state.sensitivity if state else 1.0
