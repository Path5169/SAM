"""Registry owning the live state of every signal in the application.

This is the only place signal levels are mutated. Everything else
(triggers, equilibrium, influence) reads from or writes through this.
"""
from .signal import SignalState, SignalType, SignalDose, StackingRule

DEFAULT_STACKING: dict[SignalType, StackingRule] = {
    SignalType.ALERTNESS: StackingRule.MAX,
    SignalType.FOCUS: StackingRule.ADDITIVE,
    SignalType.EXPLORATION: StackingRule.ADDITIVE,
    SignalType.CAUTION: StackingRule.MAX,
    SignalType.STABILITY: StackingRule.REPLACE,
    SignalType.ADAPTABILITY: StackingRule.REPLACE,
}

# Resting levels for an application with no active triggers. STABILITY defaults
# high (not 0) because "low stability" is what signals a need for recovery --
# an untriggered application should not read as needing recovery.
DEFAULT_BASELINES: dict[SignalType, float] = {
    SignalType.ALERTNESS: 0.3,
    SignalType.FOCUS: 0.3,
    SignalType.EXPLORATION: 0.2,
    SignalType.CAUTION: 0.2,
    SignalType.STABILITY: 0.8,
    SignalType.ADAPTABILITY: 0.5,
}


class SignalRegistry:
    def __init__(self, baselines: dict[SignalType, float] | None = None):
        merged_baselines = dict(DEFAULT_BASELINES)
        if baselines:
            merged_baselines.update(baselines)
        self._states: dict[SignalType, SignalState] = {
            h: SignalState(
                signal_type=h,
                baseline=merged_baselines[h],
                stacking_rule=DEFAULT_STACKING[h],
            )
            for h in SignalType
        }
        self._tick = 0

    def apply_dose(self, signal_type: SignalType, source: str, intensity: float,
                    decay_rate: float = 0.05, duration_ticks: int | None = None) -> None:
        dose = SignalDose(
            source=source,
            intensity=max(0.0, min(1.0, intensity)),
            decay_rate=decay_rate,
            duration_ticks=duration_ticks,
            applied_at_tick=self._tick,
        )
        self._states[signal_type].doses.append(dose)

    def scale_active_doses(self, signal_type: SignalType, factor: float) -> None:
        """Used by the Equilibrium Manager to dampen sustained elevation in place."""
        for dose in self._states[signal_type].doses:
            dose.intensity *= factor

    def tick(self) -> None:
        self._tick += 1
        for state in self._states.values():
            state.tick(self._tick)

    def level(self, signal_type: SignalType) -> float:
        return self._states[signal_type].level(self._tick)

    def snapshot(self) -> dict[SignalType, float]:
        return {h: self.level(h) for h in SignalType}

    def set_baseline(self, signal_type: SignalType, baseline: float) -> None:
        self._states[signal_type].baseline = max(0.0, min(1.0, baseline))

    @property
    def current_tick(self) -> int:
        return self._tick
