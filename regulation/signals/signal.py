"""Signal primitives.

A signal is an abstract modulation signal, not a command. It has intensity,
decays over time, can be contributed to by multiple sources at once, and
those contributions stack according to an explicit rule per signal.
"""
from dataclasses import dataclass, field
from enum import Enum


class SignalType(Enum):
    ALERTNESS = "alertness"
    FOCUS = "focus"
    EXPLORATION = "exploration"
    CAUTION = "caution"
    STABILITY = "stability"
    ADAPTABILITY = "adaptability"


class StackingRule(Enum):
    ADDITIVE = "additive"  # contributions from multiple sources sum, capped at 1.0
    MAX = "max"            # the strongest active contribution wins
    REPLACE = "replace"    # the most recent contribution overrides prior ones


@dataclass
class SignalDose:
    """A single contribution to a signal's level, originating from one trigger."""

    source: str
    intensity: float
    decay_rate: float            # fraction of intensity lost per tick
    duration_ticks: int | None   # None = no hard expiry, decay alone removes it
    applied_at_tick: int

    def remaining_ticks(self, current_tick: int) -> int | None:
        if self.duration_ticks is None:
            return None
        return max(0, self.duration_ticks - (current_tick - self.applied_at_tick))


@dataclass
class SignalState:
    """Aggregate state of one signal across all of its currently active doses."""

    signal_type: SignalType
    baseline: float = 0.0
    stacking_rule: StackingRule = StackingRule.ADDITIVE
    doses: list[SignalDose] = field(default_factory=list)

    def level(self, current_tick: int) -> float:
        active = [d for d in self.doses if d.remaining_ticks(current_tick) != 0]
        if not active:
            return self.baseline
        if self.stacking_rule == StackingRule.MAX:
            contribution = max(d.intensity for d in active)
        elif self.stacking_rule == StackingRule.REPLACE:
            contribution = active[-1].intensity
        else:
            contribution = sum(d.intensity for d in active)
        return max(0.0, min(1.0, self.baseline + contribution))

    def tick(self, current_tick: int, negligible_threshold: float = 0.01) -> None:
        """Decay every active dose and drop expired or negligible ones."""
        survivors = []
        for dose in self.doses:
            if dose.remaining_ticks(current_tick) == 0:
                continue
            dose.intensity *= (1.0 - dose.decay_rate)
            if dose.intensity >= negligible_threshold:
                survivors.append(dose)
        self.doses = survivors
