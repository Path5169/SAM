"""Defines how other components cause regulation changes, and routes those events
to signal effects. The Regulation module never originates a TriggerEvent -
it only reacts to one submitted by another component.
"""
from dataclasses import dataclass
from enum import Enum
from typing import Callable
from ..signals.registry import SignalRegistry
from ..signals.signal import SignalType


class TriggerSource(Enum):
    THREAT_MONITOR = "threat_monitor"
    HEART = "health_supervisor"
    BRAIN = "brain"
    DIAGNOSTICS = "diagnostics"


@dataclass(frozen=True)
class TriggerEvent:
    """Inbound signal from another component."""

    source: TriggerSource
    kind: str
    magnitude: float  # 0.0-1.0, severity/strength as reported by the source component
    metadata: dict | None = None


@dataclass(frozen=True)
class TriggerEffect:
    signal_type: SignalType
    intensity_scale: float  # multiplied by event.magnitude and adaptation sensitivity
    decay_rate: float
    duration_ticks: int | None


# The single place that defines "what triggers what." Extend this table to
# wire in new trigger kinds; do not branch on source/kind anywhere else.
TRIGGER_TABLE: dict[tuple[TriggerSource, str], list[TriggerEffect]] = {
    (TriggerSource.THREAT_MONITOR, "elevated_threat"): [
        TriggerEffect(SignalType.CAUTION, 0.8, 0.015, 200),
        TriggerEffect(SignalType.ALERTNESS, 0.6, 0.02, 150),
    ],
    (TriggerSource.THREAT_MONITOR, "sustained_anomaly"): [
        TriggerEffect(SignalType.CAUTION, 1.0, 0.01, 300),
    ],
    (TriggerSource.HEART, "high_workload"): [
        TriggerEffect(SignalType.FOCUS, 0.7, 0.02, 150),
        TriggerEffect(SignalType.ALERTNESS, 0.4, 0.02, 150),
    ],
    (TriggerSource.HEART, "recovery_period"): [
        TriggerEffect(SignalType.STABILITY, 0.9, 0.005, 250),
    ],
    (TriggerSource.BRAIN, "deliberate_exploration"): [
        TriggerEffect(SignalType.EXPLORATION, 0.8, 0.015, 150),
    ],
    (TriggerSource.BRAIN, "requested_focus"): [
        TriggerEffect(SignalType.FOCUS, 0.85, 0.015, 150),
    ],
    (TriggerSource.DIAGNOSTICS, "performance_degradation"): [
        TriggerEffect(SignalType.CAUTION, 0.5, 0.02, 100),
    ],
    (TriggerSource.DIAGNOSTICS, "resource_constraint"): [
        TriggerEffect(SignalType.ADAPTABILITY, 0.6, 0.015, 150),
    ],
}


class TriggerFramework:
    def __init__(self, sensitivity_provider: Callable[[TriggerSource, str], float] | None = None,
                 trace_limit: int = 200):
        self._sensitivity_provider = sensitivity_provider or (lambda s, k: 1.0)
        self._trace: list[TriggerEvent] = []
        self._trace_limit = trace_limit

    def process(self, event: TriggerEvent, registry: SignalRegistry) -> None:
        effects = TRIGGER_TABLE.get((event.source, event.kind))
        if not effects:
            self._record(event)  # still traced, even if it produced no effect
            return

        sensitivity = self._sensitivity_provider(event.source, event.kind)
        for effect in effects:
            registry.apply_dose(
                effect.signal_type,
                source=f"{event.source.value}:{event.kind}",
                intensity=event.magnitude * effect.intensity_scale * sensitivity,
                decay_rate=effect.decay_rate,
                duration_ticks=effect.duration_ticks,
            )
        self._record(event)

    def _record(self, event: TriggerEvent) -> None:
        self._trace.append(event)
        if len(self._trace) > self._trace_limit:
            self._trace.pop(0)

    def trace(self) -> list[TriggerEvent]:
        return list(self._trace)
