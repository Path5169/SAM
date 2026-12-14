"""Maintains long-run stability: dampens sustained extremes and nudges the
application back toward baseline. Equilibrium does not erase modulation -
it prevents modulation from becoming a permanent, rigid state.
"""
from dataclasses import dataclass
from ..signals.registry import SignalRegistry
from ..signals.signal import SignalType


@dataclass(frozen=True)
class EquilibriumRecord:
    tick: int
    signal_type: SignalType
    action: str
    level_before: float
    level_after: float


class EquilibriumManager:
    def __init__(self, sustained_threshold_ticks: int = 30, high_level: float = 0.75,
                 dampening_rate: float = 0.1, history_limit: int = 200):
        self._sustained_threshold_ticks = sustained_threshold_ticks
        self._high_level = high_level
        self._dampening_rate = dampening_rate
        self._elevated_since: dict[SignalType, int | None] = {h: None for h in SignalType}
        self._records: list[EquilibriumRecord] = []
        self._history_limit = history_limit

    def regulate(self, registry: SignalRegistry) -> None:
        tick = registry.current_tick
        for signal_type in SignalType:
            level = registry.level(signal_type)

            if level < self._high_level:
                self._elevated_since[signal_type] = None
                continue

            if self._elevated_since[signal_type] is None:
                self._elevated_since[signal_type] = tick
            elif tick - self._elevated_since[signal_type] >= self._sustained_threshold_ticks:
                self._dampen(registry, signal_type, level, tick)

    def _dampen(self, registry: SignalRegistry, signal_type: SignalType,
                level: float, tick: int) -> None:
        factor = 1.0 - self._dampening_rate
        registry.scale_active_doses(signal_type, factor)
        new_level = registry.level(signal_type)
        self._records.append(
            EquilibriumRecord(tick, signal_type, "sustained_dampening", level, new_level)
        )
        if len(self._records) > self._history_limit:
            self._records.pop(0)
        self._elevated_since[signal_type] = tick  # restart the window after intervening

    def records(self) -> list[EquilibriumRecord]:
        return list(self._records)
