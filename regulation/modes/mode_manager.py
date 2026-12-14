"""Determines and transitions the application's operating mode from signal state.

Modes emerge from thresholds on the signal snapshot rather than being set
directly by any other component. A minimum dwell time prevents rapid flapping
between modes when signal levels hover near a threshold.
"""
from dataclasses import dataclass
from typing import Callable
from ..signals.signal import SignalType
from .mode import Mode, MODE_PRIORITY

ModeRule = Callable[[dict[SignalType, float]], bool]


@dataclass(frozen=True)
class ModeTransition:
    from_mode: Mode
    to_mode: Mode
    tick: int
    reason: str


class ModeManager:
    def __init__(self, min_dwell_ticks: int = 5, history_limit: int = 200):
        self._rules: dict[Mode, ModeRule] = self._default_rules()
        self._current: Mode = Mode.NORMAL
        self._entered_at: int = 0
        self._min_dwell_ticks = min_dwell_ticks
        self._history: list[ModeTransition] = []
        self._history_limit = history_limit

    @staticmethod
    def _default_rules() -> dict[Mode, ModeRule]:
        return {
            Mode.RECOVERY: lambda h: h[SignalType.STABILITY] < 0.25,
            Mode.ALERT: lambda h: h[SignalType.ALERTNESS] > 0.7,
            Mode.CAUTIOUS: lambda h: h[SignalType.CAUTION] > 0.6,
            Mode.HIGH_LOAD: lambda h: h[SignalType.FOCUS] > 0.6 and h[SignalType.ALERTNESS] > 0.5,
            Mode.FOCUSED: lambda h: h[SignalType.FOCUS] > 0.55,
            Mode.EXPLORATORY: lambda h: h[SignalType.EXPLORATION] > 0.55,
            Mode.LOW_ACTIVITY: lambda h: h[SignalType.ALERTNESS] < 0.2 and h[SignalType.FOCUS] < 0.2,
        }

    def evaluate(self, signal_snapshot: dict[SignalType, float], current_tick: int) -> Mode:
        qualifying = [m for m, rule in self._rules.items() if rule(signal_snapshot)]
        target = max(qualifying, key=lambda m: MODE_PRIORITY[m]) if qualifying else Mode.NORMAL

        if target == self._current:
            return self._current

        dwell = current_tick - self._entered_at
        flapping_down = MODE_PRIORITY[target] <= MODE_PRIORITY[self._current]
        if dwell < self._min_dwell_ticks and flapping_down:
            return self._current

        self._transition(target, current_tick, reason="signal thresholds")
        return self._current

    def _transition(self, target: Mode, tick: int, reason: str) -> None:
        self._history.append(ModeTransition(self._current, target, tick, reason))
        if len(self._history) > self._history_limit:
            self._history.pop(0)
        self._current = target
        self._entered_at = tick

    @property
    def current_mode(self) -> Mode:
        return self._current

    def history(self) -> list[ModeTransition]:
        return list(self._history)
