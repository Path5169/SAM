"""State Awareness Engine: what condition SAM is currently in.

Maintains two independent axes: activity (what SAM is doing) and health
(how well SAM is doing it). The aggregation policy is intentionally
simple and transparent: the most recent signal on each axis wins, and
every signal is retained in history for diagnostics. Anything more
elaborate (weighting, decay, conflict resolution between components) belongs
to whichever component disagrees with another's report, not to this engine.
"""

import threading
from collections import deque

from self_model.core.types import ActivityState, HealthState, StateSignal, StateSnapshot, utc_now

_ACTIVITY_VALUES = {member.value for member in ActivityState}
_HEALTH_VALUES = {member.value for member in HealthState}


class UnknownStateDimensionError(ValueError):
    pass


class StateAwarenessEngine:
    def __init__(self, history_limit: int = 500) -> None:
        self._lock = threading.RLock()
        self._history: deque[StateSignal] = deque(maxlen=history_limit)
        self._activity = ActivityState.UNKNOWN
        self._health = HealthState.UNKNOWN
        self._activity_source: str | None = None
        self._health_source: str | None = None
        self._updated_at = utc_now()

    def ingest_signal(self, signal: StateSignal) -> StateSnapshot:
        with self._lock:
            if signal.dimension == "activity":
                if signal.value not in _ACTIVITY_VALUES:
                    raise UnknownStateDimensionError(signal.value)
                self._activity = ActivityState(signal.value)
                self._activity_source = signal.source_component
            elif signal.dimension == "health":
                if signal.value not in _HEALTH_VALUES:
                    raise UnknownStateDimensionError(signal.value)
                self._health = HealthState(signal.value)
                self._health_source = signal.source_component
            else:
                raise UnknownStateDimensionError(signal.dimension)

            self._history.append(signal)
            self._updated_at = signal.observed_at
            return self.get_current_state()

    def get_current_state(self) -> StateSnapshot:
        with self._lock:
            return StateSnapshot(
                activity=self._activity,
                health=self._health,
                updated_at=self._updated_at,
                activity_source=self._activity_source,
                health_source=self._health_source,
            )

    def get_history(self, limit: int | None = None) -> list[StateSignal]:
        with self._lock:
            items = list(self._history)
        return items[-limit:] if limit else items
