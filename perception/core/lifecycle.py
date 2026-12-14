from __future__ import annotations

from enum import Enum
from threading import RLock
from typing import Callable


class ApplicationState(Enum):
    DORMANT = "dormant"
    INITIALIZING = "initializing"
    ACTIVE = "active"
    SUSPENDED = "suspended"
    SHUTTING_DOWN = "shutting_down"
    TERMINATED = "terminated"


_VALID_TRANSITIONS: dict[ApplicationState, frozenset[ApplicationState]] = {
    ApplicationState.DORMANT:       frozenset({ApplicationState.INITIALIZING}),
    ApplicationState.INITIALIZING:  frozenset({ApplicationState.ACTIVE, ApplicationState.TERMINATED}),
    ApplicationState.ACTIVE:        frozenset({ApplicationState.SUSPENDED, ApplicationState.SHUTTING_DOWN}),
    ApplicationState.SUSPENDED:     frozenset({ApplicationState.ACTIVE, ApplicationState.SHUTTING_DOWN}),
    ApplicationState.SHUTTING_DOWN: frozenset({ApplicationState.TERMINATED}),
    ApplicationState.TERMINATED:    frozenset(),
}

StateListener = Callable[[ApplicationState, ApplicationState], None]


class SensoryLifecycle:
    """
    Tracks the Perception's participation in the application lifecycle.

    The HealthSupervisor governs lifecycle. This class translates HealthSupervisor-driven state
    changes into Perception behavior transitions.
    """

    def __init__(self) -> None:
        self._state = ApplicationState.DORMANT
        self._listeners: list[StateListener] = []
        self._lock = RLock()

    @property
    def state(self) -> ApplicationState:
        return self._state

    def is_perceiving(self) -> bool:
        return self._state == ApplicationState.ACTIVE

    def transition(self, target: ApplicationState) -> None:
        with self._lock:
            allowed = _VALID_TRANSITIONS.get(self._state, frozenset())
            if target not in allowed:
                raise InvalidLifecycleTransition(
                    f"Cannot transition from {self._state.value!r} to {target.value!r}"
                )
            previous = self._state
            self._state = target

        for listener in self._listeners:
            listener(previous, target)

    def register_listener(self, listener: StateListener) -> None:
        self._listeners.append(listener)


class InvalidLifecycleTransition(Exception):
    pass
