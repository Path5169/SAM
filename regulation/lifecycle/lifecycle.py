"""Regulation participation in application lifecycle.

The HealthSupervisor governs lifecycle transitions; this module only reacts to them.
It holds no regulation logic of its own.
"""
from enum import Enum


class LifecycleState(Enum):
    UNINITIALIZED = "uninitialized"
    INITIALIZED = "initialized"
    ACTIVE = "active"
    SUSPENDED = "suspended"
    SHUTDOWN = "shutdown"


class LifecycleParticipant:
    def __init__(self):
        self._state = LifecycleState.UNINITIALIZED

    def initialize(self) -> None:
        self._state = LifecycleState.INITIALIZED

    def activate(self) -> None:
        self._state = LifecycleState.ACTIVE

    def suspend(self) -> None:
        # Signal state is preserved, not reset. Tick-based decay simply
        # pauses along with the rest of the application.
        self._state = LifecycleState.SUSPENDED

    def resume(self) -> None:
        self._state = LifecycleState.ACTIVE

    def shutdown(self) -> None:
        self._state = LifecycleState.SHUTDOWN

    @property
    def state(self) -> LifecycleState:
        return self._state
