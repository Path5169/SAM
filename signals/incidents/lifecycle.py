"""Incident Signals lifecycle participation.

The HealthSupervisor governs the application's lifecycle. The Incident Signals only reacts to the
phases it is told about: it initializes, activates, suspends, resumes, and shuts
down in step, without ever deciding lifecycle transitions itself.

While SUSPENDED, the Incident Signals still records evidence (so nothing is silently
lost) but withholds escalation, since escalating during a suspended phase would
mean acting on the application's behalf rather than just maintaining awareness.
"""

from __future__ import annotations

from .types import ApplicationLifecycleState

_ACTIVATABLE_FROM = (ApplicationLifecycleState.INITIALIZED, ApplicationLifecycleState.SUSPENDED)


class PainSystemLifecycle:
    def __init__(self):
        self._state = ApplicationLifecycleState.UNINITIALIZED

    @property
    def state(self) -> ApplicationLifecycleState:
        return self._state

    def initialize(self) -> None:
        self._state = ApplicationLifecycleState.INITIALIZED

    def activate(self) -> None:
        if self._state not in _ACTIVATABLE_FROM:
            raise RuntimeError(f"Cannot activate Incident Signals from state {self._state}")
        self._state = ApplicationLifecycleState.ACTIVE

    def suspend(self) -> None:
        if self._state != ApplicationLifecycleState.ACTIVE:
            raise RuntimeError(f"Cannot suspend Incident Signals from state {self._state}")
        self._state = ApplicationLifecycleState.SUSPENDED

    def resume(self) -> None:
        if self._state != ApplicationLifecycleState.SUSPENDED:
            raise RuntimeError(f"Cannot resume Incident Signals from state {self._state}")
        self._state = ApplicationLifecycleState.ACTIVE

    def shutdown(self) -> None:
        self._state = ApplicationLifecycleState.SHUTDOWN

    def accepts_intake(self) -> bool:
        return self._state in (ApplicationLifecycleState.ACTIVE, ApplicationLifecycleState.SUSPENDED)

    def accepts_escalation(self) -> bool:
        return self._state == ApplicationLifecycleState.ACTIVE
