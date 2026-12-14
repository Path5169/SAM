"""Lifecycle Participation: the Security module reacts to lifecycle state changes
governed by the HealthSupervisor. It never initiates or decides lifecycle transitions -
it only adjusts exposure in response to them.
"""

from __future__ import annotations

from security.exposure import ExposureManager
from security.models import LifecycleState


class SecurityLifecycleParticipant:
    def __init__(self, exposure: ExposureManager) -> None:
        self._exposure = exposure
        self._state: LifecycleState = LifecycleState.DORMANT

    @property
    def state(self) -> LifecycleState:
        return self._state

    def on_initialize(self) -> None:
        self._state = LifecycleState.INITIALIZING

    def on_activate(self) -> None:
        self._state = LifecycleState.ACTIVE
        self._exposure.exit_reduced_exposure()

    def on_suspend(self) -> None:
        self._state = LifecycleState.SUSPENDED
        self._exposure.enter_reduced_exposure()

    def on_resume(self) -> None:
        self._state = LifecycleState.ACTIVE
        self._exposure.exit_reduced_exposure()

    def on_shutdown(self) -> None:
        self._state = LifecycleState.SHUTTING_DOWN
        self._exposure.enter_reduced_exposure()

    def sync_with_health_supervisor(self, health_supervisor_state: LifecycleState) -> None:
        """Mirror the HealthSupervisor's authoritative lifecycle state without owning
        the transition logic itself."""
        transitions = {
            LifecycleState.INITIALIZING: self.on_initialize,
            LifecycleState.ACTIVE: self.on_activate,
            LifecycleState.SUSPENDED: self.on_suspend,
            LifecycleState.SHUTTING_DOWN: self.on_shutdown,
            LifecycleState.OFFLINE: self.on_shutdown,
        }
        transitions.get(health_supervisor_state, lambda: None)()

    def apply_sleep_state(self, is_recovering: bool) -> None:
        """Idle Cycle signal: reduce exposure during recovery without
        altering the application's lifecycle state itself."""
        if is_recovering:
            self._exposure.enter_reduced_exposure()
        elif self._state is LifecycleState.ACTIVE:
            self._exposure.exit_reduced_exposure()
