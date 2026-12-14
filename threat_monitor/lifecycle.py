"""Python port of threat_monitor/lifecycle/LifecycleParticipant.ts."""

from __future__ import annotations

from .types import LifecycleState


class LifecycleParticipant:
    """Manages the Threat Monitor's own lifecycle state.

    The HealthSupervisor governs existence -- it calls these hooks. The
    Threat Monitor participates -- it responds to them.

    When not ACTIVE, observe() calls are silently dropped by
    ThreatMonitorCore to prevent spurious detections during startup or
    shutdown transitions.
    """

    def __init__(self) -> None:
        self._state: str = LifecycleState.UNINITIALIZED

    def get_state(self) -> str:
        return self._state

    def is_operational(self) -> bool:
        return self._state == LifecycleState.ACTIVE

    async def on_initialize(self) -> None:
        self._assert_state(LifecycleState.UNINITIALIZED, "on_initialize")
        self._state = LifecycleState.INITIALIZING

    async def on_activate(self) -> None:
        self._assert_state(LifecycleState.INITIALIZING, "on_activate")
        self._state = LifecycleState.ACTIVE

    async def on_suspend(self) -> None:
        self._assert_state(LifecycleState.ACTIVE, "on_suspend")
        self._state = LifecycleState.SUSPENDED

    async def on_resume(self) -> None:
        self._assert_state(LifecycleState.SUSPENDED, "on_resume")
        self._state = LifecycleState.RESUMING
        self._state = LifecycleState.ACTIVE

    async def on_shutdown(self) -> None:
        if self._state == LifecycleState.TERMINATED:
            return
        self._state = LifecycleState.SHUTTING_DOWN
        self._state = LifecycleState.TERMINATED

    def _assert_state(self, expected: str, hook: str) -> None:
        if self._state != expected:
            raise RuntimeError(
                f'LifecycleParticipant.{hook} called from invalid state '
                f'"{self._state}" (expected "{expected}").'
            )
