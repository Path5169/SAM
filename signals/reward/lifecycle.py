"""HealthSupervisor-facing lifecycle adapter.

The HealthSupervisor governs lifecycle across the whole application and only needs to
know about the LifecycleParticipant protocol (on_initialize/on_activate/
on_suspend/on_resume/on_shutdown). This adapter translates those calls
into RewardCore's own lifecycle methods, keeping the HealthSupervisor-facing contract
separate from RewardCore's richer internal API.
"""
from __future__ import annotations

from .core import RewardCore


class RewardSystemLifecycle:
    """Implements `LifecycleParticipant` (see interfaces.py) for a RewardCore."""

    def __init__(self, core: RewardCore) -> None:
        self._core = core

    def on_initialize(self) -> None:
        self._core.initialize()

    def on_activate(self) -> None:
        self._core.activate()

    def on_suspend(self) -> None:
        self._core.suspend()

    def on_resume(self) -> None:
        self._core.resume()

    def on_shutdown(self) -> None:
        self._core.shutdown()
