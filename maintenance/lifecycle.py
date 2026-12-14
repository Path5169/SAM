"""Lifecycle participation.

The HealthSupervisor governs the application's lifecycle. The Maintenance System only
reacts to lifecycle transitions it is told about: pausing cleanup
activity gracefully on suspension, resuming it carefully, and being
ready to flush diagnostics on shutdown.
"""

from __future__ import annotations

import logging

from .types import LifecycleStage

logger = logging.getLogger(__name__)


class MaintenanceLifecycle:
    def __init__(self) -> None:
        self._stage = LifecycleStage.DORMANT

    @property
    def stage(self) -> LifecycleStage:
        return self._stage

    def on_initialize(self) -> None:
        logger.info("Maintenance System initializing")
        self._stage = LifecycleStage.INITIALIZING

    def on_activate(self) -> None:
        logger.info("Maintenance System active")
        self._stage = LifecycleStage.ACTIVE

    def on_suspend(self) -> None:
        logger.info("Maintenance System suspending cleanup activity")
        self._stage = LifecycleStage.SUSPENDED

    def on_resume(self) -> None:
        logger.info("Maintenance System resuming")
        self._stage = LifecycleStage.ACTIVE

    def on_shutdown(self) -> None:
        logger.info("Maintenance System shutting down")
        self._stage = LifecycleStage.SHUTTING_DOWN

    def is_active(self) -> bool:
        return self._stage is LifecycleStage.ACTIVE
