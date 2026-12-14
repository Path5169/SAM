"""Maintenance Core.

The central coordinator of application hygiene. It composes waste
detection, cleanup, archiving, hygiene monitoring, policy evaluation,
reclamation, and diagnostics into a single facade, and participates in
the application's lifecycle. It cleans; it does not govern, think, or
decide goals.
"""

from __future__ import annotations

from datetime import datetime
from typing import Callable

from .archive_coordinator import ArchiveCoordinator
from .cleanup_coordinator import CleanupCoordinator, CleanupCycleReport
from .diagnostics import DiagnosticsReport, HygieneDiagnostics
from .events import CleanupSignal, CleanupSignalType
from .hygiene_monitor import HygieneMonitor
from .interfaces import (
    ArchivableSource,
    PainSignalSource,
    RemovableWasteSource,
    ResourceOwner,
    SignalEmitter,
    SleepWindowProvider,
    WasteSource,
)
from .lifecycle import MaintenanceLifecycle
from .policy_engine import CleanupPolicy, CleanupPolicyEngine, PolicyContext
from .reclamation_manager import ReclamationReport, ResourceReclamationManager
from .types import CleanupTriggerType, HygieneSnapshot, utc_now
from .waste_detection import WasteDetectionEngine


class MaintenanceCore:
    def __init__(
        self,
        signal_emitter: SignalEmitter | None = None,
        sleep_window_provider: SleepWindowProvider | None = None,
        pain_signal_source: PainSignalSource | None = None,
        archive_coordinator: ArchiveCoordinator | None = None,
        capacity_used_ratio_fn: Callable[[], float] | None = None,
    ) -> None:
        self._detection_engine = WasteDetectionEngine()
        self._archive_coordinator = archive_coordinator or ArchiveCoordinator()
        self._cleanup_coordinator = CleanupCoordinator(
            self._detection_engine, self._archive_coordinator
        )
        self._hygiene_monitor = HygieneMonitor()
        self._policy_engine = CleanupPolicyEngine()
        self._reclamation_manager = ResourceReclamationManager()
        self._diagnostics = HygieneDiagnostics(
            self._cleanup_coordinator,
            self._archive_coordinator,
            self._hygiene_monitor,
            self._reclamation_manager,
        )
        self._lifecycle = MaintenanceLifecycle()

        self._signal_emitter = signal_emitter
        self._sleep_window_provider = sleep_window_provider
        self._pain_signal_source = pain_signal_source
        self._capacity_used_ratio_fn = capacity_used_ratio_fn or (lambda: 0.0)
        self._last_run_at: datetime | None = None

    # -- registration ------------------------------------------------------

    def register_waste_source(self, source: WasteSource) -> None:
        self._detection_engine.register_source(source)
        if isinstance(source, RemovableWasteSource):
            self._cleanup_coordinator.register_removable_source(source)

    def register_archivable_source(self, source: ArchivableSource) -> None:
        self._archive_coordinator.register_source(source)

    def register_resource_owner(self, owner: ResourceOwner) -> None:
        self._reclamation_manager.register_owner(owner)

    def register_policy(self, policy: CleanupPolicy) -> None:
        self._policy_engine.register_policy(policy)

    # -- cleanup -------------------------------------------------------------

    def run_cleanup_cycle(self, trigger: CleanupTriggerType) -> CleanupCycleReport | None:
        if not self._lifecycle.is_active():
            return None

        candidates = self._detection_engine.scan_all()
        context = PolicyContext(
            trigger=trigger,
            now=utc_now(),
            waste_backlog_size=len(candidates),
            capacity_used_ratio=self._capacity_used_ratio_fn(),
            sleep_window_open=self._is_sleep_window_open(),
            last_run_at=self._last_run_at,
        )
        decision = self._policy_engine.evaluate(context)
        if not decision.should_run:
            return None

        self._emit(CleanupSignalType.CLEANUP_CYCLE_STARTED, {"trigger": trigger.name})
        report = self._cleanup_coordinator.run_cycle(trigger, candidates)
        self._last_run_at = utc_now()
        self._emit(
            CleanupSignalType.CLEANUP_CYCLE_COMPLETED,
            {"trigger": trigger.name, "processed": len(report.outcomes)},
        )
        return report

    def run_sleep_cleanup(self) -> CleanupCycleReport | None:
        return self.run_cleanup_cycle(CleanupTriggerType.SLEEP_TRIGGERED)

    def run_reclamation_cycle(self) -> ReclamationReport:
        report = self._reclamation_manager.run_cycle()
        for outcome in report.outcomes:
            if outcome.succeeded:
                self._emit(
                    CleanupSignalType.RESOURCE_RECLAIMED,
                    {"resource_id": outcome.candidate.resource_id},
                )
        return report

    def observe_pain_signals(self) -> int:
        """Treats persistent pain as a hint, never as a directive. Returns
        how many persistent pain signals were observed this call.
        """
        if self._pain_signal_source is None:
            return 0
        return len(self._pain_signal_source.persistent_pain_signal_ids())

    # -- hygiene -----------------------------------------------------------

    def score_hygiene(self, normalized_metrics: dict[str, float]) -> HygieneSnapshot:
        snapshot = self._hygiene_monitor.score(normalized_metrics)
        for alert in self._hygiene_monitor.active_alerts():
            self._emit(
                CleanupSignalType.HYGIENE_ALERT_RAISED,
                {"risk_level": alert.risk_level.name, "reason": alert.reason},
            )
        self._hygiene_monitor.clear_alerts()
        return snapshot

    def diagnostics_report(self) -> DiagnosticsReport:
        return self._diagnostics.full_report()

    # -- lifecycle (implements the LifecycleParticipant protocol) ----------

    def on_initialize(self) -> None:
        self._lifecycle.on_initialize()

    def on_activate(self) -> None:
        self._lifecycle.on_activate()

    def on_suspend(self) -> None:
        self._lifecycle.on_suspend()

    def on_resume(self) -> None:
        self._lifecycle.on_resume()

    def on_shutdown(self) -> None:
        self._lifecycle.on_shutdown()

    # -- internals -----------------------------------------------------------

    def _is_sleep_window_open(self) -> bool:
        if self._sleep_window_provider is None:
            return False
        return self._sleep_window_provider.is_cleanup_window_open()

    def _emit(self, signal_type: CleanupSignalType, payload: dict) -> None:
        if self._signal_emitter is not None:
            self._signal_emitter.emit(
                CleanupSignal(signal_type=signal_type, payload=payload)
            )
