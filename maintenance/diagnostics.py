"""Hygiene Diagnostics.

Aggregates state from the other components into reports that make the
Maintenance System's behavior understandable and debuggable: cleanup
histories, waste reports, archive statistics, hygiene trends,
reclamation reports, and policy effectiveness.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .archive_coordinator import ArchiveCoordinator
from .cleanup_coordinator import CleanupCoordinator
from .hygiene_monitor import HygieneMonitor
from .reclamation_manager import ResourceReclamationManager


@dataclass
class DiagnosticsReport:
    waste_report: dict[str, Any] = field(default_factory=dict)
    archive_statistics: dict[str, Any] = field(default_factory=dict)
    hygiene_trend: list[dict[str, Any]] = field(default_factory=list)
    reclamation_report: dict[str, Any] = field(default_factory=dict)
    cleanliness_summary: dict[str, Any] = field(default_factory=dict)


class HygieneDiagnostics:
    def __init__(
        self,
        cleanup_coordinator: CleanupCoordinator,
        archive_coordinator: ArchiveCoordinator,
        hygiene_monitor: HygieneMonitor,
        reclamation_manager: ResourceReclamationManager,
    ) -> None:
        self._cleanup_coordinator = cleanup_coordinator
        self._archive_coordinator = archive_coordinator
        self._hygiene_monitor = hygiene_monitor
        self._reclamation_manager = reclamation_manager

    def waste_report(self) -> dict[str, Any]:
        history = self._cleanup_coordinator.history()
        by_disposition: dict[str, int] = {}
        for outcome in history:
            key = outcome.task.disposition.name
            by_disposition[key] = by_disposition.get(key, 0) + 1
        return {
            "total_processed": len(history),
            "succeeded": len([o for o in history if o.succeeded]),
            "by_disposition": by_disposition,
        }

    def archive_statistics(self) -> dict[str, Any]:
        return dict(self._archive_coordinator.statistics())

    def hygiene_trend(self, last_n: int = 10) -> list[dict[str, Any]]:
        return [
            {
                "score": s.score,
                "risk_level": s.risk_level.name,
                "taken_at": s.taken_at.isoformat(),
            }
            for s in self._hygiene_monitor.trend(last_n)
        ]

    def reclamation_report(self) -> dict[str, Any]:
        history = self._reclamation_manager.history()
        return {
            "total_attempted": len(history),
            "succeeded": len([o for o in history if o.succeeded]),
            "reclaimed_bytes": sum(
                o.candidate.estimated_size_bytes or 0 for o in history if o.succeeded
            ),
        }

    def full_report(self) -> DiagnosticsReport:
        return DiagnosticsReport(
            waste_report=self.waste_report(),
            archive_statistics=self.archive_statistics(),
            hygiene_trend=self.hygiene_trend(),
            reclamation_report=self.reclamation_report(),
            cleanliness_summary={
                "active_alerts": len(self._hygiene_monitor.active_alerts()),
            },
        )
