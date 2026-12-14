"""Cleanup Coordinator.

Schedules and supervises cleanup operations, deciding disposition for
each detected waste candidate and ensuring removal only happens after
validation. The Maintenance System never removes anything destructively
without a confidence check, and it never owns the resource being removed
-- the owning component performs the physical removal.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field

from .archive_coordinator import ArchiveCoordinator
from .interfaces import RemovableWasteSource
from .types import (
    CleanupDisposition,
    CleanupOutcome,
    CleanupTask,
    CleanupTriggerType,
    WasteCandidate,
)
from .waste_detection import WasteDetectionEngine

logger = logging.getLogger(__name__)

MINIMUM_REMOVAL_CONFIDENCE = 0.6


@dataclass
class CleanupCycleReport:
    trigger: CleanupTriggerType
    outcomes: list[CleanupOutcome] = field(default_factory=list)

    @property
    def succeeded(self) -> list[CleanupOutcome]:
        return [o for o in self.outcomes if o.succeeded]

    @property
    def failed(self) -> list[CleanupOutcome]:
        return [o for o in self.outcomes if not o.succeeded]


class CleanupCoordinator:
    def __init__(
        self,
        detection_engine: WasteDetectionEngine,
        archive_coordinator: ArchiveCoordinator,
        minimum_removal_confidence: float = MINIMUM_REMOVAL_CONFIDENCE,
    ) -> None:
        self._detection_engine = detection_engine
        self._archive_coordinator = archive_coordinator
        self._minimum_removal_confidence = minimum_removal_confidence
        self._removable_sources: dict[str, RemovableWasteSource] = {}
        self._history: list[CleanupOutcome] = []

    def register_removable_source(self, source: RemovableWasteSource) -> None:
        self._removable_sources[source.component_name()] = source

    def decide_disposition(self, candidate: WasteCandidate) -> CleanupDisposition:
        if self._archive_coordinator.should_archive(candidate):
            return CleanupDisposition.ARCHIVE
        if candidate.confidence < self._minimum_removal_confidence:
            return CleanupDisposition.DEFER
        if candidate.source_component not in self._removable_sources:
            return CleanupDisposition.DEFER
        return CleanupDisposition.REMOVE

    def run_cycle(
        self,
        trigger: CleanupTriggerType,
        candidates: list[WasteCandidate] | None = None,
    ) -> CleanupCycleReport:
        candidates = (
            candidates if candidates is not None else self._detection_engine.scan_all()
        )
        report = CleanupCycleReport(trigger=trigger)

        for candidate in candidates:
            disposition = self.decide_disposition(candidate)
            task = CleanupTask(
                task_id=str(uuid.uuid4()),
                candidate=candidate,
                disposition=disposition,
                trigger=trigger,
            )
            outcome = self._execute(task)
            report.outcomes.append(outcome)
            self._history.append(outcome)

        return report

    def _execute(self, task: CleanupTask) -> CleanupOutcome:
        candidate = task.candidate
        try:
            match task.disposition:
                case CleanupDisposition.ARCHIVE:
                    self._archive_coordinator.archive(candidate)
                    source = self._removable_sources.get(candidate.source_component)
                    if source is not None:
                        source.remove_waste(candidate.candidate_id)
                    return CleanupOutcome(task=task, succeeded=True, detail="archived")
                case CleanupDisposition.REMOVE:
                    source = self._removable_sources[candidate.source_component]
                    removed = source.remove_waste(candidate.candidate_id)
                    return CleanupOutcome(
                        task=task,
                        succeeded=removed,
                        detail="removed" if removed else "owning component declined removal",
                    )
                case CleanupDisposition.DEFER:
                    return CleanupOutcome(task=task, succeeded=False, detail="deferred")
                case _:
                    return CleanupOutcome(task=task, succeeded=False, detail="ignored")
        except Exception as exc:
            logger.exception("Cleanup task %s failed", task.task_id)
            return CleanupOutcome(task=task, succeeded=False, detail=f"error: {exc}")

    def history(self) -> list[CleanupOutcome]:
        return list(self._history)
