"""Resource Reclamation Manager.

Coordinates safe recovery of unused resources: released handles, expired
caches, unused allocations, idle structures. The Maintenance System plans
and verifies reclamation; the owning component performs the actual release,
since the Maintenance System does not own resources.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from .interfaces import ResourceOwner
from .types import ReclamationCandidate, ReclamationOutcome, utc_now

logger = logging.getLogger(__name__)


@dataclass
class ReclamationReport:
    outcomes: list[ReclamationOutcome] = field(default_factory=list)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(
            o.candidate.estimated_size_bytes or 0 for o in self.outcomes if o.succeeded
        )


class ResourceReclamationManager:
    def __init__(self, minimum_idle_seconds: float = 300.0) -> None:
        self._owners: dict[str, ResourceOwner] = {}
        self._minimum_idle_seconds = minimum_idle_seconds
        self._history: list[ReclamationOutcome] = []

    def register_owner(self, owner: ResourceOwner) -> None:
        self._owners[owner.owner_name()] = owner

    def plan(self) -> list[ReclamationCandidate]:
        now = utc_now()
        plan: list[ReclamationCandidate] = []
        for owner in self._owners.values():
            try:
                for candidate in owner.list_idle_resources():
                    idle_seconds = (now - candidate.idle_since).total_seconds()
                    if idle_seconds >= self._minimum_idle_seconds:
                        plan.append(candidate)
            except Exception:
                logger.exception(
                    "Failed listing idle resources for owner '%s'", owner.owner_name()
                )
        return plan

    def reclaim(self, candidate: ReclamationCandidate) -> ReclamationOutcome:
        owner = self._owners.get(candidate.owner_name)
        if owner is None:
            outcome = ReclamationOutcome(
                candidate=candidate,
                succeeded=False,
                detail=f"unknown owner '{candidate.owner_name}'",
            )
        else:
            try:
                released = owner.release_resource(candidate.resource_id)
                outcome = ReclamationOutcome(
                    candidate=candidate,
                    succeeded=released,
                    detail="released" if released else "owner declined release",
                )
            except Exception as exc:
                logger.exception("Reclamation failed for %s", candidate.resource_id)
                outcome = ReclamationOutcome(
                    candidate=candidate, succeeded=False, detail=str(exc)
                )

        self._history.append(outcome)
        return outcome

    def run_cycle(self) -> ReclamationReport:
        report = ReclamationReport()
        for candidate in self.plan():
            report.outcomes.append(self.reclaim(candidate))
        return report

    def history(self) -> list[ReclamationOutcome]:
        return list(self._history)
