"""Data model for the Incident Signals.

PainEvidence  -> raw observation handed in by another component.
PainSignal    -> evidence after the Signal Generator gives it a provenance-preserving shape.
PainAssessment-> the Severity Assessment Engine's judgment about one signal.
PainOccurrence-> a signal + its assessment, kept for history.
PainState     -> the living record of one tracked pain condition over time.
PainStateSnapshot -> immutable, read-only view handed to escalation sinks and diagnostics.
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Optional

from .types import PainCategory, PainStatus, Severity

if TYPE_CHECKING:
    # Only needed for type-checking PainState.escalation_history; importing it at
    # runtime would create a needless dependency from the data model onto the
    # escalation subsystem.
    from .escalation.records import EscalationRecord


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class PainEvidence:
    """A single raw observation reported by another component.

    Evidence is the only thing the Incident Signals accepts as input. It never invents
    pain from assumptions -- only from what another component has actually observed.
    """

    source_component: str
    description: str
    observed_at: datetime = field(default_factory=_utcnow)
    raw_metric: Optional[float] = None
    context: dict[str, Any] = field(default_factory=dict)
    fingerprint: Optional[str] = None

    def resolved_fingerprint(self, category: PainCategory) -> str:
        """Stable identity for the condition this evidence describes.

        Callers may supply an explicit fingerprint (preferred, since the source
        component usually knows the natural identity of a condition, e.g. a
        connection ID). When absent, one is derived from category/source/
        description so that repeated identical evidence converges onto the same
        PainState instead of spawning duplicates.
        """
        if self.fingerprint:
            return self.fingerprint
        basis = f"{category.value}:{self.source_component}:{self.description}"
        return hashlib.sha256(basis.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class PainSignal:
    """Evidence transformed into a pain-shaped event with an estimated raw intensity."""

    signal_id: str
    category: PainCategory
    evidence: PainEvidence
    raw_intensity: float  # normalized 0.0-1.0, pre-history, pre-severity-mapping
    created_at: datetime = field(default_factory=_utcnow)

    @staticmethod
    def create(category: PainCategory, evidence: PainEvidence, raw_intensity: float) -> "PainSignal":
        return PainSignal(
            signal_id=str(uuid.uuid4()),
            category=category,
            evidence=evidence,
            raw_intensity=max(0.0, min(1.0, raw_intensity)),
        )


@dataclass(frozen=True)
class PainAssessment:
    """The Severity Assessment Engine's judgment about a single PainSignal."""

    severity: Severity
    confidence: float  # 0.0-1.0, how much the engine trusts this assessment
    score: float  # normalized 0.0-1.0 combined score used to derive severity


@dataclass
class PainOccurrence:
    """One signal/assessment pair, retained as part of a PainState's history."""

    signal: PainSignal
    assessment: PainAssessment
    recorded_at: datetime = field(default_factory=_utcnow)


@dataclass
class PainState:
    """The living record of one tracked pain condition.

    A PainState is identified by a fingerprint (see PainEvidence.resolved_fingerprint)
    and accumulates occurrences over time. It is mutable by design -- it is the
    Incident Signals's internal working memory -- but external consumers should only
    ever see it through `snapshot()`.
    """

    pain_id: str
    category: PainCategory
    source_component: str
    severity: Severity = Severity.NONE
    status: PainStatus = PainStatus.ACTIVE
    first_observed: datetime = field(default_factory=_utcnow)
    last_observed: datetime = field(default_factory=_utcnow)
    occurrence_count: int = 0
    occurrences: list[PainOccurrence] = field(default_factory=list)
    escalation_history: "list[EscalationRecord]" = field(default_factory=list)
    resolved_at: Optional[datetime] = None

    def snapshot(self) -> "PainStateSnapshot":
        return PainStateSnapshot(
            pain_id=self.pain_id,
            category=self.category,
            source_component=self.source_component,
            severity=self.severity,
            status=self.status,
            first_observed=self.first_observed,
            last_observed=self.last_observed,
            occurrence_count=self.occurrence_count,
        )


@dataclass(frozen=True)
class PainStateSnapshot:
    """Immutable, read-only view of a PainState.

    This is what crosses component boundaries -- escalation sinks and diagnostics
    consumers receive snapshots, never the live, mutable PainState.
    """

    pain_id: str
    category: PainCategory
    source_component: str
    severity: Severity
    status: PainStatus
    first_observed: datetime
    last_observed: datetime
    occurrence_count: int
