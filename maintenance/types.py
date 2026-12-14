"""Shared data types for the Maintenance System.

These types form the vocabulary used across waste detection, cleanup,
archiving, hygiene monitoring, policy evaluation, and reclamation. No
business logic lives here; this module only defines shape and meaning.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum, auto
from typing import Any


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class WasteCategory(Enum):
    EXPIRED_SESSION = auto()
    ABANDONED_WORKFLOW = auto()
    UNUSED_STATE = auto()
    DEAD_REFERENCE = auto()
    TEMPORARY_ARTIFACT = auto()
    STALE_DIAGNOSTIC = auto()
    ORPHANED_RESOURCE = auto()
    OTHER = auto()


class WastePriority(Enum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


class CleanupDisposition(Enum):
    """What the application should do with a piece of detected waste."""

    REMOVE = auto()
    ARCHIVE = auto()
    RECLAIM = auto()
    DEFER = auto()
    IGNORE = auto()


class CleanupTriggerType(Enum):
    TIME_BASED = auto()
    CAPACITY_BASED = auto()
    EVENT_TRIGGERED = auto()
    SLEEP_TRIGGERED = auto()
    MANUAL = auto()


class LifecycleStage(Enum):
    DORMANT = auto()
    INITIALIZING = auto()
    ACTIVE = auto()
    SUSPENDED = auto()
    SHUTTING_DOWN = auto()


class HygieneRiskLevel(Enum):
    HEALTHY = auto()
    WATCH = auto()
    ELEVATED = auto()
    CRITICAL = auto()


class ArchiveRetentionTier(Enum):
    SHORT_TERM = auto()
    MEDIUM_TERM = auto()
    LONG_TERM = auto()
    INDEFINITE = auto()


@dataclass(frozen=True, slots=True)
class WasteCandidate:
    """A single unit of potential waste reported by an component-side source."""

    candidate_id: str
    source_component: str
    category: WasteCategory
    description: str
    detected_at: datetime = field(default_factory=utc_now)
    confidence: float = 1.0  # 0.0 - 1.0, how sure the source is this is waste
    priority: WastePriority = WastePriority.MEDIUM
    estimated_size_bytes: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class CleanupTask:
    task_id: str
    candidate: WasteCandidate
    disposition: CleanupDisposition
    trigger: CleanupTriggerType
    created_at: datetime = field(default_factory=utc_now)


@dataclass(frozen=True, slots=True)
class CleanupOutcome:
    task: CleanupTask
    succeeded: bool
    completed_at: datetime = field(default_factory=utc_now)
    detail: str = ""


@dataclass(frozen=True, slots=True)
class RetentionPolicy:
    tier: ArchiveRetentionTier
    retain_for_days: int | None  # None means indefinite
    description: str = ""


@dataclass(frozen=True, slots=True)
class ArchiveEntry:
    entry_id: str
    candidate: WasteCandidate
    storage_location: str
    retention: RetentionPolicy
    archived_at: datetime = field(default_factory=utc_now)
    retrieval_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class HygieneSnapshot:
    score: float  # 0 (filthy) - 100 (pristine)
    risk_level: HygieneRiskLevel
    metrics: dict[str, float]
    taken_at: datetime = field(default_factory=utc_now)


@dataclass(frozen=True, slots=True)
class HygieneAlert:
    alert_id: str
    risk_level: HygieneRiskLevel
    reason: str
    raised_at: datetime = field(default_factory=utc_now)


@dataclass(frozen=True, slots=True)
class ReclamationCandidate:
    candidate_id: str
    owner_name: str
    resource_id: str
    description: str
    idle_since: datetime
    estimated_size_bytes: int | None = None


@dataclass(frozen=True, slots=True)
class ReclamationOutcome:
    candidate: ReclamationCandidate
    succeeded: bool
    completed_at: datetime = field(default_factory=utc_now)
    detail: str = ""


@dataclass(frozen=True, slots=True)
class PolicyEvaluationResult:
    should_run: bool
    triggered_by: list[str]
    reason: str
