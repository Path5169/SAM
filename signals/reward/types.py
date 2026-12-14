"""Core value types and immutable data records for the Reward.

These types describe the *shape* of reward-related information without
containing business logic. Every other module in this package may depend
on `types`; `types` depends on nothing else in the package.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import IntEnum
from typing import Any, Mapping
from uuid import UUID, uuid4


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class RewardLevel(IntEnum):
    """Discrete intensity bands assigned by the Assessment Engine.

    Backed by IntEnum so comparisons (e.g. ``level >= RewardLevel.MODERATE``)
    are meaningful and persisted values are plain integers.
    """
    NONE = 0
    MINOR = 1
    MODERATE = 2
    HIGH = 3
    EXCEPTIONAL = 4


class SourceComponent(str):
    """Identifies which component reported a candidate beneficial outcome.

    A plain ``str`` subtype rather than a closed Enum, so components that do
    not exist yet can report outcomes without requiring a change to this
    module. Known components are exposed below as constants for convenience
    and typo-safety; using the constants is recommended but not required.
    """
    __slots__ = ()


ACTUATION = SourceComponent("actuation")
DIGESTIVE_SYSTEM = SourceComponent("ingestion")
IO_GATEWAY = SourceComponent("io_gateway")
THREAT_MONITOR = SourceComponent("threat_monitor")
REGULATION = SourceComponent("regulation")
PERCEPTION_SYSTEM = SourceComponent("perception")
UNKNOWN_COMPONENT = SourceComponent("unknown")


@dataclass(frozen=True, slots=True)
class OutcomeReport:
    """Input contract: a candidate beneficial outcome reported by another component.

    This is the *only* shape the Reward accepts from the rest of
    the application. Producing one of these does not guarantee a reward is
    generated: the Assessment Engine may still decide the outcome was
    not significant enough.
    """
    source_component: SourceComponent
    description: str
    category_key: str
    raw_strength: float            # unnormalized "how beneficial", >= 0
    evidence_quality: float        # 0.0-1.0, how trustworthy the measurement is
    pattern_key: str | None = None
    metrics: Mapping[str, float] = field(default_factory=dict)
    occurred_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class Provenance:
    """Evidence trail attached to a single reward signal."""
    source_component: SourceComponent
    originating_event: str
    observed_at: datetime
    evidence: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RewardSignal:
    """An immutable historical record of a single reward event.

    Once created, a RewardSignal never changes. Decay and aggregation are
    applied externally by the ReinforcementTracker / RewardDecayEngine;
    the signal itself stays a faithful record of what was observed.
    """
    id: UUID
    category_key: str
    level: RewardLevel
    magnitude: float          # normalized strength in [0.0, 1.0]
    confidence: float         # estimated reliability in [0.0, 1.0]
    pattern_key: str
    provenance: Provenance
    created_at: datetime

    @staticmethod
    def new(
        *,
        category_key: str,
        level: RewardLevel,
        magnitude: float,
        confidence: float,
        pattern_key: str,
        provenance: Provenance,
        created_at: datetime | None = None,
    ) -> "RewardSignal":
        return RewardSignal(
            id=uuid4(),
            category_key=category_key,
            level=level,
            magnitude=magnitude,
            confidence=confidence,
            pattern_key=pattern_key,
            provenance=provenance,
            created_at=created_at or utcnow(),
        )


@dataclass(frozen=True, slots=True)
class RewardAwarenessNotification:
    """What the Brain (or any other awareness consumer) receives per signal.

    Deliberately smaller than RewardSignal: it is a notification of
    *awareness*, not a transfer of the full historical record.
    """
    pattern_key: str
    category_key: str
    level: RewardLevel
    magnitude: float
    confidence: float
    current_strength: float
    source_component: SourceComponent
    created_at: datetime

    @staticmethod
    def from_signal(signal: RewardSignal, current_strength: float) -> "RewardAwarenessNotification":
        return RewardAwarenessNotification(
            pattern_key=signal.pattern_key,
            category_key=signal.category_key,
            level=signal.level,
            magnitude=signal.magnitude,
            confidence=signal.confidence,
            current_strength=current_strength,
            source_component=signal.provenance.source_component,
            created_at=signal.created_at,
        )
