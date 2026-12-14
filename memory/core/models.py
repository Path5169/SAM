from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class MemoryType(Enum):
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PROCEDURAL = "procedural"


class MemoryStatus(Enum):
    ACTIVE = "active"
    CONSOLIDATING = "consolidating"
    CONSOLIDATED = "consolidated"
    ARCHIVED = "archived"
    DECAYED = "decayed"


class SalienceLevel(Enum):
    LOW = 1
    NORMAL = 2
    HIGH = 3
    CRITICAL = 4


class RelationType(Enum):
    CAUSES = "causes"
    CAUSED_BY = "caused_by"
    RELATED_TO = "related_to"
    PART_OF = "part_of"
    CONTRADICTS = "contradicts"
    SUPPORTS = "supports"
    PRECEDES = "precedes"
    FOLLOWS = "follows"
    SIMILAR_TO = "similar_to"
    INVOLVES = "involves"


@dataclass
class MemoryTrace:
    """Fundamental unit of memory in SAM's memory system."""

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    memory_type: MemoryType = MemoryType.EPISODIC
    content: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=(lambda: datetime.now(timezone.utc).replace(tzinfo=None)))
    last_accessed: datetime = field(default_factory=(lambda: datetime.now(timezone.utc).replace(tzinfo=None)))
    last_consolidated: datetime | None = None
    access_count: int = 0
    strength: float = 1.0  # 0.0-1.0, decays over time
    salience: SalienceLevel = SalienceLevel.NORMAL
    status: MemoryStatus = MemoryStatus.ACTIVE
    tags: set[str] = field(default_factory=set)
    associations: dict[str, "RelationType"] = field(default_factory=dict)
    context: dict[str, Any] = field(default_factory=dict)
    source: str = ""
    reward_signal: float = 0.0
    pain_signal: float = 0.0

    def touch(self) -> None:
        self.last_accessed = datetime.now(timezone.utc).replace(tzinfo=None)
        self.access_count += 1

    def effective_salience(self) -> float:
        base = float(self.salience.value) / 4.0
        reward_bonus = min(self.reward_signal * 0.3, 0.3)
        pain_bonus = min(self.pain_signal * 0.3, 0.3)
        return min(base + reward_bonus + pain_bonus, 1.0)

    def decay_strength(self, elapsed_days: float, consolidation_factor: float = 1.0) -> None:
        """Ebbinghaus-inspired forgetting curve: R = e^(-t/S).

        Applied multiplicatively to the current strength so repeated
        calls (e.g. a daily forgetting pass) compound over time instead
        of recomputing an absolute value from elapsed_days alone: the
        latter meant elapsed_days=0 silently reset strength to 1.0
        regardless of prior decay.
        """
        if self.status == MemoryStatus.CONSOLIDATED:
            consolidation_factor *= 2.0
        stability = consolidation_factor * (1.0 + self.access_count * 0.1) * self.effective_salience()
        self.strength *= math.exp(-elapsed_days / max(stability, 0.1))


@dataclass
class EpisodicTrace(MemoryTrace):
    """A lived experience anchored in time."""

    episode_start: datetime = field(default_factory=(lambda: datetime.now(timezone.utc).replace(tzinfo=None)))
    episode_end: datetime | None = None
    participants: list[str] = field(default_factory=list)
    location: str = ""
    outcome: str = ""
    emotional_valence: float = 0.0  # -1.0 negative → +1.0 positive

    def __post_init__(self) -> None:
        self.memory_type = MemoryType.EPISODIC


@dataclass
class SemanticTrace(MemoryTrace):
    """A piece of structured knowledge."""

    concept: str = ""
    category: str = ""
    confidence: float = 1.0
    knowledge_relations: dict[str, list[str]] = field(default_factory=dict)
    definition: str = ""

    def __post_init__(self) -> None:
        self.memory_type = MemoryType.SEMANTIC


@dataclass
class ProceduralTrace(MemoryTrace):
    """A skill, workflow, or procedure SAM knows how to perform."""

    skill_name: str = ""
    steps: list[dict[str, Any]] = field(default_factory=list)
    preconditions: dict[str, Any] = field(default_factory=dict)
    postconditions: dict[str, Any] = field(default_factory=dict)
    success_rate: float = 1.0
    execution_count: int = 0
    last_executed: datetime | None = None
    domain: str = ""

    def __post_init__(self) -> None:
        self.memory_type = MemoryType.PROCEDURAL

    def record_execution(self, success: bool) -> None:
        self.execution_count += 1
        self.last_executed = datetime.now(timezone.utc).replace(tzinfo=None)
        alpha = 0.1
        self.success_rate = (1 - alpha) * self.success_rate + alpha * (1.0 if success else 0.0)


@dataclass
class WorkingMemorySlot:
    """A slot in the active working memory buffer."""

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    content: dict[str, Any] = field(default_factory=dict)
    source_memory_id: str | None = None
    created_at: datetime = field(default_factory=(lambda: datetime.now(timezone.utc).replace(tzinfo=None)))
    expires_at: datetime | None = None
    priority: float = 1.0
    label: str = ""

    def is_expired(self) -> bool:
        if self.expires_at is None:
            return False
        return datetime.now(timezone.utc).replace(tzinfo=None) > self.expires_at


@dataclass
class Association:
    """A typed relationship between two memory traces."""

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    source_id: str = ""
    target_id: str = ""
    relation: RelationType = RelationType.RELATED_TO
    strength: float = 1.0
    created_at: datetime = field(default_factory=(lambda: datetime.now(timezone.utc).replace(tzinfo=None)))
    reinforcement_count: int = 0

    def reinforce(self, delta: float = 0.1) -> None:
        self.strength = min(self.strength + delta, 1.0)
        self.reinforcement_count += 1


@dataclass
class RecallQuery:
    """A request for memory retrieval issued by the Brain."""

    query_text: str = ""
    tags: set[str] = field(default_factory=set)
    memory_types: list[MemoryType] = field(default_factory=list)
    context: dict[str, Any] = field(default_factory=dict)
    time_range: tuple[datetime, datetime] | None = None
    max_results: int = 10
    min_strength: float = 0.1
    include_archived: bool = False
    requester: str = "brain"


@dataclass
class RecallResult:
    """A memory returned from a recall operation."""

    memory: MemoryTrace
    relevance_score: float
    recall_path: list[str] = field(default_factory=list)
    confidence: float = 1.0


@dataclass
class ConsolidationReport:
    """Result of a consolidation pass."""

    consolidated_count: int = 0
    merged_count: int = 0
    strengthened_count: int = 0
    timestamp: datetime = field(default_factory=(lambda: datetime.now(timezone.utc).replace(tzinfo=None)))
    duration_seconds: float = 0.0


@dataclass
class ForgettingReport:
    """Result of a forgetting pass."""

    decayed_count: int = 0
    archived_count: int = 0
    removed_count: int = 0
    timestamp: datetime = field(default_factory=(lambda: datetime.now(timezone.utc).replace(tzinfo=None)))


@dataclass
class MemoryHealthReport:
    """Health snapshot of the memory system at a point in time."""

    timestamp: datetime = field(default_factory=(lambda: datetime.now(timezone.utc).replace(tzinfo=None)))
    total_memories: int = 0
    active_memories: int = 0
    archived_memories: int = 0
    decayed_memories: int = 0
    avg_strength: float = 0.0
    fragmentation_score: float = 0.0
    retrieval_success_rate: float = 1.0
    association_density: float = 0.0
    consolidation_backlog: int = 0
    working_memory_usage: float = 0.0
