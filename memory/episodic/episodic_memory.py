from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from typing import TYPE_CHECKING

from ..core.models import EpisodicTrace, MemoryStatus, SalienceLevel

if TYPE_CHECKING:
    from ..storage.persistence import TracePersistence


class EpisodicMemory:
    """
    Stores SAM's lived experiences: conversations, tasks, events, outcomes.

    Each trace is a discrete episode with a temporal anchor, participants,
    context snapshot, and outcome. The store is queried chronologically
    and by participant or outcome keyword.

    This store does not decide what is important. It records what happened.

    Persistence is opt-in: pass `persistence=` to get write-through SQLite
    durability. Omitting it (the default) preserves the original pure
    in-process behaviour used by the existing test suite.
    """

    def __init__(self, persistence: "TracePersistence | None" = None) -> None:
        self._traces: dict[str, EpisodicTrace] = {}
        self._persistence = persistence
        if persistence is not None:
            for trace in persistence.load_all("episodic"):
                self._traces[trace.id] = trace

    
    # Core store operations
    

    def store(self, trace: EpisodicTrace) -> str:
        self._traces[trace.id] = trace
        if self._persistence is not None:
            self._persistence.save(trace)
        return trace.id

    def retrieve(self, memory_id: str) -> EpisodicTrace | None:
        trace = self._traces.get(memory_id)
        if trace:
            trace.touch()
        return trace

    def update(self, trace: EpisodicTrace) -> None:
        if trace.id in self._traces:
            self._traces[trace.id] = trace
            if self._persistence is not None:
                self._persistence.save(trace)

    def delete(self, memory_id: str) -> bool:
        existed = self._traces.pop(memory_id, None) is not None
        if existed and self._persistence is not None:
            self._persistence.delete(memory_id)
        return existed

    def all_ids(self) -> list[str]:
        return list(self._traces.keys())

    def all_traces(self) -> list[EpisodicTrace]:
        return list(self._traces.values())

    def count(self) -> int:
        return len(self._traces)

    
    # High-level encoding
    

    def record_experience(
        self,
        content: dict[str, Any],
        participants: list[str] | None = None,
        outcome: str = "",
        emotional_valence: float = 0.0,
        location: str = "",
        salience: SalienceLevel = SalienceLevel.NORMAL,
        tags: set[str] | None = None,
        context: dict[str, Any] | None = None,
        source: str = "",
        reward_signal: float = 0.0,
        pain_signal: float = 0.0,
    ) -> EpisodicTrace:
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        trace = EpisodicTrace(
            content=content,
            participants=participants or [],
            outcome=outcome,
            emotional_valence=emotional_valence,
            location=location,
            salience=salience,
            tags=tags or set(),
            context=context or {},
            source=source,
            reward_signal=reward_signal,
            pain_signal=pain_signal,
            episode_start=now,
        )
        self.store(trace)
        return trace

    def close_episode(self, memory_id: str, outcome: str = "") -> bool:
        trace = self._traces.get(memory_id)
        if not trace:
            return False
        trace.episode_end = datetime.now(timezone.utc).replace(tzinfo=None)
        if outcome:
            trace.outcome = outcome
        if self._persistence is not None:
            self._persistence.save(trace)
        return True

    def flush_all(self) -> None:
        """Re-persist every currently-held trace. Safety net for in-place
        mutations (touch(), decay_strength(), reinforce(), pain_encode())
        that don't route through store()/update(). Called on graceful
        shutdown."""
        if self._persistence is not None:
            for trace in self._traces.values():
                self._persistence.save(trace)

    
    # Queries
    

    def query_by_participant(self, participant: str) -> list[EpisodicTrace]:
        return [t for t in self._traces.values() if participant in t.participants]

    def query_by_time_range(self, start: datetime, end: datetime) -> list[EpisodicTrace]:
        return [t for t in self._traces.values() if start <= t.episode_start <= end]

    def query_by_outcome_keyword(self, keyword: str) -> list[EpisodicTrace]:
        kw = keyword.lower()
        return [t for t in self._traces.values() if kw in t.outcome.lower()]

    def query_by_location(self, location: str) -> list[EpisodicTrace]:
        loc = location.lower()
        return [t for t in self._traces.values() if loc in t.location.lower()]

    def query_active(self) -> list[EpisodicTrace]:
        return [t for t in self._traces.values() if t.status == MemoryStatus.ACTIVE]

    def query_by_valence(self, min_valence: float, max_valence: float) -> list[EpisodicTrace]:
        return [
            t for t in self._traces.values()
            if min_valence <= t.emotional_valence <= max_valence
        ]

    def most_recent(self, limit: int = 10) -> list[EpisodicTrace]:
        sorted_traces = sorted(
            self._traces.values(), key=lambda t: t.episode_start, reverse=True
        )
        return sorted_traces[:limit]
