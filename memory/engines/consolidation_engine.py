from __future__ import annotations

from datetime import datetime, timezone

from ..core.models import (
    ConsolidationReport,
    MemoryStatus,
    MemoryTrace,
    RelationType,
    SalienceLevel,
)
from .association_engine import AssociationEngine


class ConsolidationEngine:
    """
    Transforms recent experiences into long-term memories.

    Consolidation strengthens memories that are frequently accessed,
    highly salient, or flagged by reward/pain signals. Sleep-phase
    consolidation applies a deeper pass across all eligible memories
    and auto-generates similarity associations.

    Rules:
      - Eligible if: strength ≥ threshold OR salience ≥ HIGH OR access_count ≥ 3
      - Strength boost is salience-weighted
      - Reward calls reinforce() after positive outcomes
      - Incident Signals calls pain_encode() to elevate salience
      - Idle Cycle calls sleep_consolidation() during rest cycles
    """

    CONSOLIDATION_THRESHOLD = 0.5
    BASE_BOOST = 0.15

    def __init__(self, association_engine: AssociationEngine) -> None:
        self._associations = association_engine
        self._log: list[ConsolidationReport] = []

    
    # Primary consolidation
    

    def consolidate(self, memories: list[MemoryTrace]) -> ConsolidationReport:
        start = datetime.now(timezone.utc).replace(tzinfo=None)
        report = ConsolidationReport()

        eligible = [m for m in memories if self._is_eligible(m)]
        for memory in eligible:
            self._strengthen(memory)
            report.strengthened_count += 1
            if memory.status == MemoryStatus.ACTIVE:
                memory.status = MemoryStatus.CONSOLIDATED
                memory.last_consolidated = datetime.now(timezone.utc).replace(tzinfo=None)
                report.consolidated_count += 1

        report.merged_count = self._link_near_duplicates(eligible)
        report.duration_seconds = (datetime.now(timezone.utc).replace(tzinfo=None) - start).total_seconds()
        self._log.append(report)
        return report

    def sleep_consolidation(
        self, memories: list[MemoryTrace], depth: float = 1.5
    ) -> ConsolidationReport:
        """
        Deep consolidation pass triggered by the Idle Cycle.
        Applies stronger boosts and creates similarity associations
        between memories that share context.
        """
        start = datetime.now(timezone.utc).replace(tzinfo=None)
        report = ConsolidationReport()

        for memory in memories:
            if memory.status in (MemoryStatus.ARCHIVED, MemoryStatus.DECAYED):
                continue
            boost = self.BASE_BOOST * depth * memory.effective_salience()
            memory.strength = min(1.0, memory.strength + boost)
            memory.status = MemoryStatus.CONSOLIDATED
            memory.last_consolidated = datetime.now(timezone.utc).replace(tzinfo=None)
            report.consolidated_count += 1
            report.strengthened_count += 1

        # Auto-associate similar memories during sleep
        report.merged_count = self._auto_associate_similar(memories)
        report.duration_seconds = (datetime.now(timezone.utc).replace(tzinfo=None) - start).total_seconds()
        self._log.append(report)
        return report

    
    # External signal integration
    

    def reinforce(self, memory: MemoryTrace, reward_signal: float) -> None:
        """Called by Reward integration."""
        memory.reward_signal = min(1.0, memory.reward_signal + reward_signal)
        memory.strength = min(1.0, memory.strength + reward_signal * 0.2)

    def pain_encode(self, memory: MemoryTrace, pain_signal: float) -> None:
        """Called by Incident Signals integration, and by MemoryCore right
        after a trace is created with an initial pain_signal already set -
        so this must not blindly add onto a value it may have just set
        itself. Taking the max keeps both call sites correct: a fresh
        trace's own pain_signal is preserved, while a later, stronger
        pain report can still raise it."""
        memory.pain_signal = max(memory.pain_signal, min(1.0, pain_signal))
        if pain_signal > 0.5:
            memory.salience = max(memory.salience, SalienceLevel.HIGH, key=lambda s: s.value)
        memory.strength = min(1.0, memory.strength + pain_signal * 0.1)

    
    # Reports
    

    def last_reports(self, n: int = 10) -> list[ConsolidationReport]:
        return self._log[-n:]

    def consolidation_backlog(self, memories: list[MemoryTrace]) -> int:
        return sum(1 for m in memories if self._is_eligible(m) and m.last_consolidated is None)

    
    # Internal helpers
    

    def _is_eligible(self, memory: MemoryTrace) -> bool:
        if memory.status in (MemoryStatus.ARCHIVED, MemoryStatus.DECAYED):
            return False
        if memory.strength >= self.CONSOLIDATION_THRESHOLD:
            return True
        if memory.salience in (SalienceLevel.HIGH, SalienceLevel.CRITICAL):
            return True
        if memory.access_count >= 3:
            return True
        return False

    def _strengthen(self, memory: MemoryTrace) -> None:
        salience_bonus = (memory.salience.value / 4.0) * 0.1
        access_bonus = min(memory.access_count * 0.01, 0.05)
        memory.strength = min(1.0, memory.strength + self.BASE_BOOST + salience_bonus + access_bonus)

    def _link_near_duplicates(self, memories: list[MemoryTrace]) -> int:
        """
        Create SIMILAR_TO associations between memories sharing the same
        source+type+tag signature instead of destructively merging them.
        """
        seen: dict[str, str] = {}
        linked = 0
        for memory in memories:
            sig = f"{memory.memory_type.value}:{memory.source}:{','.join(sorted(memory.tags))}"
            if sig in seen:
                self._associations.associate(
                    seen[sig], memory.id, RelationType.SIMILAR_TO, strength=0.6
                )
                linked += 1
            else:
                seen[sig] = memory.id
        return linked

    def _auto_associate_similar(self, memories: list[MemoryTrace]) -> int:
        created = 0
        active = [m for m in memories if m.status not in (MemoryStatus.ARCHIVED, MemoryStatus.DECAYED)]
        for memory in active:
            similar_ids = self._associations.find_similar(memory, active, limit=3)
            for sim_id in similar_ids:
                existing = self._associations._find_existing(memory.id, sim_id, RelationType.SIMILAR_TO)
                if not existing:
                    self._associations.associate(
                        memory.id, sim_id, RelationType.SIMILAR_TO, strength=0.4
                    )
                    created += 1
        return created
