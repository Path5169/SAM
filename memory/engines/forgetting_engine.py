from __future__ import annotations

from datetime import datetime, timezone

from ..core.models import ForgettingReport, MemoryStatus, MemoryTrace, SalienceLevel


class ForgettingEngine:
    """
    Applies biological forgetting to SAM's memories.

    Decay model: Ebbinghaus forgetting curve  R = e^(-t / S)
    where S (stability) is modulated by salience, access frequency,
    and consolidation status.

    Three forgetting outcomes:
      - Decay        : strength reduced, status unchanged
      - Archive      : strength ≤ ARCHIVE_THRESHOLD → status = ARCHIVED
      - Remove       : strength ≤ REMOVE_THRESHOLD  → status = DECAYED

    Stability multipliers by salience level:
      CRITICAL  10.0  (10× more stable than NORMAL)
      HIGH       3.0  ( 3× more stable)
      NORMAL     1.0
      LOW        0.4  (decays faster than NORMAL)

    The goal is useful memory, not infinite accumulation.
    """

    ARCHIVE_THRESHOLD = 0.15
    REMOVE_THRESHOLD = 0.05

    # Passed as consolidation_factor to decay_strength().
    # Multiplies into stability: higher value = slower decay.
    _DECAY_FACTOR: dict[SalienceLevel, float] = {
        SalienceLevel.CRITICAL: 10.0,
        SalienceLevel.HIGH: 3.0,
        SalienceLevel.NORMAL: 1.0,
        SalienceLevel.LOW: 0.4,
    }

    def __init__(self) -> None:
        self._log: list[ForgettingReport] = []
        self._last_applied: datetime | None = None

    
    # Primary forgetting pass
    

    def apply_forgetting(
        self,
        memories: list[MemoryTrace],
        elapsed_days: float = 1.0,
    ) -> ForgettingReport:
        report = ForgettingReport()

        for memory in memories:
            if memory.status == MemoryStatus.DECAYED:
                continue

            decay_factor = self._DECAY_FACTOR[memory.salience]

            if memory.status == MemoryStatus.ARCHIVED:
                # Archived memories decay twice as fast towards removal
                memory.decay_strength(elapsed_days * 2.0, consolidation_factor=decay_factor)
                if memory.strength <= self.REMOVE_THRESHOLD:
                    memory.status = MemoryStatus.DECAYED
                    report.removed_count += 1
                report.decayed_count += 1
                continue

            memory.decay_strength(elapsed_days, consolidation_factor=decay_factor)
            report.decayed_count += 1

            if memory.strength <= self.REMOVE_THRESHOLD:
                memory.status = MemoryStatus.ARCHIVED
                report.archived_count += 1
            elif memory.strength <= self.ARCHIVE_THRESHOLD:
                if memory.status != MemoryStatus.ARCHIVED:
                    memory.status = MemoryStatus.ARCHIVED
                    report.archived_count += 1

        self._last_applied = datetime.now(timezone.utc).replace(tzinfo=None)
        self._log.append(report)
        return report

    
    # Retention policy  (capacity-based)
    

    def apply_retention_policy(
        self,
        memories: list[MemoryTrace],
        max_memories: int = 10_000,
    ) -> ForgettingReport:
        """
        Force-archive the weakest non-critical memories when the active
        pool approaches capacity. Does not remove: only archives.
        """
        report = ForgettingReport()
        active = [
            m for m in memories
            if m.status == MemoryStatus.ACTIVE
            and m.salience not in (SalienceLevel.HIGH, SalienceLevel.CRITICAL)
        ]
        if len(active) <= max_memories:
            return report

        overflow = len(active) - max_memories
        candidates = sorted(active, key=lambda m: (m.strength, m.last_accessed.timestamp()))
        for memory in candidates[:overflow]:
            memory.status = MemoryStatus.ARCHIVED
            report.archived_count += 1

        self._log.append(report)
        return report

    
    # External signal integration
    

    def protect(self, memory: MemoryTrace, signal: float) -> None:
        """
        Raise a memory's salience to slow its decay.
        Called by Pain / Reward systems or explicit Brain requests.
        """
        if signal >= 0.9:
            memory.salience = SalienceLevel.CRITICAL
        elif signal >= 0.7:
            if memory.salience.value < SalienceLevel.HIGH.value:
                memory.salience = SalienceLevel.HIGH
        elif signal >= 0.4:
            if memory.salience.value < SalienceLevel.NORMAL.value:
                memory.salience = SalienceLevel.NORMAL

    
    # Reports
    

    def last_reports(self, n: int = 10) -> list[ForgettingReport]:
        return self._log[-n:]

    @property
    def last_applied(self) -> datetime | None:
        return self._last_applied
