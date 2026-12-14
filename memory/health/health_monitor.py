from __future__ import annotations

from statistics import mean, variance

from ..core.models import MemoryHealthReport, MemoryStatus, MemoryTrace


class HealthMonitor:
    """
    Tracks the health of SAM's memory system over time.

    Produces point-in-time snapshots covering:
      - Memory population counts by status
      - Average and distribution of memory strengths
      - Fragmentation (variance in strength across active memories)
      - Retrieval success rate (rolling 100-query window)
      - Association density
      - Consolidation backlog

    Fragmentation is high when active memories have wildly uneven strengths,
    suggesting the forgetting engine or consolidation engine needs a pass.
    """

    def __init__(self) -> None:
        self._snapshots: list[MemoryHealthReport] = []
        self._retrieval_outcomes: list[bool] = []

    
    # Snapshot
    

    def snapshot(
        self,
        all_memories: list[MemoryTrace],
        working_memory_usage: float,
        association_density: float,
        consolidation_backlog: int,
    ) -> MemoryHealthReport:
        total = len(all_memories)
        active = [m for m in all_memories if m.status == MemoryStatus.ACTIVE]
        archived = sum(1 for m in all_memories if m.status == MemoryStatus.ARCHIVED)
        decayed = sum(1 for m in all_memories if m.status == MemoryStatus.DECAYED)

        strengths = [m.strength for m in active]
        avg_strength = mean(strengths) if strengths else 0.0
        fragmentation = self._fragmentation(strengths)

        report = MemoryHealthReport(
            total_memories=total,
            active_memories=len(active),
            archived_memories=archived,
            decayed_memories=decayed,
            avg_strength=avg_strength,
            fragmentation_score=fragmentation,
            retrieval_success_rate=self._success_rate(),
            association_density=association_density,
            consolidation_backlog=consolidation_backlog,
            working_memory_usage=working_memory_usage,
        )
        self._snapshots.append(report)
        return report

    
    # Retrieval outcome recording
    

    def record_retrieval(self, success: bool) -> None:
        self._retrieval_outcomes.append(success)
        if len(self._retrieval_outcomes) > 500:
            self._retrieval_outcomes = self._retrieval_outcomes[-500:]

    
    # Health assessment
    

    def is_healthy(self, report: MemoryHealthReport) -> bool:
        if report.avg_strength < 0.2:
            return False
        if report.fragmentation_score > 0.8:
            return False
        if report.retrieval_success_rate < 0.5:
            return False
        if report.working_memory_usage > 0.95:
            return False
        return True

    def health_alerts(self, report: MemoryHealthReport) -> list[str]:
        alerts: list[str] = []
        if report.avg_strength < 0.2:
            alerts.append("LOW_AVERAGE_STRENGTH")
        if report.fragmentation_score > 0.8:
            alerts.append("HIGH_FRAGMENTATION")
        if report.retrieval_success_rate < 0.5:
            alerts.append("LOW_RETRIEVAL_SUCCESS")
        if report.working_memory_usage > 0.95:
            alerts.append("WORKING_MEMORY_NEAR_FULL")
        if report.consolidation_backlog > 500:
            alerts.append("CONSOLIDATION_BACKLOG_HIGH")
        return alerts

    
    # History
    

    def recent_snapshots(self, n: int = 10) -> list[MemoryHealthReport]:
        return self._snapshots[-n:]

    
    # Internal helpers
    

    def _fragmentation(self, strengths: list[float]) -> float:
        if len(strengths) < 2:
            return 0.0
        var = variance(strengths)
        # Normalise: variance in [0, 0.25] for values in [0, 1]
        return min(var * 4.0, 1.0)

    def _success_rate(self) -> float:
        recent = self._retrieval_outcomes[-100:]
        if not recent:
            return 1.0
        return sum(recent) / len(recent)
