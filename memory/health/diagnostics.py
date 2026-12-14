from __future__ import annotations

from typing import Any

from ..core.models import (
    Association,
    ConsolidationReport,
    ForgettingReport,
    MemoryHealthReport,
    MemoryTrace,
)


class MemoryDiagnostics:
    """
    Produces diagnostic reports on memory system state.

    All methods are pure: they take data as arguments and return
    structured dicts. No side effects. No state.
    """

    def memory_statistics(self, all_memories: list[MemoryTrace]) -> dict[str, Any]:
        total = len(all_memories)
        if total == 0:
            return {"total": 0}

        by_type: dict[str, int] = {}
        by_status: dict[str, int] = {}
        by_salience: dict[str, int] = {}
        by_source: dict[str, int] = {}
        strengths: list[float] = []

        for m in all_memories:
            key_type = m.memory_type.value
            by_type[key_type] = by_type.get(key_type, 0) + 1

            key_status = m.status.value
            by_status[key_status] = by_status.get(key_status, 0) + 1

            key_sal = m.salience.name
            by_salience[key_sal] = by_salience.get(key_sal, 0) + 1

            if m.source:
                by_source[m.source] = by_source.get(m.source, 0) + 1

            strengths.append(m.strength)

        avg = sum(strengths) / len(strengths)
        return {
            "total": total,
            "by_type": by_type,
            "by_status": by_status,
            "by_salience": by_salience,
            "avg_strength": round(avg, 4),
            "min_strength": round(min(strengths), 4),
            "max_strength": round(max(strengths), 4),
            "top_sources": dict(
                sorted(by_source.items(), key=lambda x: -x[1])[:10]
            ),
        }

    def consolidation_summary(
        self, reports: list[ConsolidationReport]
    ) -> dict[str, Any]:
        if not reports:
            return {"report_count": 0}
        return {
            "report_count": len(reports),
            "total_consolidated": sum(r.consolidated_count for r in reports),
            "total_merged": sum(r.merged_count for r in reports),
            "total_strengthened": sum(r.strengthened_count for r in reports),
            "avg_duration_seconds": round(
                sum(r.duration_seconds for r in reports) / len(reports), 4
            ),
            "last_consolidation": reports[-1].timestamp.isoformat(),
        }

    def forgetting_summary(self, reports: list[ForgettingReport]) -> dict[str, Any]:
        if not reports:
            return {"report_count": 0}
        return {
            "report_count": len(reports),
            "total_decayed": sum(r.decayed_count for r in reports),
            "total_archived": sum(r.archived_count for r in reports),
            "total_removed": sum(r.removed_count for r in reports),
            "last_forgetting": reports[-1].timestamp.isoformat(),
        }

    def relationship_map(
        self,
        memory_id: str,
        all_associations: list[Association],
    ) -> dict[str, Any]:
        nodes: set[str] = {memory_id}
        edges: list[dict[str, Any]] = []

        for assoc in all_associations:
            if assoc.source_id == memory_id or assoc.target_id == memory_id:
                nodes.add(assoc.source_id)
                nodes.add(assoc.target_id)
                edges.append(
                    {
                        "source": assoc.source_id,
                        "target": assoc.target_id,
                        "relation": assoc.relation.value,
                        "strength": round(assoc.strength, 3),
                    }
                )

        return {
            "root": memory_id,
            "node_count": len(nodes),
            "edge_count": len(edges),
            "nodes": list(nodes),
            "edges": edges,
        }

    def health_trend(self, snapshots: list[MemoryHealthReport]) -> dict[str, Any]:
        if not snapshots:
            return {"snapshot_count": 0}
        return {
            "snapshot_count": len(snapshots),
            "avg_strength_trend": [round(s.avg_strength, 3) for s in snapshots],
            "total_memories_trend": [s.total_memories for s in snapshots],
            "retrieval_success_trend": [
                round(s.retrieval_success_rate, 3) for s in snapshots
            ],
            "fragmentation_trend": [
                round(s.fragmentation_score, 3) for s in snapshots
            ],
            "timestamps": [s.timestamp.isoformat() for s in snapshots],
        }

    def access_hotspots(
        self, all_memories: list[MemoryTrace], top_n: int = 10
    ) -> list[dict[str, Any]]:
        """Return the most frequently accessed memories."""
        sorted_by_access = sorted(
            all_memories, key=lambda m: m.access_count, reverse=True
        )
        return [
            {
                "id": m.id,
                "type": m.memory_type.value,
                "access_count": m.access_count,
                "strength": round(m.strength, 3),
                "tags": list(m.tags),
                "last_accessed": m.last_accessed.isoformat(),
            }
            for m in sorted_by_access[:top_n]
        ]
