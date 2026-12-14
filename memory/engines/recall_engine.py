from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from ..core.models import MemoryStatus, MemoryTrace, RecallQuery, RecallResult
from .association_engine import AssociationEngine


class RecallEngine:
    """
    Retrieves memories from stores using multiple recall strategies.

    Strategies:
      - Tag recall      : exact or overlapping tag match
      - Content recall  : keyword presence in serialised content
      - Context recall  : context key/value match
      - Timeline recall : chronological window
      - Associative     : graph traversal from a seed memory
      - ID recall       : exact identity lookup

    All strategies return ranked RecallResult lists sorted by relevance_score.
    Score is a weighted composite of tag overlap, content match, context match,
    recency, strength, and access frequency.
    """

    def __init__(self, association_engine: AssociationEngine) -> None:
        self._associations = association_engine
        self._history: list[dict[str, Any]] = []

    
    # Primary recall
    

    def recall(
        self, query: RecallQuery, all_memories: list[MemoryTrace]
    ) -> list[RecallResult]:
        candidates = self._filter(query, all_memories)
        scored = self._score(query, candidates)
        results = sorted(scored, key=lambda r: r.relevance_score, reverse=True)
        results = results[: query.max_results]
        for r in results:
            r.memory.touch()
        self._record(query, results)
        return results

    def recall_by_id(
        self, memory_id: str, all_memories: list[MemoryTrace]
    ) -> MemoryTrace | None:
        for m in all_memories:
            if m.id == memory_id:
                m.touch()
                return m
        return None

    def recall_associated(
        self,
        memory_id: str,
        all_memories: list[MemoryTrace],
        depth: int = 2,
        min_strength: float = 0.3,
    ) -> list[RecallResult]:
        connected_ids = set(self._associations.traverse(memory_id, depth, min_strength))
        memory_map = {m.id: m for m in all_memories}
        results: list[RecallResult] = []

        for mid in connected_ids:
            mem = memory_map.get(mid)
            if not mem or mem.status == MemoryStatus.DECAYED:
                continue
            assocs = self._associations.get_associations(memory_id)
            edge_strength = max(
                (a.strength for a in assocs if a.target_id == mid or a.source_id == mid),
                default=0.5,
            )
            results.append(
                RecallResult(
                    memory=mem,
                    relevance_score=edge_strength,
                    recall_path=["association"],
                    confidence=mem.strength,
                )
            )
            mem.touch()

        return sorted(results, key=lambda r: r.relevance_score, reverse=True)

    def recall_timeline(
        self,
        all_memories: list[MemoryTrace],
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 20,
    ) -> list[RecallResult]:
        filtered = [
            m for m in all_memories if m.status not in (MemoryStatus.DECAYED,)
        ]
        if start:
            filtered = [m for m in filtered if m.created_at >= start]
        if end:
            filtered = [m for m in filtered if m.created_at <= end]
        filtered.sort(key=lambda m: m.created_at, reverse=True)
        return [
            RecallResult(
                memory=m,
                relevance_score=m.strength,
                recall_path=["timeline"],
                confidence=m.strength,
            )
            for m in filtered[:limit]
        ]

    
    # Metrics
    

    def recent_success_rate(self, window: int = 100) -> float:
        recent = self._history[-window:]
        if not recent:
            return 1.0
        return sum(1 for r in recent if r["result_count"] > 0) / len(recent)

    
    # Internal: filtering and scoring
    

    def _filter(
        self, query: RecallQuery, memories: list[MemoryTrace]
    ) -> list[MemoryTrace]:
        result: list[MemoryTrace] = []
        for m in memories:
            if m.status == MemoryStatus.DECAYED:
                continue
            if not query.include_archived and m.status == MemoryStatus.ARCHIVED:
                continue
            if m.strength < query.min_strength:
                continue
            if query.memory_types and m.memory_type not in query.memory_types:
                continue
            if query.time_range:
                lo, hi = query.time_range
                if not (lo <= m.created_at <= hi):
                    continue
            result.append(m)
        return result

    def _score(
        self, query: RecallQuery, candidates: list[MemoryTrace]
    ) -> list[RecallResult]:
        results: list[RecallResult] = []
        query_tags = {t.lower() for t in query.tags}
        query_words = set(query.query_text.lower().split()) if query.query_text else set()

        for m in candidates:
            score = 0.0
            path: list[str] = []

            # Tag overlap  (weight 0.40)
            mem_tags = {t.lower() for t in m.tags}
            if query_tags and mem_tags:
                overlap = len(query_tags & mem_tags) / max(len(query_tags), 1)
                score += overlap * 0.40
                if overlap > 0:
                    path.append("tag_match")

            # Content keyword match  (weight 0.30)
            if query_words:
                content_text = " ".join(str(v) for v in m.content.values()).lower()
                hits = sum(1 for w in query_words if w in content_text)
                text_score = hits / len(query_words)
                score += text_score * 0.30
                if text_score > 0:
                    path.append("content_match")

            # Context match  (weight 0.20)
            if query.context:
                matched = sum(
                    1 for k, v in query.context.items() if m.context.get(k) == v
                )
                ctx_score = matched / len(query.context)
                score += ctx_score * 0.20
                if ctx_score > 0:
                    path.append("context_match")

            # Recency / strength / access are tie-breakers among memories
            # that already matched something: not a standalone signal of
            # relevance. Without this gate, every candidate got a small
            # baseline score (age, strength, access count are on every
            # trace) and cleared the score>0 inclusion bar regardless of
            # whether it matched the query at all.
            has_criteria = bool(query_tags or query_words or query.context)
            if not has_criteria or path:
                age_days = (datetime.now(timezone.utc).replace(tzinfo=None) - m.created_at).total_seconds() / 86400.0
                recency = max(0.0, 1.0 - age_days / 365.0)
                score += recency * 0.05
                score += m.strength * 0.03
                score += min(m.access_count * 0.005, 0.02)

            # Emit even if score==0 when no filter criteria were given
            if score > 0 or not has_criteria:
                results.append(
                    RecallResult(
                        memory=m,
                        relevance_score=min(score, 1.0),
                        recall_path=path,
                        confidence=m.strength,
                    )
                )
        return results

    def _record(self, query: RecallQuery, results: list[RecallResult]) -> None:
        self._history.append(
            {
                "timestamp": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
                "query": query.query_text,
                "result_count": len(results),
                "requester": query.requester,
            }
        )
        if len(self._history) > 1000:
            self._history = self._history[-1000:]
