from __future__ import annotations

from collections import defaultdict

from ..core.models import Association, MemoryTrace, RelationType


class AssociationEngine:
    """
    Builds and maintains the web of typed relationships between memories.

    The graph is bidirectional: associations are stored once but queryable
    from either endpoint. Traversal uses BFS for contextual recall.

    Similarity scoring is tag-overlap + type-match + context-key-overlap,
    intentionally lightweight: no external dependencies.
    """

    def __init__(self) -> None:
        self._associations: dict[str, Association] = {}
        self._outgoing: defaultdict[str, list[str]] = defaultdict(list)
        self._incoming: defaultdict[str, list[str]] = defaultdict(list)

    
    # Association creation
    

    def associate(
        self,
        source_id: str,
        target_id: str,
        relation: RelationType = RelationType.RELATED_TO,
        strength: float = 1.0,
    ) -> Association:
        existing = self._find_existing(source_id, target_id, relation)
        if existing:
            existing.reinforce()
            return existing
        assoc = Association(
            source_id=source_id,
            target_id=target_id,
            relation=relation,
            strength=min(strength, 1.0),
        )
        self._associations[assoc.id] = assoc
        self._outgoing[source_id].append(assoc.id)
        self._incoming[target_id].append(assoc.id)
        return assoc

    
    # Association queries
    

    def get_associations(self, memory_id: str) -> list[Association]:
        out = [self._associations[aid] for aid in self._outgoing.get(memory_id, []) if aid in self._associations]
        inc = [self._associations[aid] for aid in self._incoming.get(memory_id, []) if aid in self._associations]
        return out + inc

    def get_outgoing(
        self, memory_id: str, relation: RelationType | None = None
    ) -> list[Association]:
        assocs = [
            self._associations[aid]
            for aid in self._outgoing.get(memory_id, [])
            if aid in self._associations
        ]
        if relation:
            assocs = [a for a in assocs if a.relation == relation]
        return assocs

    def get_incoming(
        self, memory_id: str, relation: RelationType | None = None
    ) -> list[Association]:
        assocs = [
            self._associations[aid]
            for aid in self._incoming.get(memory_id, [])
            if aid in self._associations
        ]
        if relation:
            assocs = [a for a in assocs if a.relation == relation]
        return assocs

    
    # Similarity and graph traversal
    

    def find_similar(
        self, memory: MemoryTrace, all_memories: list[MemoryTrace], limit: int = 5
    ) -> list[str]:
        scores: list[tuple[float, str]] = []
        for candidate in all_memories:
            if candidate.id == memory.id:
                continue
            score = self._similarity_score(memory, candidate)
            if score > 0.0:
                scores.append((score, candidate.id))
        scores.sort(reverse=True)
        return [mid for _, mid in scores[:limit]]

    def traverse(
        self, start_id: str, depth: int = 2, min_strength: float = 0.3
    ) -> list[str]:
        """BFS traversal of the association graph up to a given depth."""
        visited: set[str] = {start_id}
        frontier: list[str] = [start_id]
        result: list[str] = []

        for _ in range(depth):
            next_frontier: list[str] = []
            for node_id in frontier:
                for assoc in self.get_associations(node_id):
                    if assoc.strength < min_strength:
                        continue
                    neighbor = (
                        assoc.target_id if assoc.source_id == node_id else assoc.source_id
                    )
                    if neighbor not in visited:
                        visited.add(neighbor)
                        next_frontier.append(neighbor)
                        result.append(neighbor)
            frontier = next_frontier
            if not frontier:
                break

        return result

    
    # Maintenance
    

    def remove_memory(self, memory_id: str) -> int:
        """Remove all associations that involve the given memory."""
        to_delete: set[str] = set()
        to_delete.update(self._outgoing.pop(memory_id, []))
        to_delete.update(self._incoming.pop(memory_id, []))

        for aid in to_delete:
            assoc = self._associations.pop(aid, None)
            if not assoc:
                continue
            if assoc.source_id != memory_id:
                try:
                    self._outgoing[assoc.source_id].remove(aid)
                except ValueError:
                    pass
            if assoc.target_id != memory_id:
                try:
                    self._incoming[assoc.target_id].remove(aid)
                except ValueError:
                    pass

        return len(to_delete)

    def decay_weak_associations(self, threshold: float = 0.05) -> int:
        """Remove associations that have decayed below the threshold."""
        dead = [aid for aid, a in self._associations.items() if a.strength < threshold]
        for aid in dead:
            assoc = self._associations.pop(aid)
            try:
                self._outgoing[assoc.source_id].remove(aid)
            except ValueError:
                pass
            try:
                self._incoming[assoc.target_id].remove(aid)
            except ValueError:
                pass
        return len(dead)

    def association_count(self) -> int:
        return len(self._associations)

    def density(self, node_count: int) -> float:
        if node_count < 2:
            return 0.0
        max_possible = node_count * (node_count - 1)
        return len(self._associations) / max_possible

    
    # Internal helpers
    

    def _find_existing(
        self, source_id: str, target_id: str, relation: RelationType
    ) -> Association | None:
        for aid in self._outgoing.get(source_id, []):
            assoc = self._associations.get(aid)
            if assoc and assoc.target_id == target_id and assoc.relation == relation:
                return assoc
        return None

    def _similarity_score(self, a: MemoryTrace, b: MemoryTrace) -> float:
        score = 0.0

        if a.tags and b.tags:
            overlap = len(a.tags & b.tags)
            union = len(a.tags | b.tags)
            score += 0.5 * (overlap / union) if union > 0 else 0.0

        ctx_a = set(a.context.keys())
        ctx_b = set(b.context.keys())
        if ctx_a and ctx_b:
            overlap = len(ctx_a & ctx_b)
            union = len(ctx_a | ctx_b)
            score += 0.2 * (overlap / union) if union > 0 else 0.0

        if a.source and b.source and a.source == b.source:
            score += 0.1

        return score
