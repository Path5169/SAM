from __future__ import annotations

from collections import defaultdict
from typing import Any, TYPE_CHECKING

from ..core.models import SemanticTrace

if TYPE_CHECKING:
    from ..storage.persistence import TracePersistence


class SemanticMemory:
    """
    Stores SAM's structured knowledge: facts, concepts, definitions, and
    their relationships.

    Maintains three secondary indexes:
      - concept_index  : concept name → trace id (for O(1) lookup)
      - category_index : category   → set of trace ids
      - relation_graph : trace id   → { relation_name → [related_ids] }

    Knowledge evolves: confidence can be raised or lowered as SAM learns
    more. Concepts can be linked after the fact via relate_concepts().

    Persistence is opt-in: pass `persistence=` to get write-through SQLite
    durability. Omitting it (the default) preserves the original pure
    in-process behaviour used by the existing test suite.
    """

    def __init__(self, persistence: "TracePersistence | None" = None) -> None:
        self._traces: dict[str, SemanticTrace] = {}
        self._concept_index: dict[str, str] = {}
        self._category_index: defaultdict[str, set[str]] = defaultdict(set)
        self._relation_graph: defaultdict[str, defaultdict[str, list[str]]] = defaultdict(
            lambda: defaultdict(list)
        )
        self._persistence = persistence
        if persistence is not None:
            for trace in persistence.load_all("semantic"):
                self.store(trace)

    
    # Core store operations
    

    def store(self, trace: SemanticTrace) -> str:
        self._traces[trace.id] = trace
        self._build_indexes(trace)
        if self._persistence is not None:
            self._persistence.save(trace)
        return trace.id

    def retrieve(self, memory_id: str) -> SemanticTrace | None:
        trace = self._traces.get(memory_id)
        if trace:
            trace.touch()
        return trace

    def retrieve_by_concept(self, concept: str) -> SemanticTrace | None:
        trace_id = self._concept_index.get(concept.lower())
        return self.retrieve(trace_id) if trace_id else None

    def update(self, trace: SemanticTrace) -> None:
        if trace.id not in self._traces:
            return
        self._remove_indexes_by_id(trace.id)
        self._traces[trace.id] = trace
        self._build_indexes(trace)
        if self._persistence is not None:
            self._persistence.save(trace)

    def delete(self, memory_id: str) -> bool:
        trace = self._traces.pop(memory_id, None)
        if trace:
            self._remove_indexes_by_id(memory_id)
            self._relation_graph.pop(trace.id, None)
            if self._persistence is not None:
                self._persistence.delete(memory_id)
            return True
        return False

    def all_ids(self) -> list[str]:
        return list(self._traces.keys())

    def all_traces(self) -> list[SemanticTrace]:
        return list(self._traces.values())

    def count(self) -> int:
        return len(self._traces)

    
    # High-level encoding
    

    def learn(
        self,
        concept: str,
        definition: str = "",
        category: str = "",
        content: dict[str, Any] | None = None,
        confidence: float = 1.0,
        tags: set[str] | None = None,
        knowledge_relations: dict[str, list[str]] | None = None,
        source: str = "",
    ) -> SemanticTrace:
        default_tags: set[str] = {concept}
        if category:
            default_tags.add(category)
        trace = SemanticTrace(
            concept=concept,
            definition=definition,
            category=category,
            content=content or {"concept": concept, "definition": definition},
            confidence=confidence,
            tags=tags if tags is not None else default_tags,
            knowledge_relations=knowledge_relations or {},
            source=source,
        )
        self.store(trace)
        return trace

    def relate_concepts(self, source_concept: str, target_concept: str, relation: str) -> bool:
        source_id = self._concept_index.get(source_concept.lower())
        target_id = self._concept_index.get(target_concept.lower())
        if not source_id or not target_id:
            return False
        trace = self._traces[source_id]
        relations = trace.knowledge_relations.setdefault(relation, [])
        if target_id not in relations:
            relations.append(target_id)
        self._relation_graph[source_id][relation].append(target_id)
        if self._persistence is not None:
            self._persistence.save(trace)
        return True

    def evolve_confidence(self, concept: str, delta: float) -> bool:
        trace_id = self._concept_index.get(concept.lower())
        if not trace_id:
            return False
        trace = self._traces[trace_id]
        trace.confidence = max(0.0, min(1.0, trace.confidence + delta))
        if self._persistence is not None:
            self._persistence.save(trace)
        return True

    def flush_all(self) -> None:
        """Re-persist every currently-held trace. Safety net for in-place
        mutations (touch()) that don't route through store()/update().
        Called on graceful shutdown."""
        if self._persistence is not None:
            for trace in self._traces.values():
                self._persistence.save(trace)

    
    # Queries
    

    def query_by_category(self, category: str) -> list[SemanticTrace]:
        ids = self._category_index.get(category.lower(), set())
        return [self._traces[i] for i in ids if i in self._traces]

    def query_by_tag(self, tag: str) -> list[SemanticTrace]:
        tag_lower = tag.lower()
        return [t for t in self._traces.values() if tag_lower in {x.lower() for x in t.tags}]

    def get_related_concepts(
        self, concept: str, relation: str | None = None
    ) -> list[SemanticTrace]:
        trace_id = self._concept_index.get(concept.lower())
        if not trace_id:
            return []
        graph_node = self._relation_graph.get(trace_id, {})
        if relation:
            related_ids = graph_node.get(relation, [])
        else:
            related_ids = [rid for ids in graph_node.values() for rid in ids]
        return [self._traces[rid] for rid in related_ids if rid in self._traces]

    def known_concepts(self) -> list[str]:
        return list(self._concept_index.keys())

    
    # Index management
    

    def _build_indexes(self, trace: SemanticTrace) -> None:
        if trace.concept:
            self._concept_index[trace.concept.lower()] = trace.id
        if trace.category:
            self._category_index[trace.category.lower()].add(trace.id)
        for rel_type, related_ids in trace.knowledge_relations.items():
            self._relation_graph[trace.id][rel_type].extend(related_ids)

    def _remove_indexes_by_id(self, trace_id: str) -> None:
        """Purge every index entry pointing at this id.

        Deliberately keyed on id rather than the trace's current field
        values: callers commonly do `t = store.retrieve(id); t.category =
        "new"; store.update(t)`, which mutates the stored object in place
        before update() ever runs. Looking up "the old category" from the
        trace's current fields would read the already-changed value and
        silently leave the real old entry stuck in the index forever.
        """
        stale_concepts = [c for c, tid in self._concept_index.items() if tid == trace_id]
        for concept in stale_concepts:
            self._concept_index.pop(concept, None)
        for ids in self._category_index.values():
            ids.discard(trace_id)
