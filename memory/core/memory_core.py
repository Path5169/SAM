from __future__ import annotations

from datetime import datetime
from typing import Any

from .events import MemoryEvent, MemoryEventType
from .models import (
    ConsolidationReport,
    EpisodicTrace,
    ForgettingReport,
    MemoryHealthReport,
    MemoryTrace,
    ProceduralTrace,
    RecallQuery,
    RecallResult,
    RelationType,
    SalienceLevel,
    SemanticTrace,
    WorkingMemorySlot,
)
from ..engines.association_engine import AssociationEngine
from ..engines.consolidation_engine import ConsolidationEngine
from ..engines.forgetting_engine import ForgettingEngine
from ..engines.recall_engine import RecallEngine
from ..episodic.episodic_memory import EpisodicMemory
from ..health.diagnostics import MemoryDiagnostics
from ..health.health_monitor import HealthMonitor
from ..indexing.memory_index import MemoryIndex
from ..lifecycle.lifecycle import LifecycleState, MemoryLifecycle
from ..procedural.procedural_memory import ProceduralMemory
from ..semantic.semantic_memory import SemanticMemory
from ..working.working_memory import WorkingMemory


class MemoryCore:
    """
    Central coordinator of SAM's Memory System.

    Single interface for all memory operations. Delegates to specialised
    subsystems; does not duplicate their logic.

    Does not think. Does not plan.
    Remembers, retrieves, consolidates, forgets.

    Integration points
    ------------------
    Brain        → recall(), remember_experience(), learn(), learn_skill()
    Reward → reinforce(memory_id, signal)
    Incident Signals   → pain_encode(memory_id, signal)
    Idle Cycle  → sleep_consolidation(depth)
    Lymphatic     → apply_forgetting(), apply_retention_policy()
    Self Model    → remember_experience(source="self_model", ...)
    Actuation   → learn_skill(), record_skill_execution()
    Perception→ remember_experience(source="sensory", ...)
    Event Bus→ subscribe(listener) to receive MemoryEvents
    HealthSupervisor         → initialize(), suspend(), resume(), shutdown()
    """

    def __init__(self, db_path: str | None = None) -> None:
        persistence = None
        if db_path is not None:
            from ..storage.persistence import TracePersistence
            persistence = TracePersistence(db_path)
        self._persistence = persistence

        self._episodic = EpisodicMemory(persistence=persistence)
        self._semantic = SemanticMemory(persistence=persistence)
        self._procedural = ProceduralMemory(persistence=persistence)
        self._working = WorkingMemory()
        self._associations = AssociationEngine()
        self._consolidation = ConsolidationEngine(self._associations)
        self._recall_engine = RecallEngine(self._associations)
        self._forgetting = ForgettingEngine()
        self._index = MemoryIndex()
        self._monitor = HealthMonitor()
        self._diagnostics = MemoryDiagnostics()
        self._lifecycle = MemoryLifecycle()
        self._closed = False
        self._subscribers: list[Any] = []
        self._setup_lifecycle_hooks()

        # Traces loaded from disk still need to land in the in-process
        # index and association graph: those two don't persist themselves,
        # they're rebuilt from whatever the three stores hand back.
        if persistence is not None:
            for trace in self._all_memories():
                self._index.index(trace)

    
    # Lifecycle  (HealthSupervisor governs; MemoryCore participates)
    

    def initialize(self) -> None:
        self._lifecycle.initialize()
        self._emit(MemoryEvent(MemoryEventType.LIFECYCLE_CHANGED, {"state": "active"}))

    def suspend(self) -> None:
        self._lifecycle.suspend()
        self._flush_stores()
        self._working.clear()
        self._emit(MemoryEvent(MemoryEventType.LIFECYCLE_CHANGED, {"state": "suspended"}))

    def resume(self) -> None:
        self._lifecycle.resume()
        self._emit(MemoryEvent(MemoryEventType.LIFECYCLE_CHANGED, {"state": "active"}))

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._consolidation.consolidate(self._all_memories())
        self._flush_stores()
        self._lifecycle.shutdown()
        if self._persistence is not None:
            self._persistence.close()
        self._emit(MemoryEvent(MemoryEventType.LIFECYCLE_CHANGED, {"state": "shutdown"}))

    def close(self) -> None:
        self.shutdown()

    def __enter__(self) -> MemoryCore:
        return self

    def __exit__(self, *args) -> None:
        self.shutdown()

    def _flush_stores(self) -> None:
        """Re-persist every trace currently held in memory. Catches
        in-place field mutations (decay, reinforcement, access counts)
        that individual methods don't push to disk immediately."""
        if self._persistence is None or getattr(self._persistence, "_conn", None) is None:
            return
        self._episodic.flush_all()
        self._semantic.flush_all()
        self._procedural.flush_all()

    @property
    def is_active(self) -> bool:
        return self._lifecycle.is_active()

    
    # Episodic memory
    

    def remember_experience(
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
        trace = self._episodic.record_experience(
            content=content,
            participants=participants,
            outcome=outcome,
            emotional_valence=emotional_valence,
            location=location,
            salience=salience,
            tags=tags,
            context=context,
            source=source,
            reward_signal=reward_signal,
            pain_signal=pain_signal,
        )
        if pain_signal > 0:
            self._consolidation.pain_encode(trace, pain_signal)
        if reward_signal > 0:
            self._consolidation.reinforce(trace, reward_signal)
        self._index.index(trace)
        self._auto_associate(trace)
        self._emit(MemoryEvent(MemoryEventType.MEMORY_STORED, {"id": trace.id, "type": "episodic"}))
        return trace

    def close_episode(self, memory_id: str, outcome: str = "") -> bool:
        return self._episodic.close_episode(memory_id, outcome)

    
    # Semantic memory
    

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
        trace = self._semantic.learn(
            concept=concept,
            definition=definition,
            category=category,
            content=content,
            confidence=confidence,
            tags=tags,
            knowledge_relations=knowledge_relations,
            source=source,
        )
        self._index.index(trace)
        self._auto_associate(trace)
        self._emit(MemoryEvent(MemoryEventType.MEMORY_STORED, {"id": trace.id, "type": "semantic"}))
        return trace

    def relate_concepts(
        self, source_concept: str, target_concept: str, relation: str
    ) -> bool:
        return self._semantic.relate_concepts(source_concept, target_concept, relation)

    def evolve_confidence(self, concept: str, delta: float) -> bool:
        return self._semantic.evolve_confidence(concept, delta)

    
    # Procedural memory
    

    def learn_skill(
        self,
        skill_name: str,
        steps: list[dict[str, Any]],
        preconditions: dict[str, Any] | None = None,
        postconditions: dict[str, Any] | None = None,
        domain: str = "",
        tags: set[str] | None = None,
        source: str = "",
    ) -> ProceduralTrace:
        trace = self._procedural.learn_skill(
            skill_name=skill_name,
            steps=steps,
            preconditions=preconditions,
            postconditions=postconditions,
            domain=domain,
            tags=tags,
            source=source,
        )
        self._index.index(trace)
        self._emit(MemoryEvent(MemoryEventType.MEMORY_STORED, {"id": trace.id, "type": "procedural"}))
        return trace

    def record_skill_execution(self, skill_name: str, success: bool) -> bool:
        return self._procedural.record_execution(skill_name, success)

    
    # Working memory
    

    def push_to_working_memory(
        self,
        content: dict[str, Any],
        label: str = "",
        source_memory_id: str | None = None,
        priority: float = 1.0,
        ttl_seconds: int = 300,
    ) -> WorkingMemorySlot:
        slot = self._working.push(content, label, source_memory_id, priority, ttl_seconds)
        if self._working.usage >= 1.0:
            self._emit(MemoryEvent(MemoryEventType.WORKING_MEMORY_OVERFLOW, {}))
        return slot

    def get_working_memory(self) -> list[WorkingMemorySlot]:
        return self._working.get_all_active()

    def clear_working_memory(self) -> int:
        return self._working.clear()

    
    # Recall
    

    def recall(self, query: RecallQuery) -> list[RecallResult]:
        results = self._recall_engine.recall(query, self._all_memories())
        self._monitor.record_retrieval(len(results) > 0)
        self._emit(
            MemoryEvent(
                MemoryEventType.MEMORY_RETRIEVED,
                {"query": query.query_text, "result_count": len(results)},
            )
        )
        return results

    def recall_by_id(self, memory_id: str) -> MemoryTrace | None:
        return self._recall_engine.recall_by_id(memory_id, self._all_memories())

    def recall_associated(self, memory_id: str, depth: int = 2) -> list[RecallResult]:
        return self._recall_engine.recall_associated(memory_id, self._all_memories(), depth)

    def recall_timeline(
        self,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 20,
    ) -> list[RecallResult]:
        return self._recall_engine.recall_timeline(self._all_memories(), start, end, limit)

    
    # Association
    

    def associate(
        self,
        source_id: str,
        target_id: str,
        relation: RelationType = RelationType.RELATED_TO,
        strength: float = 1.0,
    ) -> None:
        self._associations.associate(source_id, target_id, relation, strength)
        self._emit(
            MemoryEvent(
                MemoryEventType.ASSOCIATION_CREATED,
                {"source": source_id, "target": target_id, "relation": relation.value},
            )
        )

    
    # Consolidation  (Idle Cycle calls sleep_consolidation)
    

    def consolidate(self) -> ConsolidationReport:
        report = self._consolidation.consolidate(self._all_memories())
        self._emit(
            MemoryEvent(MemoryEventType.CONSOLIDATION_COMPLETED, {"report": str(report)})
        )
        return report

    def sleep_consolidation(self, depth: float = 1.5) -> ConsolidationReport:
        report = self._consolidation.sleep_consolidation(self._all_memories(), depth)
        self._emit(
            MemoryEvent(
                MemoryEventType.CONSOLIDATION_COMPLETED,
                {"report": str(report), "sleep": True},
            )
        )
        return report

    def reinforce(self, memory_id: str, reward_signal: float) -> bool:
        memory = self.recall_by_id(memory_id)
        if memory:
            self._consolidation.reinforce(memory, reward_signal)
            return True
        return False

    def pain_encode(self, memory_id: str, pain_signal: float) -> bool:
        memory = self.recall_by_id(memory_id)
        if memory:
            self._consolidation.pain_encode(memory, pain_signal)
            return True
        return False

    
    # Forgetting  (Maintenance coordinates cleanup)
    

    def apply_forgetting(self, elapsed_days: float = 1.0) -> ForgettingReport:
        report = self._forgetting.apply_forgetting(self._all_memories(), elapsed_days)
        self._emit(
            MemoryEvent(MemoryEventType.FORGETTING_COMPLETED, {"report": str(report)})
        )
        return report

    def apply_retention_policy(self, max_memories: int = 10_000) -> ForgettingReport:
        return self._forgetting.apply_retention_policy(self._all_memories(), max_memories)

    
    # Health & Diagnostics
    

    def health_snapshot(self) -> MemoryHealthReport:
        all_memories = self._all_memories()
        density = self._associations.density(len(all_memories))
        backlog = self._consolidation.consolidation_backlog(all_memories)
        report = self._monitor.snapshot(
            all_memories=all_memories,
            working_memory_usage=self._working.usage,
            association_density=density,
            consolidation_backlog=backlog,
        )
        alerts = self._monitor.health_alerts(report)
        if alerts:
            self._emit(MemoryEvent(MemoryEventType.HEALTH_ALERT, {"alerts": alerts}))
        return report

    def diagnostics(self) -> dict[str, Any]:
        all_memories = self._all_memories()
        return {
            "statistics": self._diagnostics.memory_statistics(all_memories),
            "consolidation": self._diagnostics.consolidation_summary(
                self._consolidation.last_reports(20)
            ),
            "forgetting": self._diagnostics.forgetting_summary(
                self._forgetting.last_reports(20)
            ),
            "health_trend": self._diagnostics.health_trend(
                self._monitor.recent_snapshots(10)
            ),
            "access_hotspots": self._diagnostics.access_hotspots(all_memories, top_n=5),
            "working_memory": {
                "slots": len(self._working.get_all_active()),
                "capacity": self._working.capacity,
                "usage": round(self._working.usage, 3),
            },
            "associations": {
                "total": self._associations.association_count(),
                "density": round(self._associations.density(len(all_memories)), 4),
            },
            "known_skills": self._procedural.known_skills(),
            "known_concepts": self._semantic.known_concepts(),
            "lifecycle_state": self._lifecycle.state.value,
        }

    def relationship_map(self, memory_id: str) -> dict[str, Any]:
        all_assocs = list(self._associations._associations.values())
        return self._diagnostics.relationship_map(memory_id, all_assocs)

    
    # Event system  (Event Bus subscribes)
    

    def subscribe(self, listener: Any) -> None:
        self._subscribers.append(listener)

    def unsubscribe(self, listener: Any) -> None:
        try:
            self._subscribers.remove(listener)
        except ValueError:
            pass

    
    # Direct store access  (for integration code that needs raw stores)
    

    @property
    def episodic(self) -> EpisodicMemory:
        return self._episodic

    @property
    def semantic(self) -> SemanticMemory:
        return self._semantic

    @property
    def procedural(self) -> ProceduralMemory:
        return self._procedural

    @property
    def index(self) -> MemoryIndex:
        return self._index

    
    # Internal
    

    def _all_memories(self) -> list[MemoryTrace]:
        return (
            self._episodic.all_traces()   # type: ignore[return-value]
            + self._semantic.all_traces()  # type: ignore[operator]
            + self._procedural.all_traces()
        )

    def _auto_associate(self, trace: MemoryTrace) -> None:
        similar_ids = self._associations.find_similar(
            trace, self._all_memories(), limit=3
        )
        for sim_id in similar_ids:
            self._associations.associate(
                trace.id, sim_id, RelationType.SIMILAR_TO, strength=0.4
            )

    def _emit(self, event: MemoryEvent) -> None:
        for listener in self._subscribers:
            try:
                if hasattr(listener, "on_memory_event"):
                    listener.on_memory_event(event)
            except Exception:
                pass

    def _setup_lifecycle_hooks(self) -> None:
        self._lifecycle.register_hook(
            LifecycleState.SUSPENDING,
            lambda: self._working.clear(),
        )
        self._lifecycle.register_hook(
            LifecycleState.SHUTTING_DOWN,
            lambda: self._consolidation.consolidate(self._all_memories()),
        )
