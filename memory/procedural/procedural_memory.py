from __future__ import annotations

from typing import Any, TYPE_CHECKING

from ..core.models import ProceduralTrace, SalienceLevel

if TYPE_CHECKING:
    from ..storage.persistence import TracePersistence


class ProceduralMemory:
    """
    Stores skills and procedures SAM knows how to perform.

    Skills are remembered here. The Actuation executes them.
    This store answers "how do I do X?": not "should I do X?"

    Tracks execution history per skill: success rate is updated via
    exponential moving average on every recorded execution.

    Persistence is opt-in: pass `persistence=` to get write-through SQLite
    durability. Omitting it (the default) preserves the original pure
    in-process behaviour used by the existing test suite.
    """

    def __init__(self, persistence: "TracePersistence | None" = None) -> None:
        self._traces: dict[str, ProceduralTrace] = {}
        self._skill_index: dict[str, str] = {}     # skill_name.lower() → trace_id
        self._domain_index: dict[str, set[str]] = {}
        self._persistence = persistence
        if persistence is not None:
            for trace in persistence.load_all("procedural"):
                self.store(trace)

    
    # Core store operations
    

    def store(self, trace: ProceduralTrace) -> str:
        self._traces[trace.id] = trace
        if trace.skill_name:
            self._skill_index[trace.skill_name.lower()] = trace.id
        if trace.domain:
            self._domain_index.setdefault(trace.domain.lower(), set()).add(trace.id)
        if self._persistence is not None:
            self._persistence.save(trace)
        return trace.id

    def retrieve(self, memory_id: str) -> ProceduralTrace | None:
        trace = self._traces.get(memory_id)
        if trace:
            trace.touch()
        return trace

    def retrieve_by_skill(self, skill_name: str) -> ProceduralTrace | None:
        trace_id = self._skill_index.get(skill_name.lower())
        return self.retrieve(trace_id) if trace_id else None

    def update(self, trace: ProceduralTrace) -> None:
        if trace.id not in self._traces:
            return
        self._remove_indexes_by_id(trace.id)
        self._traces[trace.id] = trace
        if trace.skill_name:
            self._skill_index[trace.skill_name.lower()] = trace.id
        if trace.domain:
            self._domain_index.setdefault(trace.domain.lower(), set()).add(trace.id)
        if self._persistence is not None:
            self._persistence.save(trace)

    def delete(self, memory_id: str) -> bool:
        trace = self._traces.pop(memory_id, None)
        if trace:
            self._remove_indexes_by_id(memory_id)
            if self._persistence is not None:
                self._persistence.delete(memory_id)
            return True
        return False

    def _remove_indexes_by_id(self, trace_id: str) -> None:
        """Purge every index entry pointing at this id, keyed on id rather
        than the trace's current field values: a caller mutating a
        retrieved trace in place before calling update() would otherwise
        leave the real old skill_name/domain entry stuck forever (the same
        aliasing bug fixed in SemanticMemory)."""
        stale_skills = [s for s, tid in self._skill_index.items() if tid == trace_id]
        for skill in stale_skills:
            self._skill_index.pop(skill, None)
        for ids in self._domain_index.values():
            ids.discard(trace_id)

    def flush_all(self) -> None:
        """Re-persist every currently-held trace. Safety net for in-place
        mutations (e.g. record_execution's success-rate EMA) that don't
        route through update(). Called on graceful shutdown."""
        if self._persistence is not None:
            for trace in self._traces.values():
                self._persistence.save(trace)

    def all_ids(self) -> list[str]:
        return list(self._traces.keys())

    def all_traces(self) -> list[ProceduralTrace]:
        return list(self._traces.values())

    def count(self) -> int:
        return len(self._traces)

    
    # High-level encoding
    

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
        trace = ProceduralTrace(
            skill_name=skill_name,
            steps=steps,
            preconditions=preconditions or {},
            postconditions=postconditions or {},
            domain=domain,
            tags=tags if tags is not None else {skill_name},
            source=source,
            content={"skill_name": skill_name, "step_count": len(steps)},
            salience=SalienceLevel.NORMAL,
        )
        self.store(trace)
        return trace

    def record_execution(self, skill_name: str, success: bool) -> bool:
        trace_id = self._skill_index.get(skill_name.lower())
        if not trace_id:
            return False
        trace = self._traces[trace_id]
        trace.record_execution(success)
        if self._persistence is not None:
            self._persistence.save(trace)
        return True

    
    # Queries
    

    def query_by_domain(self, domain: str) -> list[ProceduralTrace]:
        ids = self._domain_index.get(domain.lower(), set())
        return [self._traces[i] for i in ids if i in self._traces]

    def query_by_tag(self, tag: str) -> list[ProceduralTrace]:
        tag_lower = tag.lower()
        return [t for t in self._traces.values() if tag_lower in {x.lower() for x in t.tags}]

    def known_skills(self) -> list[str]:
        return list(self._skill_index.keys())

    def skills_by_success_rate(self, min_rate: float = 0.0) -> list[ProceduralTrace]:
        eligible = [t for t in self._traces.values() if t.success_rate >= min_rate]
        return sorted(eligible, key=lambda t: t.success_rate, reverse=True)
