from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from .models import (
    Association,
    ConsolidationReport,
    ForgettingReport,
    MemoryHealthReport,
    MemoryTrace,
    RecallQuery,
    RecallResult,
    RelationType,
)


@runtime_checkable
class MemoryStore(Protocol):
    """Contract any memory store must satisfy."""

    def store(self, trace: MemoryTrace) -> str: ...
    def retrieve(self, memory_id: str) -> MemoryTrace | None: ...
    def update(self, trace: MemoryTrace) -> None: ...
    def delete(self, memory_id: str) -> bool: ...
    def all_ids(self) -> list[str]: ...
    def count(self) -> int: ...


@runtime_checkable
class RecallInterface(Protocol):
    def recall(self, query: RecallQuery, all_memories: list[MemoryTrace]) -> list[RecallResult]: ...


@runtime_checkable
class AssociationInterface(Protocol):
    def associate(
        self, source_id: str, target_id: str, relation: RelationType, strength: float
    ) -> Association: ...

    def get_associations(self, memory_id: str) -> list[Association]: ...
    def find_similar(self, memory: MemoryTrace, all_memories: list[MemoryTrace], limit: int) -> list[str]: ...
    def traverse(self, start_id: str, depth: int, min_strength: float) -> list[str]: ...


@runtime_checkable
class ConsolidationInterface(Protocol):
    def consolidate(self, memories: list[MemoryTrace]) -> ConsolidationReport: ...
    def sleep_consolidation(self, memories: list[MemoryTrace], depth: float) -> ConsolidationReport: ...


@runtime_checkable
class ForgettingInterface(Protocol):
    def apply_forgetting(self, memories: list[MemoryTrace], elapsed_days: float) -> ForgettingReport: ...


@runtime_checkable
class HealthMonitorInterface(Protocol):
    def snapshot(
        self,
        all_memories: list[MemoryTrace],
        working_memory_usage: float,
        association_density: float,
        consolidation_backlog: int,
    ) -> MemoryHealthReport: ...


@runtime_checkable
class EventBusListener(Protocol):
    """Implemented by systems that receive memory events."""

    def on_memory_event(self, event: Any) -> None: ...
