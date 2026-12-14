from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta

from ..core.models import MemoryStatus, MemoryTrace, MemoryType


class MemoryIndex:
    """
    Fast retrieval layer over all memory stores.

    Maintains five secondary indexes without owning any memory data:
      - by_type    : MemoryType  → set[id]
      - by_tag     : tag string  → set[id]
      - by_status  : MemoryStatus → set[id]
      - by_source  : source str  → set[id]
      - by_day     : "YYYY-MM-DD" → set[id]

    Stores hold data. The index enables O(1) or O(k) lookups where k is
    result set size, without scanning all memories.

    Always call index() when a trace is stored.
    Always call reindex() when a trace's tags, status, or source change.
    Always call remove() when a trace is deleted.
    """

    def __init__(self) -> None:
        self._by_type: defaultdict[MemoryType, set[str]] = defaultdict(set)
        self._by_tag: defaultdict[str, set[str]] = defaultdict(set)
        self._by_status: defaultdict[MemoryStatus, set[str]] = defaultdict(set)
        self._by_source: defaultdict[str, set[str]] = defaultdict(set)
        self._by_day: defaultdict[str, set[str]] = defaultdict(set)
        self._all_ids: set[str] = set()

    
    # Index operations
    

    def index(self, trace: MemoryTrace) -> None:
        mid = trace.id
        self._all_ids.add(mid)
        self._by_type[trace.memory_type].add(mid)
        self._by_status[trace.status].add(mid)
        for tag in trace.tags:
            self._by_tag[tag.lower()].add(mid)
        if trace.source:
            self._by_source[trace.source].add(mid)
        self._by_day[trace.created_at.strftime("%Y-%m-%d")].add(mid)

    def reindex(self, trace: MemoryTrace) -> None:
        self.remove(trace.id)
        self.index(trace)

    def remove(self, memory_id: str) -> None:
        self._all_ids.discard(memory_id)
        for s in self._by_type.values():
            s.discard(memory_id)
        for s in self._by_tag.values():
            s.discard(memory_id)
        for s in self._by_status.values():
            s.discard(memory_id)
        for s in self._by_source.values():
            s.discard(memory_id)
        for s in self._by_day.values():
            s.discard(memory_id)

    def update_status(
        self, memory_id: str, old_status: MemoryStatus, new_status: MemoryStatus
    ) -> None:
        self._by_status[old_status].discard(memory_id)
        self._by_status[new_status].add(memory_id)

    
    # Lookups
    

    def by_type(self, memory_type: MemoryType) -> set[str]:
        return self._by_type.get(memory_type, set()).copy()

    def by_tag(self, tag: str) -> set[str]:
        return self._by_tag.get(tag.lower(), set()).copy()

    def by_tags(self, tags: set[str], require_all: bool = False) -> set[str]:
        """
        require_all=True  → intersection (AND)
        require_all=False → union       (OR)
        """
        if not tags:
            return self._all_ids.copy()
        sets = [self._by_tag.get(t.lower(), set()) for t in tags]
        if require_all:
            result: set[str] = sets[0].copy()
            for s in sets[1:]:
                result &= s
            return result
        result = set()
        for s in sets:
            result |= s
        return result

    def by_status(self, status: MemoryStatus) -> set[str]:
        return self._by_status.get(status, set()).copy()

    def by_source(self, source: str) -> set[str]:
        return self._by_source.get(source, set()).copy()

    def by_date(self, date: datetime) -> set[str]:
        return self._by_day.get(date.strftime("%Y-%m-%d"), set()).copy()

    def by_date_range(self, start: datetime, end: datetime) -> set[str]:
        result: set[str] = set()
        current = start.replace(hour=0, minute=0, second=0, microsecond=0)
        while current <= end:
            result |= self.by_date(current)
            current += timedelta(days=1)
        return result

    def all_ids(self) -> set[str]:
        return self._all_ids.copy()

    
    # Statistics
    

    def total_count(self) -> int:
        return len(self._all_ids)

    def type_counts(self) -> dict[str, int]:
        return {mt.value: len(ids) for mt, ids in self._by_type.items()}

    def status_counts(self) -> dict[str, int]:
        return {s.value: len(ids) for s, ids in self._by_status.items()}

    def top_tags(self, n: int = 20) -> list[tuple[str, int]]:
        counts = [(tag, len(ids)) for tag, ids in self._by_tag.items()]
        return sorted(counts, key=lambda x: -x[1])[:n]
