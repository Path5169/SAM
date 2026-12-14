from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from ..core.models import WorkingMemorySlot


class WorkingMemory:
    """
    Temporary active memory used during reasoning.

    Provides a bounded workspace for the Brain during active cognition.
    Based on Miller's Law: capacity defaults to 7 slots (±2).

    Slots expire by TTL. When capacity is reached, the lowest-priority
    active slot is evicted. The Brain owns how this space is used;
    the Memory System only provides and manages it.
    """

    DEFAULT_CAPACITY = 7
    DEFAULT_TTL_SECONDS = 300

    def __init__(self, capacity: int = DEFAULT_CAPACITY) -> None:
        self._capacity = capacity
        self._slots: dict[str, WorkingMemorySlot] = {}

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def usage(self) -> float:
        active = len(self._active_slots())
        return active / self._capacity if self._capacity > 0 else 0.0

    @property
    def is_full(self) -> bool:
        return len(self._active_slots()) >= self._capacity

    
    # Slot management
    

    def push(
        self,
        content: dict[str, Any],
        label: str = "",
        source_memory_id: str | None = None,
        priority: float = 1.0,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
    ) -> WorkingMemorySlot:
        self._evict_expired()
        if len(self._active_slots()) >= self._capacity:
            self._evict_lowest_priority()
        slot = WorkingMemorySlot(
            content=content,
            label=label,
            source_memory_id=source_memory_id,
            priority=priority,
            expires_at=datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(seconds=ttl_seconds),
        )
        self._slots[slot.id] = slot
        return slot

    def get(self, slot_id: str) -> WorkingMemorySlot | None:
        slot = self._slots.get(slot_id)
        if slot and slot.is_expired():
            return None
        return slot

    def get_all_active(self) -> list[WorkingMemorySlot]:
        self._evict_expired()
        return self._active_slots()

    def find_by_label(self, label: str) -> WorkingMemorySlot | None:
        for slot in self._active_slots():
            if slot.label == label:
                return slot
        return None

    def update_priority(self, slot_id: str, priority: float) -> bool:
        slot = self._slots.get(slot_id)
        if slot and not slot.is_expired():
            slot.priority = priority
            return True
        return False

    def remove(self, slot_id: str) -> bool:
        return self._slots.pop(slot_id, None) is not None

    def clear(self) -> int:
        count = len(self._slots)
        self._slots.clear()
        return count

    
    # Internal helpers
    

    def _active_slots(self) -> list[WorkingMemorySlot]:
        return [s for s in self._slots.values() if not s.is_expired()]

    def _evict_expired(self) -> int:
        expired = [sid for sid, s in self._slots.items() if s.is_expired()]
        for sid in expired:
            del self._slots[sid]
        return len(expired)

    def _evict_lowest_priority(self) -> WorkingMemorySlot | None:
        active = self._active_slots()
        if not active:
            return None
        lowest = min(active, key=lambda s: s.priority)
        del self._slots[lowest.id]
        return lowest
