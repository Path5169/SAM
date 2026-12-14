from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class MemoryEventType(Enum):
    MEMORY_STORED = "memory_stored"
    MEMORY_RETRIEVED = "memory_retrieved"
    MEMORY_CONSOLIDATED = "memory_consolidated"
    MEMORY_FORGOTTEN = "memory_forgotten"
    MEMORY_ARCHIVED = "memory_archived"
    ASSOCIATION_CREATED = "association_created"
    CONSOLIDATION_COMPLETED = "consolidation_completed"
    FORGETTING_COMPLETED = "forgetting_completed"
    HEALTH_ALERT = "health_alert"
    SLEEP_CONSOLIDATION_REQUESTED = "sleep_consolidation_requested"
    WORKING_MEMORY_OVERFLOW = "working_memory_overflow"
    LIFECYCLE_CHANGED = "lifecycle_changed"


@dataclass
class MemoryEvent:
    event_type: MemoryEventType
    payload: dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=(lambda: datetime.now(timezone.utc).replace(tzinfo=None)))
    source: str = "memory"

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_type": self.event_type.value,
            "payload": self.payload,
            "timestamp": self.timestamp.isoformat(),
            "source": self.source,
        }
