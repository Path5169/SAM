from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from enum import Enum


class SenseType(Enum):
    VISION = "vision"
    AUDITORY = "auditory"
    SYSTEM_AWARENESS = "system_awareness"
    INPUT_AWARENESS = "input_awareness"
    UNKNOWN = "unknown"


class ReflexPriority(Enum):
    NONE = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


@dataclass(frozen=True)
class PerceptionEvent:
    """
    The structured output of the Perception.

    A PerceptionEvent carries what was perceived: not what it means.
    Meaning is assigned by the Brain.
    """

    event_id: str
    sense_type: SenseType
    signal_type: str
    payload: dict
    timestamp: float
    source_module: str
    reflex_priority: ReflexPriority
    metadata: dict

    @classmethod
    def create(
        cls,
        sense_type: SenseType,
        signal_type: str,
        payload: dict,
        source_module: str,
        reflex_priority: ReflexPriority = ReflexPriority.NONE,
        metadata: dict | None = None,
    ) -> PerceptionEvent:
        return cls(
            event_id=str(uuid.uuid4()),
            sense_type=sense_type,
            signal_type=signal_type,
            payload=payload,
            timestamp=time.monotonic(),
            source_module=source_module,
            reflex_priority=reflex_priority,
            metadata=metadata or {},
        )

    @property
    def is_reflex_candidate(self) -> bool:
        return self.reflex_priority != ReflexPriority.NONE
