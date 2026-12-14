"""Internal cognitive bus channels and events."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Any, Callable


class Channel(str, Enum):
    PERCEPTION = "perception"
    ATTENTION = "attention"
    WORKING_MEM = "working_mem"
    EXECUTIVE = "executive"
    GOALS = "goals"
    ACTION = "action"
    FEEDBACK = "feedback"
    LEARNING = "learning"
    KNOWLEDGE = "knowledge"
    IDENTITY = "identity"


@dataclass
class CognitiveEvent:
    channel: Channel | str
    event_type: str
    payload: dict[str, Any] = field(default_factory=dict)
    priority: int = 5  # 1 = urgent, 10 = background
    timestamp: float = field(default_factory=time.time)


class CognitiveBus:
    """Simple in-process pub/sub bus for Brain internal regions."""

    def __init__(self) -> None:
        self._subs: dict[str, list[Callable[[CognitiveEvent], Any]]] = {}

    def subscribe(self, channel: Channel | str, handler: Callable[[CognitiveEvent], Any]) -> None:
        key = channel.value if isinstance(channel, Channel) else str(channel)
        self._subs.setdefault(key, []).append(handler)

    def emit(self, channel: Channel | str, event_type: str, payload: dict[str, Any] | None = None, priority: int = 5) -> None:
        key = channel.value if isinstance(channel, Channel) else str(channel)
        ev = CognitiveEvent(channel=key, event_type=event_type, payload=dict(payload or {}), priority=priority)
        for handler in list(self._subs.get(key, ())):
            try:
                handler(ev)
            except Exception:
                pass
