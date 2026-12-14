"""Cross-link reporting and lightweight integration shims."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class CrossLinkReport:
    """Tracks wired, deferred, and skipped cross-component connections."""

    wired: list[str] = field(default_factory=list)
    deferred: list[tuple[str, str]] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)

    def wire(self, description: str) -> None:
        self.wired.append(description)

    def defer(self, description: str, reason: str) -> None:
        self.deferred.append((description, reason))

    def skip(self, description: str, reason: str) -> None:
        self.skipped.append((description, reason))


class RewardAwarenessSinkForBrain:
    def __init__(self, brain: Any) -> None:
        self.brain = brain


class RewardSignalPropagatorForEventBus:
    def __init__(self, event_bus: Any) -> None:
        self.event_bus = event_bus


class _MemoryEventForwarder:
    """Adapter bridging MemoryCore.subscribe(listener.on_memory_event) to SimpleEventBus."""

    def __init__(self, event_bus: Any) -> None:
        self._event_bus = event_bus

    def on_memory_event(self, ev: Any) -> None:
        try:
            self._event_bus.publish(
                "memory",
                {
                    "type": str(getattr(ev, "event_type", "memory")),
                    "payload": getattr(ev, "payload", {}),
                },
            )
        except Exception:
            pass

    def __call__(self, ev: Any) -> None:
        self.on_memory_event(ev)


def attach_memory_to_event_bus(memory_core: Any, event_bus: Any) -> None:
    if memory_core is None or event_bus is None:
        return
    if hasattr(memory_core, "subscribe") and hasattr(event_bus, "publish"):
        memory_core.subscribe(_MemoryEventForwarder(event_bus))


class HandExecutionGateway:
    def __init__(self, registry: Any = None) -> None:
        self.registry = registry
