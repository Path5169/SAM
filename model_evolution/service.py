"""Runtime-facing read model and event seam for the Evolution Centre."""
from __future__ import annotations

from typing import Any
from .registry import EvolutionRegistry


class EvolutionService:
    def __init__(self, registry: EvolutionRegistry) -> None: self.registry = registry

    def snapshot(self) -> dict[str, Any]:
        return self.registry.dashboard_snapshot()

    async def publish(self, router: Any, event_type: str, payload: dict[str, Any]) -> None:
        """Use the existing Runtime EventRouter; never creates an event bus."""
        from runtime.models.events import RuntimeEvent, RuntimeEventKind
        await router.publish(RuntimeEvent(kind=RuntimeEventKind.NOTICE, session_id=None,
                                          source="model_evolution", payload={"event_type": event_type, **payload}))
