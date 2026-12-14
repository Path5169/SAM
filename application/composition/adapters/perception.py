"""Adapter: PerceptionCore (sensory modules)."""
from __future__ import annotations

from component_registry.contracts.health import HealthReport, HealthStatus
from component_registry.metadata.identity import ComponentCategory

from ._base import BaseComponentAdapter


class PerceptionSystemAdapter(BaseComponentAdapter):
    CATEGORY = ComponentCategory.SENSORY
    SUMMARY = "Hosts sensory modules and publishes perceptions."
    CAPABILITIES = ("sensory_modules", "perception_events", "reflex_triggers")
    INIT_HOOKS = ("initialize",)          # -> ACTIVE, starts enabled modules
    SLEEP_HOOKS = ("suspend",)
    RECOVER_HOOKS = ("resume",)
    SHUTDOWN_HOOKS = ("shutdown",)

    def probe(self):
        lifecycle = getattr(self.instance, "lifecycle", None)
        perceiving = bool(lifecycle.is_perceiving()) if lifecycle is not None else False
        return HealthReport(HealthStatus.HEALTHY if perceiving else HealthStatus.DEGRADED,
                            "perceiving" if perceiving else "not perceiving")
