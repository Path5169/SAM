"""Adapter: ResourceBusCore (typed resource transport between components)."""
from __future__ import annotations

from component_registry.metadata.identity import ComponentCategory

from ._base import BaseComponentAdapter


class ResourceBusAdapter(BaseComponentAdapter):
    CATEGORY = ComponentCategory.METABOLIC
    SUMMARY = "Prioritised, schema-typed delivery of resources between components."
    CAPABILITIES = ("resource_delivery", "prioritisation", "congestion_control", "delivery_tracking")
    INIT_HOOKS = ("initialize",)          # UNINITIALIZED -> ACTIVE
    SLEEP_HOOKS = ("suspend",)
    RECOVER_HOOKS = ("resume",)
    SHUTDOWN_HOOKS = ("shutdown",)

    def probe(self):
        return self.state_report(getattr(self.instance, "lifecycle_state", None))
