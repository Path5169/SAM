"""Adapter: Brain. ``activate()`` creates the bus task, so it runs on the persistent loop."""
from __future__ import annotations

from component_registry.metadata.identity import ComponentCategory

from ._base import BaseComponentAdapter


class BrainAdapter(BaseComponentAdapter):
    CATEGORY = ComponentCategory.CENTRAL
    SUMMARY = "Perception, planning, reasoning and response for every request."
    CAPABILITIES = ("think", "perceive", "planning", "reasoning", "memory_access")
    ACTIVATE_HOOKS = ("activate",)
    RECOVER_HOOKS = ("activate",)         # Brain has no partial suspend; activate is idempotent
    SHUTDOWN_HOOKS = ("deactivate",)

    def probe(self):
        return self.state_report(bool(self.instance.is_active()))
