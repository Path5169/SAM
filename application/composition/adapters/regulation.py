"""Adapter: RegulationCore (modulation of other components' behaviour)."""
from __future__ import annotations

from component_registry.metadata.identity import ComponentCategory

from ._base import BaseComponentAdapter


class RegulationAdapter(BaseComponentAdapter):
    CATEGORY = ComponentCategory.REGULATORY
    SUMMARY = "Signal/mode regulation that tunes focus, caution and pacing."
    CAPABILITIES = ("modulation", "mode_management", "triggers", "equilibrium")
    INIT_HOOKS = ("initialize",)
    ACTIVATE_HOOKS = ("activate",)
    SLEEP_HOOKS = ("suspend",)
    RECOVER_HOOKS = ("resume",)
    SHUTDOWN_HOOKS = ("shutdown",)

    def probe(self):
        return self.state_report(getattr(self.instance, "lifecycle_state", None))
