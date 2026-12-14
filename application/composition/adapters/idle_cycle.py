"""Adapter: IdleCycleCore (sleep / recovery / consolidation coordinator)."""
from __future__ import annotations

from component_registry.contracts.health import HealthReport
from component_registry.metadata.identity import ComponentCategory

from ._base import BaseComponentAdapter, state_to_status


class IdleCycleAdapter(BaseComponentAdapter):
    CATEGORY = ComponentCategory.REGULATORY
    SUMMARY = "Coordinates recovery, maintenance and consolidation while idle."
    CAPABILITIES = ("sleep_cycles", "recovery_planning", "consolidation", "wake_coordination")
    INIT_HOOKS = ("on_initialize",)
    ACTIVATE_HOOKS = ("on_activate",)
    SLEEP_HOOKS = ("on_suspend",)
    RECOVER_HOOKS = ("on_resume",)
    SHUTDOWN_HOOKS = ("on_shutdown",)

    def probe(self):
        phase = getattr(getattr(self.instance, "_lifecycle", None), "phase", None)
        status, detail = state_to_status(phase)
        sleep_state = getattr(getattr(self.instance, "current_state", None), "name", "unknown")
        return HealthReport(status, f"{detail}; sleep_state={sleep_state}")
