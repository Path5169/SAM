"""Adapter: IOGatewayCore (runtime/io_gateway). Async hooks spawn background loops,
so they run on the persistent adapter loop."""
from __future__ import annotations

from component_registry.metadata.identity import ComponentCategory

from ._base import BaseComponentAdapter


class IOGatewayAdapter(BaseComponentAdapter):
    CATEGORY = ComponentCategory.METABOLIC
    SUMMARY = "Intake and output gateway for external exchanges."
    CAPABILITIES = ("intake", "output", "recovery", "throttling")
    INIT_HOOKS = ("on_initialize",)
    ACTIVATE_HOOKS = ("on_activate",)
    SLEEP_HOOKS = ("on_suspend",)
    RECOVER_HOOKS = ("on_resume",)
    SHUTDOWN_HOOKS = ("on_shutdown",)

    def probe(self):
        phase = self.instance.current_phase() if hasattr(self.instance, "current_phase") else None
        return self.state_report(phase)
