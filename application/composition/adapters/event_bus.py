"""Adapter: EventBus (core/event_bus). Async lifecycle, run on the persistent loop."""
from __future__ import annotations

from component_registry.metadata.identity import ComponentCategory

from ._base import BaseComponentAdapter


class EventBusAdapter(BaseComponentAdapter):
    CATEGORY = ComponentCategory.CENTRAL
    SUMMARY = "Priority-ordered publish/subscribe transport between all components."
    CAPABILITIES = ("publish", "subscribe", "request_reply", "interrupts", "diagnostics")
    ACTIVATE_HOOKS = ("activate",)
    SLEEP_HOOKS = ("suspend",)
    RECOVER_HOOKS = ("resume",)
    SHUTDOWN_HOOKS = ("shutdown",)

    def probe(self):
        return self.state_report(getattr(self.instance, "state", None))
