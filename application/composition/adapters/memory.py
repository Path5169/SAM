"""Adapter: MemoryCore (episodic / semantic / procedural memory)."""
from __future__ import annotations

from component_registry.metadata.identity import ComponentCategory

from ._base import BaseComponentAdapter


class MemorySystemAdapter(BaseComponentAdapter):
    CATEGORY = ComponentCategory.COGNITIVE
    SUMMARY = "Durable episodic, semantic and procedural memory."
    CAPABILITIES = ("episodic", "semantic", "procedural", "consolidation", "retrieval")
    INIT_HOOKS = ("initialize",)
    SLEEP_HOOKS = ("suspend",)
    RECOVER_HOOKS = ("resume",)
    SHUTDOWN_HOOKS = ("shutdown",)

    def probe(self):
        return self.state_report(bool(getattr(self.instance, "is_active", False)))
