"""Adapter: IngestionPipeline (knowledge/ingestion)."""
from __future__ import annotations

from component_registry.metadata.identity import ComponentCategory

from ._base import BaseComponentAdapter


class IngestionAdapter(BaseComponentAdapter):
    CATEGORY = ComponentCategory.METABOLIC
    SUMMARY = "Turns raw intake into structured knowledge packages for the Brain."
    CAPABILITIES = ("intake", "chunking", "knowledge_packages", "waste_tracking")
    INIT_HOOKS = ("initialize",)
    ACTIVATE_HOOKS = ("activate",)
    SLEEP_HOOKS = ("suspend",)
    RECOVER_HOOKS = ("resume",)
    SHUTDOWN_HOOKS = ("shutdown",)

    def probe(self):
        lifecycle = getattr(self.instance, "_lifecycle", None)
        return self.state_report(getattr(lifecycle, "state", None)) if lifecycle is not None else None
