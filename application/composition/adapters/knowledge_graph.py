"""Adapter: KnowledgeGraphService (application/composition/knowledge_graph)."""
from __future__ import annotations

from component_registry.contracts.health import HealthReport, HealthStatus
from component_registry.metadata.identity import ComponentCategory

from ._base import BaseComponentAdapter


class KnowledgeGraphAdapter(BaseComponentAdapter):
    CATEGORY = ComponentCategory.CENTRAL
    SUMMARY = "Shared semantic concept graph used by Brain, memory and the cortices."
    CAPABILITIES = ("concepts", "relations", "path_queries", "mastery_tracking")
    SLEEP_HOOKS = ("persist",)
    SHUTDOWN_HOOKS = ("persist",)

    def probe(self):
        ok = bool(self.instance.is_healthy())
        return HealthReport(HealthStatus.HEALTHY if ok else HealthStatus.DEGRADED,
                            str(self.instance.health_detail()))
