"""Adapter: the ComponentRegistry itself, admitted as a component."""
from __future__ import annotations

import time

from component_registry.contracts.health import HealthReport, HealthStatus
from component_registry.metadata.identity import ComponentCategory

from ._base import BaseComponentAdapter


class ComponentRegistryAdapter(BaseComponentAdapter):
    CATEGORY = ComponentCategory.CENTRAL
    SUMMARY = "Structural registry: catalog, dependency graph, lifecycle ordering, validation."
    CAPABILITIES = ("registry", "validation", "lifecycle_ordering", "dependency_graph")
    _CACHE_SECONDS = 10.0

    def __init__(self, component_id, instance, **extras):
        super().__init__(component_id, instance, **extras)
        self._cached: tuple[float, HealthReport] | None = None

    def probe(self):
        now = time.monotonic()
        if self._cached and now - self._cached[0] < self._CACHE_SECONDS:
            return self._cached[1]
        count = float(sum(1 for _ in self.instance.registry))
        report = self.instance.validate()
        if getattr(report, "passed", True):
            result = HealthReport(HealthStatus.HEALTHY, "structural validation passed", {"components": count})
        else:
            result = HealthReport(HealthStatus.DEGRADED, str(report)[:300], {"components": count})
        self._cached = (now, result)
        return result
