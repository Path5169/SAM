"""Adapter: HealthSupervisor (heartbeat, health monitor, recovery).

Async lifecycle (``activate`` starts the heartbeat task) so it runs on the
persistent adapter loop.  ``compose.birth()`` arms supervision afterwards via
``complete_startup()``.
"""
from __future__ import annotations

import logging

from component_registry.contracts.health import HealthReport, HealthStatus
from component_registry.metadata.identity import ComponentCategory

from ._base import BaseComponentAdapter

_log = logging.getLogger("sam.application.adapters")


class _RegistryDirectory:
    """Satisfies health_supervisor.integration.ComponentRegistryComponentDirectory."""

    def __init__(self, registry) -> None:
        self._registry = registry

    def registered_component_ids(self):
        return [str(item.blueprint.id) for item in self._registry.registry]

    def declared_dependencies(self, component_id: str):
        try:
            from component_registry.dependencies.types import DependencyKind
            from component_registry.metadata.identity import ComponentId
            return [str(d) for d in self._registry.dependencies.dependencies_of(
                ComponentId(component_id), DependencyKind.OPERATIONAL)]
        except Exception:  # noqa: BLE001
            return []


class HealthAdapter(BaseComponentAdapter):
    CATEGORY = ComponentCategory.CENTRAL
    SUMMARY = "Application heartbeat, component health monitoring and recovery coordination."
    CAPABILITIES = ("heartbeat", "health_monitoring", "recovery", "lifecycle_state")
    ACTIVATE_HOOKS = ("activate",)
    SLEEP_HOOKS = ("suspend",)
    RECOVER_HOOKS = ("resume",)
    SHUTDOWN_HOOKS = ("shutdown",)

    def on_init(self) -> None:
        registry = self.extras.get("component_registry")
        if registry is not None:
            # Idempotent: only adds components wire_application_pulse() has not already registered.
            self._guard("init", lambda: _log.info(
                "HealthSupervisor discovered %d additional component(s)",
                len(self.instance.discover_components(_RegistryDirectory(registry)))))
        super().on_init()

    def probe(self):
        alive = bool(self.instance.is_alive())
        state = getattr(getattr(self.instance, "state", None), "value", "unknown")
        if not alive:
            return HealthReport(HealthStatus.DEGRADED, f"not alive (state={state})")
        if not getattr(self.instance, "supervision_armed", True):
            return HealthReport(HealthStatus.HEALTHY, f"alive, supervision not armed yet (state={state})")
        snapshot = self.instance.health_snapshot()
        degraded = list(getattr(snapshot, "degraded", []) or [])
        unresponsive = list(getattr(snapshot, "unresponsive", []) or [])
        metrics = {"degraded": float(len(degraded)), "unresponsive": float(len(unresponsive))}
        if unresponsive or degraded:
            return HealthReport(HealthStatus.DEGRADED,
                                f"state={state}; degraded={degraded}; unresponsive={unresponsive}", metrics)
        return HealthReport(HealthStatus.HEALTHY, f"state={state}", metrics)
