"""Component Awareness Manager: SAM's map of its own anatomy.

Tracks which components exist, their health, status, and dependency
relationships. It is seeded with the application's current, stable component
roster, but registration stays open so new components can join without
redesigning this module: it never alters another component's own behavior.
"""

import threading
from typing import Iterable

from self_model.core.types import ComponentDescriptor, ComponentHealth, ComponentRecord, ComponentStatus, utc_now

KNOWN_COMPONENTS: tuple[ComponentDescriptor, ...] = (
    ComponentDescriptor("component_registry", "ComponentRegistry", "structure"),
    ComponentDescriptor("brain", "Brain", "cognition"),
    ComponentDescriptor("event_bus", "Event Bus", "communication"),
    ComponentDescriptor("health_supervisor", "HealthSupervisor", "lifecycle"),
    ComponentDescriptor("reflex_engine", "Reflex Engine", "communication"),
    ComponentDescriptor("perception", "Perception", "perception"),
    ComponentDescriptor("actuation", "Actuation", "action"),
    ComponentDescriptor("threat_monitor", "Threat Monitor", "protection"),
    ComponentDescriptor("regulation", "Regulation", "regulation"),
    ComponentDescriptor("ingestion", "Ingestion", "knowledge_processing"),
    ComponentDescriptor("resource_bus", "Resource Bus", "distribution"),
    ComponentDescriptor("io_gateway", "IO Gateway", "exchange"),
    ComponentDescriptor("incidents", "Incident Signals", "distress_signaling"),
    ComponentDescriptor("reward", "Reward", "reinforcement"),
    ComponentDescriptor("idle_cycle", "Idle Cycle", "recovery"),
    ComponentDescriptor("maintenance", "Maintenance", "hygiene"),
    ComponentDescriptor("security", "Security", "boundary"),
    ComponentDescriptor("self_model", "Self Model", "self_awareness"),
)


class ComponentUnknownError(KeyError):
    pass


class ComponentAwarenessManager:
    def __init__(self, seed_known_components: bool = True) -> None:
        self._lock = threading.RLock()
        self._components: dict[str, ComponentRecord] = {}
        if seed_known_components:
            for descriptor in KNOWN_COMPONENTS:
                self.register_component(descriptor)

    def register_component(self, descriptor: ComponentDescriptor, dependencies: Iterable[str] = ()) -> None:
        with self._lock:
            self._components[descriptor.component_id] = ComponentRecord(
                descriptor=descriptor,
                dependencies=frozenset(dependencies),
            )

    def update_health(self, component_id: str, health: ComponentHealth, reason: str | None = None) -> None:
        with self._lock:
            record = self._require(component_id)
            record.health = health
            record.last_reason = reason
            record.last_report_at = utc_now()

    def update_status(self, component_id: str, status: ComponentStatus) -> None:
        with self._lock:
            record = self._require(component_id)
            record.status = status
            record.last_report_at = utc_now()

    def get_component(self, component_id: str) -> ComponentRecord:
        with self._lock:
            return self._require(component_id)

    def list_components(self) -> list[ComponentRecord]:
        with self._lock:
            return list(self._components.values())

    def get_unhealthy_components(self) -> list[ComponentRecord]:
        with self._lock:
            return [
                record
                for record in self._components.values()
                if record.health in (ComponentHealth.DEGRADED, ComponentHealth.IMPAIRED, ComponentHealth.OFFLINE)
            ]

    def is_available(self, component_id: str) -> bool:
        with self._lock:
            record = self._require(component_id)
            return record.status in (ComponentStatus.ACTIVE, ComponentStatus.IDLE) and record.health != ComponentHealth.OFFLINE

    def get_dependencies(self, component_id: str) -> frozenset[str]:
        with self._lock:
            return self._require(component_id).dependencies

    def get_dependents(self, component_id: str) -> list[str]:
        with self._lock:
            return [oid for oid, record in self._components.items() if component_id in record.dependencies]

    def _require(self, component_id: str) -> ComponentRecord:
        try:
            return self._components[component_id]
        except KeyError as exc:
            raise ComponentUnknownError(component_id) from exc
