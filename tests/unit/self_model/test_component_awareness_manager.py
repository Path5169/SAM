import pytest

from self_model.core.types import ComponentDescriptor, ComponentHealth, ComponentStatus
from self_model.components.component_awareness_manager import KNOWN_COMPONENTS, ComponentAwarenessManager, ComponentUnknownError


def test_seeds_all_known_components_including_self() -> None:
    manager = ComponentAwarenessManager()

    component_ids = {record.descriptor.component_id for record in manager.list_components()}

    assert len(KNOWN_COMPONENTS) == 18
    assert component_ids == {descriptor.component_id for descriptor in KNOWN_COMPONENTS}
    assert "self_model" in component_ids
    assert "brain" in component_ids
    assert "threat_monitor" in component_ids


def test_seeded_components_start_unknown_health_and_initializing_status() -> None:
    manager = ComponentAwarenessManager()

    brain = manager.get_component("brain")

    assert brain.health == ComponentHealth.UNKNOWN
    assert brain.status == ComponentStatus.INITIALIZING


def test_unseeded_manager_starts_empty() -> None:
    manager = ComponentAwarenessManager(seed_known_components=False)
    assert manager.list_components() == []


def test_get_unknown_component_raises() -> None:
    manager = ComponentAwarenessManager()
    with pytest.raises(ComponentUnknownError):
        manager.get_component("nonexistent_component")


def test_update_health_and_status_are_tracked_independently() -> None:
    manager = ComponentAwarenessManager()

    manager.update_health("threat_monitor", ComponentHealth.DEGRADED, reason="elevated load")
    manager.update_status("threat_monitor", ComponentStatus.ACTIVE)

    record = manager.get_component("threat_monitor")
    assert record.health == ComponentHealth.DEGRADED
    assert record.last_reason == "elevated load"
    assert record.status == ComponentStatus.ACTIVE
    assert record.last_report_at is not None


def test_get_unhealthy_components_excludes_healthy_and_unknown() -> None:
    manager = ComponentAwarenessManager()
    manager.update_health("threat_monitor", ComponentHealth.IMPAIRED)
    manager.update_health("brain", ComponentHealth.HEALTHY)

    unhealthy_ids = {r.descriptor.component_id for r in manager.get_unhealthy_components()}

    assert "threat_monitor" in unhealthy_ids
    assert "brain" not in unhealthy_ids


def test_is_available_requires_active_or_idle_and_not_offline() -> None:
    manager = ComponentAwarenessManager()
    manager.update_status("brain", ComponentStatus.ACTIVE)
    manager.update_health("brain", ComponentHealth.HEALTHY)
    assert manager.is_available("brain") is True

    manager.update_health("brain", ComponentHealth.OFFLINE)
    assert manager.is_available("brain") is False


def test_dependencies_and_dependents() -> None:
    manager = ComponentAwarenessManager(seed_known_components=False)
    manager.register_component(ComponentDescriptor("health_supervisor", "HealthSupervisor", "lifecycle"))
    manager.register_component(
        ComponentDescriptor("self_model", "Self Model", "self_awareness"),
        dependencies=["health_supervisor"],
    )

    assert manager.get_dependencies("self_model") == frozenset({"health_supervisor"})
    assert manager.get_dependents("health_supervisor") == ["self_model"]
