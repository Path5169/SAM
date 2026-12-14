import pytest

from self_model.capability.capability_registry import CapabilityRegistry, CapabilityUnknownError
from self_model.core.types import CapabilityDescriptor


def _descriptor(capability_id: str = "vision.object_detection", component_id: str = "perception") -> CapabilityDescriptor:
    return CapabilityDescriptor(
        capability_id=capability_id,
        component_id=component_id,
        description="Detect objects in visual input",
        category="perception",
    )


def test_register_and_get() -> None:
    registry = CapabilityRegistry()
    registry.register(_descriptor())

    found = registry.get("vision.object_detection")

    assert found.component_id == "perception"
    assert found.enabled is True


def test_get_unknown_raises() -> None:
    registry = CapabilityRegistry()

    with pytest.raises(CapabilityUnknownError):
        registry.get("does.not.exist")


def test_has_reflects_registration_state() -> None:
    registry = CapabilityRegistry()
    assert registry.has("vision.object_detection") is False

    registry.register(_descriptor())
    assert registry.has("vision.object_detection") is True

    registry.deregister("vision.object_detection")
    assert registry.has("vision.object_detection") is False


def test_disable_excludes_from_enabled_only_listing() -> None:
    registry = CapabilityRegistry()
    registry.register(_descriptor())

    registry.disable("vision.object_detection")

    assert registry.get("vision.object_detection").enabled is False
    assert registry.list(enabled_only=True) == []
    assert len(registry.list(enabled_only=False)) == 1


def test_list_filters_by_component_and_category() -> None:
    registry = CapabilityRegistry()
    registry.register(_descriptor("vision.object_detection", "perception"))
    registry.register(
        CapabilityDescriptor(
            capability_id="locomotion.walk",
            component_id="muscular_system",
            description="Bipedal locomotion",
            category="action",
        )
    )

    sensory_only = registry.list(component_id="perception")
    action_only = registry.list(category="action")

    assert [c.capability_id for c in sensory_only] == ["vision.object_detection"]
    assert [c.capability_id for c in action_only] == ["locomotion.walk"]


def test_query_with_arbitrary_predicate() -> None:
    registry = CapabilityRegistry()
    registry.register(_descriptor())

    results = registry.query(lambda c: "vision" in c.capability_id)

    assert len(results) == 1
