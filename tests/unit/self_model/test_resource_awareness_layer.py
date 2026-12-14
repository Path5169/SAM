import pytest

from self_model.core.types import ResourceReading
from self_model.resources.resource_awareness_layer import ResourceAwarenessLayer, ResourceUnknownError


def _reading(resource_id: str = "compute.cpu", used: float = 50.0, capacity: float = 100.0) -> ResourceReading:
    return ResourceReading(
        resource_id=resource_id,
        kind="compute",
        capacity=capacity,
        used=used,
        unit="cores",
        source_component="resource_bus",
    )


def test_report_and_get() -> None:
    layer = ResourceAwarenessLayer()
    layer.report(_reading())

    reading = layer.get("compute.cpu")

    assert reading.used == 50.0
    assert reading.utilization == 0.5


def test_get_unknown_raises() -> None:
    layer = ResourceAwarenessLayer()
    with pytest.raises(ResourceUnknownError):
        layer.get("does.not.exist")


def test_report_overwrites_previous_reading_for_same_id() -> None:
    layer = ResourceAwarenessLayer()
    layer.report(_reading(used=50.0))
    layer.report(_reading(used=90.0))

    assert layer.get("compute.cpu").used == 90.0
    assert len(layer.list()) == 1


def test_utilization_guards_against_zero_capacity() -> None:
    reading = _reading(used=10.0, capacity=0.0)
    assert reading.utilization == 0.0


def test_utilization_is_capped_at_one() -> None:
    reading = _reading(used=150.0, capacity=100.0)
    assert reading.utilization == 1.0


def test_get_constrained_filters_by_threshold() -> None:
    layer = ResourceAwarenessLayer()
    layer.report(_reading("compute.cpu", used=20.0, capacity=100.0))
    layer.report(_reading("memory.ram", used=95.0, capacity=100.0))

    constrained = layer.get_constrained(threshold=0.9)

    assert [r.resource_id for r in constrained] == ["memory.ram"]
