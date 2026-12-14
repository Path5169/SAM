from __future__ import annotations


import sys as _sys, os as _os
_dist_root = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..', '..'))
# components/resource_bus/ → import resource_bus as a package
if _dist_root not in _sys.path:
    _sys.path.insert(0, _dist_root)
import time
from resource_bus.priority.prioritization_layer import PrioritizationLayer
from resource_bus.types import DeliveryMode, DeliveryPacket, ComponentAddress, Priority, ResourceCategory
from resource_bus.resources.resource_factory import make_resource

_PRODUCER = ComponentAddress("p", "Producer")


def _make_packet(priority: Priority) -> DeliveryPacket:
    r = make_resource("knowledge_chunk", ResourceCategory.DIGESTIVE_NUTRIENT,
                      {"content": "x", "source": "s"}, _PRODUCER)
    return DeliveryPacket(
        packet_id=f"pkt-{priority.name}-{id(r)}",
        resource=r,
        destinations=[],
        priority=priority,
        mode=DeliveryMode.BROADCAST,
        created_at=time.time(),
    )


def test_priority_ordering():
    layer = PrioritizationLayer()
    low      = _make_packet(Priority.LOW)
    critical = _make_packet(Priority.CRITICAL)
    normal   = _make_packet(Priority.NORMAL)

    layer.enqueue(low)
    layer.enqueue(normal)
    layer.enqueue(critical)

    first  = layer.dequeue_next()
    second = layer.dequeue_next()

    assert first.priority  == Priority.CRITICAL
    assert second.priority == Priority.NORMAL


def test_queue_depth():
    layer = PrioritizationLayer()
    for _ in range(5):
        layer.enqueue(_make_packet(Priority.NORMAL))
    assert layer.queue_depth(Priority.NORMAL) == 5
    assert layer.total_depth() == 5


def test_pressure_level_zero_when_empty():
    layer = PrioritizationLayer()
    assert layer.pressure_level() == 0.0


def test_clear_priority():
    layer = PrioritizationLayer()
    for _ in range(3):
        layer.enqueue(_make_packet(Priority.BACKGROUND))
    dropped = layer.clear_priority(Priority.BACKGROUND)
    assert dropped == 3
    assert layer.queue_depth(Priority.BACKGROUND) == 0


def test_dequeue_batch():
    layer = PrioritizationLayer()
    for _ in range(10):
        layer.enqueue(_make_packet(Priority.NORMAL))
    batch = layer.dequeue_batch(4)
    assert len(batch) == 4
    assert layer.queue_depth(Priority.NORMAL) == 6
