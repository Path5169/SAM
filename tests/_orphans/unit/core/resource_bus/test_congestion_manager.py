from __future__ import annotations


import sys as _sys, os as _os
_dist_root = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..', '..'))
# components/resource_bus/ → import resource_bus as a package
if _dist_root not in _sys.path:
    _sys.path.insert(0, _dist_root)
from resource_bus.congestion.congestion_manager import CongestionManager
from resource_bus.priority.prioritization_layer import PrioritizationLayer, _QUEUE_CAPACITY
from resource_bus.resources.resource_factory import make_resource
from resource_bus.types import DeliveryMode, DeliveryPacket, ComponentAddress, Priority, ResourceCategory
import time

_PRODUCER = ComponentAddress("p", "Producer")


def _flood(layer: PrioritizationLayer, priority: Priority, fraction: float) -> None:
    cap = int(_QUEUE_CAPACITY[priority] * fraction)
    r = make_resource("knowledge_chunk", ResourceCategory.DIGESTIVE_NUTRIENT,
                      {"content": "x", "source": "s"}, _PRODUCER)
    for i in range(cap):
        pkt = DeliveryPacket(
            packet_id=f"pkt-{i}",
            resource=r,
            destinations=[],
            priority=priority,
            mode=DeliveryMode.BROADCAST,
            created_at=time.time(),
        )
        layer.enqueue(pkt)


def test_not_congested_when_empty():
    layer = PrioritizationLayer()
    mgr   = CongestionManager(layer)
    assert not mgr.is_congested()
    assert mgr.evaluate() is None


def test_congestion_activates_above_threshold():
    layer = PrioritizationLayer()
    mgr   = CongestionManager(layer)
    _flood(layer, Priority.BACKGROUND, 0.9)
    _flood(layer, Priority.LOW,        0.9)
    mgr.evaluate()
    assert mgr.is_congested()


def test_critical_always_accepted_when_congested():
    layer = PrioritizationLayer()
    mgr   = CongestionManager(layer)
    _flood(layer, Priority.BACKGROUND, 0.9)
    mgr.evaluate()
    assert mgr.should_accept(Priority.CRITICAL)
    assert mgr.should_accept(Priority.HIGH)


def test_background_rejected_when_congested():
    layer = PrioritizationLayer()
    mgr   = CongestionManager(layer)
    _flood(layer, Priority.BACKGROUND, 0.9)
    mgr.evaluate()
    assert not mgr.should_accept(Priority.BACKGROUND)


def test_shed_background_drains_queue():
    layer = PrioritizationLayer()
    mgr   = CongestionManager(layer)
    _flood(layer, Priority.BACKGROUND, 0.5)
    dropped = mgr.shed_background()
    assert dropped > 0
    assert layer.queue_depth(Priority.BACKGROUND) == 0


def test_congestion_report_stored():
    layer = PrioritizationLayer()
    mgr   = CongestionManager(layer)
    _flood(layer, Priority.BACKGROUND, 0.9)
    mgr.evaluate()
    reports = mgr.recent_reports()
    assert len(reports) >= 1
