from __future__ import annotations


import sys as _sys, os as _os
_dist_root = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..', '..'))
# components/resource_bus/ → import resource_bus as a package
if _dist_root not in _sys.path:
    _sys.path.insert(0, _dist_root)
from resource_bus.congestion.congestion_manager import CongestionManager
from resource_bus.priority.prioritization_layer import PrioritizationLayer
from resource_bus.registry.resource_registry import ResourceRegistry
from resource_bus.resources.resource_factory import make_resource
from resource_bus.resources.schemas import KNOWLEDGE_CHUNK, HORMONE_PACKAGE
from resource_bus.routing.routing_engine import RoutingEngine
from resource_bus.tracking.delivery_tracker import DeliveryTracker
from resource_bus.transport.transport_engine import TransportEngine
from resource_bus.types import DeliveryStatus, ComponentAddress, Priority, ResourceCategory

_PRODUCER  = ComponentAddress("producer",  "Producer")
_CONSUMER  = ComponentAddress("consumer",  "Consumer")
_CONSUMER2 = ComponentAddress("consumer2", "Consumer 2")


def _build_engine():
    registry   = ResourceRegistry()
    registry.register_schema(KNOWLEDGE_CHUNK)
    registry.register_schema(HORMONE_PACKAGE)
    priority   = PrioritizationLayer()
    routing    = RoutingEngine(registry)
    tracker    = DeliveryTracker()
    congestion = CongestionManager(priority)
    engine     = TransportEngine(registry, priority, routing, tracker, congestion)
    return engine, registry


def test_single_delivery_success():
    engine, registry = _build_engine()
    received = []
    registry.register_consumer(_CONSUMER, ["knowledge_chunk"],
                                lambda r: received.append(r))
    r = make_resource("knowledge_chunk", ResourceCategory.DIGESTIVE_NUTRIENT,
                      {"content": "hello", "source": "s"}, _PRODUCER)
    engine.deliver(r, [_CONSUMER])
    engine.tick()
    assert len(received) == 1


def test_broadcast_reaches_all_consumers():
    engine, registry = _build_engine()
    received_a, received_b = [], []
    registry.register_consumer(_CONSUMER,  ["knowledge_chunk"], lambda r: received_a.append(r))
    registry.register_consumer(_CONSUMER2, ["knowledge_chunk"], lambda r: received_b.append(r))
    r = make_resource("knowledge_chunk", ResourceCategory.DIGESTIVE_NUTRIENT,
                      {"content": "broadcast", "source": "s"}, _PRODUCER)
    engine.broadcast(r)
    engine.tick()
    assert len(received_a) == 1
    assert len(received_b) == 1


def test_no_consumers_marks_failed():
    engine, registry = _build_engine()
    r = make_resource("knowledge_chunk", ResourceCategory.DIGESTIVE_NUTRIENT,
                      {"content": "orphan", "source": "s"}, _PRODUCER)
    packet = engine.deliver(r, [_CONSUMER])
    engine.tick()
    assert packet.status == DeliveryStatus.FAILED


def test_priority_critical_executes_immediately():
    engine, registry = _build_engine()
    received = []
    registry.register_consumer(_CONSUMER, ["knowledge_chunk"],
                                lambda r: received.append(r))
    r = make_resource("knowledge_chunk", ResourceCategory.DIGESTIVE_NUTRIENT,
                      {"content": "urgent", "source": "s"}, _PRODUCER)
    engine.deliver(r, [_CONSUMER], priority=Priority.CRITICAL)
    # No explicit tick: CRITICAL fires on dispatch.
    assert len(received) == 1


def test_retry_on_transient_failure():
    engine, registry = _build_engine()
    calls = {"n": 0}

    def flaky(r):
        calls["n"] += 1
        if calls["n"] < 2:
            raise RuntimeError("transient")

    registry.register_consumer(_CONSUMER, ["knowledge_chunk"], flaky)
    r = make_resource("knowledge_chunk", ResourceCategory.DIGESTIVE_NUTRIENT,
                      {"content": "retry-me", "source": "s"}, _PRODUCER)
    engine.deliver(r, [_CONSUMER], priority=Priority.HIGH)
    for _ in range(5):
        engine.tick(max_deliveries=5)
        if calls["n"] >= 2:
            break
    assert calls["n"] >= 2


def test_batch_delivery():
    engine, registry = _build_engine()
    received = []
    registry.register_consumer(_CONSUMER, ["knowledge_chunk"],
                                lambda r: received.append(r))
    resources = [
        make_resource("knowledge_chunk", ResourceCategory.DIGESTIVE_NUTRIENT,
                      {"content": f"item {i}", "source": "s"}, _PRODUCER)
        for i in range(5)
    ]
    engine.deliver_batch(resources)
    engine.tick(max_deliveries=10)
    assert len(received) == 5
