from __future__ import annotations


import sys as _sys, os as _os
_dist_root = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..', '..'))
# components/resource_bus/ → import resource_bus as a package
if _dist_root not in _sys.path:
    _sys.path.insert(0, _dist_root)
import time
from resource_bus.registry.resource_registry import ResourceRegistry
from resource_bus.resources.resource_factory import make_resource
from resource_bus.resources.schemas import KNOWLEDGE_CHUNK
from resource_bus.routing.routing_engine import RoutingEngine
from resource_bus.types import DeliveryMode, DeliveryPacket, ComponentAddress, Priority, ResourceCategory

_PRODUCER  = ComponentAddress("producer",  "Producer")
_CONSUMER_A = ComponentAddress("consumer-a", "Consumer A")
_CONSUMER_B = ComponentAddress("consumer-b", "Consumer B")


def _build(registry: ResourceRegistry) -> RoutingEngine:
    return RoutingEngine(registry)


def _packet(resource, destinations, mode) -> DeliveryPacket:
    return DeliveryPacket(
        packet_id="test-pkt",
        resource=resource,
        destinations=destinations,
        priority=Priority.NORMAL,
        mode=mode,
        created_at=time.time(),
    )


def test_targeted_routing_honours_destinations():
    reg = ResourceRegistry()
    reg.register_schema(KNOWLEDGE_CHUNK)
    router = _build(reg)

    r = make_resource("knowledge_chunk", ResourceCategory.DIGESTIVE_NUTRIENT,
                      {"content": "x", "source": "s"}, _PRODUCER)
    pkt = _packet(r, [_CONSUMER_A], DeliveryMode.SINGLE)
    decision = router.resolve(pkt)

    assert decision.route_type == "targeted"
    assert _CONSUMER_A in decision.resolved_destinations
    assert _CONSUMER_B not in decision.resolved_destinations


def test_broadcast_routing_finds_all_consumers():
    reg = ResourceRegistry()
    reg.register_schema(KNOWLEDGE_CHUNK)
    reg.register_consumer(_CONSUMER_A, ["knowledge_chunk"], lambda r: None)
    reg.register_consumer(_CONSUMER_B, ["knowledge_chunk"], lambda r: None)
    router = _build(reg)

    r = make_resource("knowledge_chunk", ResourceCategory.DIGESTIVE_NUTRIENT,
                      {"content": "x", "source": "s"}, _PRODUCER)
    pkt = _packet(r, [], DeliveryMode.BROADCAST)
    decision = router.resolve(pkt)

    assert decision.route_type == "broadcast"
    assert _CONSUMER_A in decision.resolved_destinations
    assert _CONSUMER_B in decision.resolved_destinations


def test_reroute_removes_failed_destination():
    reg = ResourceRegistry()
    reg.register_schema(KNOWLEDGE_CHUNK)
    router = _build(reg)

    r = make_resource("knowledge_chunk", ResourceCategory.DIGESTIVE_NUTRIENT,
                      {"content": "x", "source": "s"}, _PRODUCER)
    pkt = _packet(r, [_CONSUMER_A, _CONSUMER_B], DeliveryMode.SINGLE)
    original  = router.resolve(pkt)
    rerouted  = router.reroute_around_failure(original, _CONSUMER_A)

    assert _CONSUMER_A not in rerouted.resolved_destinations
    assert _CONSUMER_B in rerouted.resolved_destinations


def test_broadcast_empty_when_no_consumers():
    reg = ResourceRegistry()
    reg.register_schema(KNOWLEDGE_CHUNK)
    router = _build(reg)

    r = make_resource("knowledge_chunk", ResourceCategory.DIGESTIVE_NUTRIENT,
                      {"content": "x", "source": "s"}, _PRODUCER)
    pkt = _packet(r, [], DeliveryMode.BROADCAST)
    decision = router.resolve(pkt)

    assert len(decision.resolved_destinations) == 0
