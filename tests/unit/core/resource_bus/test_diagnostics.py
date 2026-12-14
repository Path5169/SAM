from __future__ import annotations


import sys as _sys, os as _os
_dist_root = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..', '..'))
# components/resource_bus/ → import resource_bus as a package
if _dist_root not in _sys.path:
    _sys.path.insert(0, _dist_root)

from resource_bus.congestion.congestion_manager import CongestionManager
from resource_bus.core.resource_bus_core import ResourceBusCore
from resource_bus.diagnostics.resource_bus_diagnostics import ResourceBusDiagnostics
from resource_bus.priority.prioritization_layer import PrioritizationLayer
from resource_bus.registry.resource_registry import ResourceRegistry
from resource_bus.resources.resource_factory import make_resource
from resource_bus.resources.schemas import KNOWLEDGE_CHUNK
from resource_bus.tracking.delivery_tracker import DeliveryTracker
from resource_bus.types import ComponentAddress, ResourceCategory

_PRODUCER = ComponentAddress("component-digestive", "Ingestion")
_BRAIN    = ComponentAddress("component-brain",     "Brain")


def _build_diagnostics():
    registry   = ResourceRegistry()
    registry.register_schema(KNOWLEDGE_CHUNK)
    tracker    = DeliveryTracker()
    priority   = PrioritizationLayer()
    congestion = CongestionManager(priority)
    diag       = ResourceBusDiagnostics(tracker, priority, congestion, registry)
    return diag, tracker, registry


def test_resource_bus_report_fields():
    diag, _, registry = _build_diagnostics()
    report = diag.resource_bus_report("active")
    assert report.lifecycle_state == "active"
    assert report.total_delivered == 0
    assert report.total_failed == 0
    assert isinstance(report.throughput_per_minute, float)
    assert isinstance(report.congestion_level, float)


def test_priority_utilization_has_all_levels():
    diag, _, _ = _build_diagnostics()
    util = diag.priority_utilization()
    assert "CRITICAL" in util
    assert "BACKGROUND" in util


def test_resource_flow_summary_counts_by_type():
    c = ResourceBusCore()
    c.initialize()
    received = []
    c.register_consumer(_BRAIN, ["knowledge_chunk"], lambda r: received.append(r))

    for i in range(3):
        r = make_resource("knowledge_chunk", ResourceCategory.DIGESTIVE_NUTRIENT,
                          {"content": f"item {i}", "source": "s"}, _PRODUCER)
        c.deliver(r, [_BRAIN])
    c.tick(max_deliveries=10)

    summary = c.resource_flow_summary()
    assert summary.get("knowledge_chunk", 0) == 3


def test_failure_summary_collects_reasons():
    c = ResourceBusCore()
    c.initialize()

    # Deliver to an unregistered consumer: produces "no_consumers_registered".
    r = make_resource("knowledge_chunk", ResourceCategory.DIGESTIVE_NUTRIENT,
                      {"content": "orphan", "source": "s"}, _PRODUCER)
    c.deliver(r, [_BRAIN])
    c.tick()

    failures = c.failure_summary()
    assert len(failures) > 0


def test_delivery_history_limit():
    c = ResourceBusCore()
    c.initialize()
    received = []
    c.register_consumer(_BRAIN, ["knowledge_chunk"], lambda r: received.append(r))

    for i in range(10):
        r = make_resource("knowledge_chunk", ResourceCategory.DIGESTIVE_NUTRIENT,
                          {"content": f"x{i}", "source": "s"}, _PRODUCER)
        c.deliver(r, [_BRAIN])
    c.tick(max_deliveries=10)

    assert len(c.delivery_history(5))  == 5
    assert len(c.delivery_history(10)) == 10


def test_statistics_structure():
    c = ResourceBusCore()
    c.initialize()
    stats = c.statistics()
    expected_keys = {
        "total_delivered", "total_failed", "total_retries",
        "pending", "pressure_level", "congested",
        "schema_count", "consumer_count",
    }
    assert expected_keys.issubset(stats.keys())
