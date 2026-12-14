from __future__ import annotations


import sys as _sys, os as _os
_dist_root = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..', '..'))
# components/resource_bus/ → import resource_bus as a package
if _dist_root not in _sys.path:
    _sys.path.insert(0, _dist_root)
try:
    import pytest
except ImportError:
    import os as _os, sys as _sys
    _here = _os.path.abspath(_os.path.dirname(__file__))
    _root = _here
    while _root != _os.path.dirname(_root):
        if _os.path.exists(_os.path.join(_root, "_pytest_compat.py")):
            break
        _root = _os.path.dirname(_root)
    if _root not in _sys.path:
        _sys.path.insert(0, _root)
    from _pytest_compat import pytest_stub as pytest  # type: ignore[assignment]
from resource_bus.core.resource_bus_core import ResourceBusCore
from resource_bus.resources.resource_factory import make_resource
from resource_bus.types import ComponentAddress, ResourceCategory

_PRODUCER = ComponentAddress("component-digestive", "Ingestion")
_BRAIN    = ComponentAddress("component-brain",     "Brain")
_HEART    = ComponentAddress("component-health_supervisor",     "HealthSupervisor")


def _core() -> ResourceBusCore:
    c = ResourceBusCore()
    c.initialize()
    return c


def test_initialize_makes_operational():
    c = ResourceBusCore()
    c.initialize()
    assert c.lifecycle_state == "active"


def test_deliver_before_init_raises():
    c = ResourceBusCore()
    r = make_resource("knowledge_chunk", ResourceCategory.DIGESTIVE_NUTRIENT,
                      {"content": "x", "source": "s"}, _PRODUCER)
    with pytest.raises(RuntimeError):
        c.deliver(r)


def test_built_in_schemas_registered():
    c = _core()
    stats = c.statistics()
    assert stats["schema_count"] > 0


def test_full_deliver_and_tick_cycle():
    c = _core()
    received = []
    c.register_producer(_PRODUCER, "knowledge_chunk")
    c.register_consumer(_BRAIN, ["knowledge_chunk"], lambda r: received.append(r))

    r = make_resource("knowledge_chunk", ResourceCategory.DIGESTIVE_NUTRIENT,
                      {"content": "test content", "source": "s"}, _PRODUCER)
    c.deliver(r, [_BRAIN])
    c.tick()

    assert len(received) == 1
    assert c.statistics()["total_delivered"] == 1


def test_broadcast_fanout():
    c = _core()
    log = []
    c.register_producer(_PRODUCER, "hormone_package")
    c.register_consumer(_BRAIN,  ["hormone_package"], lambda r: log.append("brain"))
    c.register_consumer(_HEART,  ["hormone_package"], lambda r: log.append("health_supervisor"))

    r = make_resource("hormone_package", ResourceCategory.ENDOCRINE_INFLUENCE,
                      {"hormone_type": "test", "magnitude": 1.0}, _PRODUCER)
    c.broadcast(r)
    c.tick()

    assert "brain" in log
    assert "health_supervisor" in log


def test_priority_utilization_returns_all_levels():
    c = _core()
    util = c.priority_utilization()
    assert set(util.keys()) == {"CRITICAL", "HIGH", "NORMAL", "LOW", "BACKGROUND"}


def test_lifecycle_suspend_blocks_delivery():
    c = _core()
    c.suspend()
    r = make_resource("knowledge_chunk", ResourceCategory.DIGESTIVE_NUTRIENT,
                      {"content": "x", "source": "s"}, _PRODUCER)
    with pytest.raises(RuntimeError):
        c.deliver(r)


def test_resume_after_suspend_restores_delivery():
    c = _core()
    received = []
    c.register_consumer(_BRAIN, ["knowledge_chunk"], lambda r: received.append(r))
    c.suspend()
    c.resume()

    r = make_resource("knowledge_chunk", ResourceCategory.DIGESTIVE_NUTRIENT,
                      {"content": "x", "source": "s"}, _PRODUCER)
    c.deliver(r, [_BRAIN])
    c.tick()
    assert len(received) == 1


def test_tick_returns_zero_when_not_operational():
    c = ResourceBusCore()
    # Not yet initialized.
    assert c.tick() == 0


def test_resource_bus_report_shape():
    c = _core()
    report = c.resource_bus_report()
    assert report.lifecycle_state == "active"
    assert report.registered_resource_types > 0
    assert report.total_delivered == 0


def test_deregister_consumer_stops_delivery():
    c = _core()
    received = []
    c.register_consumer(_BRAIN, ["knowledge_chunk"], lambda r: received.append(r))
    c.deregister_consumer(_BRAIN)

    r = make_resource("knowledge_chunk", ResourceCategory.DIGESTIVE_NUTRIENT,
                      {"content": "x", "source": "s"}, _PRODUCER)
    c.deliver(r, [_BRAIN])
    c.tick()
    assert len(received) == 0


def test_delivery_history_after_deliveries():
    c = _core()
    received = []
    c.register_consumer(_BRAIN, ["knowledge_chunk"], lambda r: received.append(r))

    for i in range(5):
        r = make_resource("knowledge_chunk", ResourceCategory.DIGESTIVE_NUTRIENT,
                          {"content": f"item {i}", "source": "s"}, _PRODUCER)
        c.deliver(r, [_BRAIN])
    c.tick(max_deliveries=10)

    history = c.delivery_history(10)
    assert len(history) == 5
