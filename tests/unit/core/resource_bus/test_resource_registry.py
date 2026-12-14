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
from resource_bus.registry.resource_registry import ResourceRegistry
from resource_bus.types import ComponentAddress, ResourceCategory, ResourceSchema
from resource_bus.resources.resource_factory import make_resource


SCHEMA = ResourceSchema(
    resource_type="knowledge_chunk",
    category=ResourceCategory.DIGESTIVE_NUTRIENT,
    description="Test schema.",
    required_payload_fields=("content", "source"),
)

COMPONENT_A = ComponentAddress("component-a", "Component A")
COMPONENT_B = ComponentAddress("component-b", "Component B")


def _make_registry() -> ResourceRegistry:
    r = ResourceRegistry()
    r.register_schema(SCHEMA)
    return r


def test_register_and_retrieve_schema():
    reg = _make_registry()
    assert reg.get_schema("knowledge_chunk") is SCHEMA


def test_register_producer():
    reg = _make_registry()
    reg.register_producer(COMPONENT_A, "knowledge_chunk")
    # Duplicate registration is idempotent.
    reg.register_producer(COMPONENT_A, "knowledge_chunk")
    assert reg.schema_count() == 1


def test_register_consumer_and_lookup():
    reg = _make_registry()
    received = []
    reg.register_consumer(COMPONENT_B, ["knowledge_chunk"], lambda r: received.append(r))
    consumers = reg.get_consumers("knowledge_chunk", ResourceCategory.DIGESTIVE_NUTRIENT)
    assert len(consumers) == 1
    assert consumers[0].component == COMPONENT_B


def test_deregister_consumer():
    reg = _make_registry()
    reg.register_consumer(COMPONENT_B, ["knowledge_chunk"], lambda r: None)
    reg.deregister_consumer(COMPONENT_B)
    assert reg.get_consumers("knowledge_chunk", ResourceCategory.DIGESTIVE_NUTRIENT) == []


def test_validation_missing_field():
    reg = _make_registry()
    r = make_resource("knowledge_chunk", ResourceCategory.DIGESTIVE_NUTRIENT, {"content": "x"}, COMPONENT_A)
    errors = reg.validate_resource(r)
    assert any("source" in e for e in errors)


def test_validation_unknown_type():
    reg = _make_registry()
    r = make_resource("unknown_type", ResourceCategory.DIGESTIVE_NUTRIENT, {}, COMPONENT_A)
    errors = reg.validate_resource(r)
    assert errors


def test_unknown_producer_type_raises():
    reg = _make_registry()
    with pytest.raises(KeyError):
        reg.register_producer(COMPONENT_A, "nonexistent_type")
