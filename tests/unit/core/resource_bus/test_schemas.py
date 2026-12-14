from __future__ import annotations


import sys as _sys, os as _os
_dist_root = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..', '..'))
# components/resource_bus/ → import resource_bus as a package
if _dist_root not in _sys.path:
    _sys.path.insert(0, _dist_root)
from resource_bus.resources.schemas import ALL_SCHEMAS
from resource_bus.types import ResourceCategory


def test_all_schemas_have_resource_type():
    for schema in ALL_SCHEMAS:
        assert schema.resource_type, f"Schema missing resource_type: {schema}"


def test_all_schemas_have_category():
    for schema in ALL_SCHEMAS:
        assert isinstance(schema.category, ResourceCategory)


def test_schema_resource_types_are_unique():
    types = [s.resource_type for s in ALL_SCHEMAS]
    assert len(types) == len(set(types)), "Duplicate resource types in ALL_SCHEMAS"


def test_covers_expected_categories():
    categories = {s.category for s in ALL_SCHEMAS}
    assert ResourceCategory.DIGESTIVE_NUTRIENT  in categories
    assert ResourceCategory.ENDOCRINE_INFLUENCE in categories
    assert ResourceCategory.THREAT_SUMMARY      in categories
    assert ResourceCategory.HEART_SIGNAL        in categories
    assert ResourceCategory.DIAGNOSTIC_PACKAGE  in categories
    assert ResourceCategory.MUSCULAR_REPORT     in categories


def test_required_fields_are_tuples():
    for schema in ALL_SCHEMAS:
        assert isinstance(schema.required_payload_fields, tuple)
