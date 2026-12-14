from __future__ import annotations

from typing import Optional

import pytest

from plugin_system.schema import PluginSchemaError, schema_from_signature


def test_primitives_and_required_vs_optional():
    async def fn(topic: str, geo: str = "IN", limit: int = 10):
        ...

    schema = schema_from_signature(fn)
    assert schema == {
        "type": "object",
        "properties": {
            "topic": {"type": "string"},
            "geo": {"type": "string"},
            "limit": {"type": "integer"},
        },
        "required": ["topic"],
    }


def test_optional_unwraps_to_inner_type_but_is_not_required():
    async def fn(text: str, output_path: Optional[str] = None):
        ...

    schema = schema_from_signature(fn)
    assert schema["properties"]["output_path"] == {"type": "string"}
    assert schema["required"] == ["text"]


def test_list_and_typed_list():
    async def fn(images: list, tags: Optional[list[str]] = None):
        ...

    schema = schema_from_signature(fn)
    assert schema["properties"]["images"] == {"type": "array", "items": {}}
    assert schema["properties"]["tags"] == {"type": "array", "items": {"type": "string"}}
    assert schema["required"] == ["images"]


def test_dict_and_bool_and_float():
    async def fn(assets: Optional[dict] = None, ownership_asserted: bool = False, seconds_per_image: float = 4.0):
        ...

    schema = schema_from_signature(fn)
    assert schema["properties"]["assets"] == {"type": "object"}
    assert schema["properties"]["ownership_asserted"] == {"type": "boolean"}
    assert schema["properties"]["seconds_per_image"] == {"type": "number"}
    assert schema["required"] == []


def test_var_args_and_kwargs_are_skipped():
    async def fn(topic: str, *args, **kwargs):
        ...

    schema = schema_from_signature(fn)
    assert list(schema["properties"]) == ["topic"]
    assert schema["required"] == ["topic"]


def test_missing_type_hint_raises_plugin_schema_error():
    async def fn(topic):
        ...

    with pytest.raises(PluginSchemaError, match="topic"):
        schema_from_signature(fn)


def test_unsupported_type_raises_plugin_schema_error():
    class Custom:
        ...

    async def fn(thing: Custom):
        ...

    with pytest.raises(PluginSchemaError, match="Custom"):
        schema_from_signature(fn)
