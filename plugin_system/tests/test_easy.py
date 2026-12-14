from __future__ import annotations

import asyncio

import pytest

from plugin_system.descriptor import PluginDescriptor, PluginValidationError
from plugin_system.easy import CapabilityRegistry, easy_descriptor


def test_capability_decorator_infers_schema_and_namespaces_name():
    capability = CapabilityRegistry("demo")

    @capability.capability("greet", description="Say hello.")
    async def greet(name: str, excited: bool = False) -> dict:
        return {"message": f"hello {name}{'!' if excited else ''}"}

    caps = capability.all()
    assert len(caps) == 1
    cap = caps[0]
    assert cap.name == "demo.greet"
    assert cap.description == "Say hello."
    assert cap.parameters == {
        "type": "object",
        "properties": {"name": {"type": "string"}, "excited": {"type": "boolean"}},
        "required": ["name"],
    }
    assert cap.risk_tier == "reversible"
    assert asyncio.run(cap.fn(name="SAM")) == {"message": "hello SAM"}


def test_capability_decorator_accepts_explicit_parameters_override():
    capability = CapabilityRegistry("demo")

    @capability.capability("raw", description="Bypasses inference.", parameters={"type": "object", "properties": {}})
    async def raw(**kwargs):
        return kwargs

    assert capability.all()[0].parameters == {"type": "object", "properties": {}}


def test_easy_descriptor_builds_a_valid_plugin_descriptor():
    capability = CapabilityRegistry("demo")

    @capability.capability("ping", description="Ping.")
    async def ping() -> dict:
        return {"ok": True}

    descriptor = easy_descriptor(
        id="demo_plugin", name="Demo", version="0.1.0",
        description="A demo plugin.", capabilities=capability,
    )
    assert isinstance(descriptor, PluginDescriptor)
    assert descriptor.id == "demo_plugin"
    assert [c.name for c in descriptor.capabilities] == ["demo.ping"]
    # Defaults are the same empty/no-op values a hand-written descriptor uses:
    assert descriptor.depends_on == []
    assert descriptor.permissions.network_access is False


def test_easy_descriptor_still_validates_like_a_hand_built_one():
    capability = CapabilityRegistry("demo")

    @capability.capability("ping", description="Ping.")
    async def ping() -> dict:
        return {"ok": True}

    with pytest.raises(PluginValidationError):
        easy_descriptor(id="Not Snake Case", name="Demo", version="0.1.0",
                         description="x", capabilities=capability)
