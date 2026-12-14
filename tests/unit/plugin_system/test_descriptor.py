from __future__ import annotations

import pytest

from plugin_system.descriptor import (
    PluginCapability,
    PluginConfigSpec,
    PluginDescriptor,
    PluginMetadata,
)
from plugin_system.errors import PluginValidationError


async def _noop(**kwargs):
    return {"ok": True}


def _cap(name="demo.research", **overrides) -> PluginCapability:
    defaults = dict(
        name=name,
        description="does a thing",
        parameters={"type": "object", "properties": {}},
        fn=_noop,
    )
    defaults.update(overrides)
    return PluginCapability(**defaults)


def _meta(**overrides) -> PluginMetadata:
    defaults = dict(name="Demo Plugin", version="0.1.0", description="a demo plugin")
    defaults.update(overrides)
    return PluginMetadata(**defaults)


def test_valid_descriptor_constructs():
    d = PluginDescriptor(id="demo", metadata=_meta(), capabilities=[_cap()])
    assert d.id == "demo"
    assert len(d.capabilities) == 1


@pytest.mark.parametrize("bad_id", ["Demo", "1demo", "demo-plugin", "demo plugin", ""])
def test_bad_id_rejected(bad_id):
    with pytest.raises(PluginValidationError):
        PluginDescriptor(id=bad_id, metadata=_meta())


def test_missing_metadata_name_rejected():
    with pytest.raises(PluginValidationError):
        PluginDescriptor(id="demo", metadata=_meta(name=""))


def test_capability_without_namespace_rejected():
    with pytest.raises(PluginValidationError):
        PluginDescriptor(id="demo", metadata=_meta(), capabilities=[_cap(name="research")])


def test_duplicate_capability_name_rejected():
    with pytest.raises(PluginValidationError):
        PluginDescriptor(
            id="demo", metadata=_meta(),
            capabilities=[_cap(name="demo.research"), _cap(name="demo.research")],
        )


def test_multiple_namespaces_rejected():
    with pytest.raises(PluginValidationError):
        PluginDescriptor(
            id="demo", metadata=_meta(),
            capabilities=[_cap(name="demo.research"), _cap(name="other.publish")],
        )


def test_capability_bad_parameters_rejected():
    with pytest.raises(PluginValidationError):
        PluginDescriptor(
            id="demo", metadata=_meta(),
            capabilities=[_cap(parameters={"not": "a schema"})],
        )


def test_capability_non_callable_fn_rejected():
    with pytest.raises(PluginValidationError):
        PluginDescriptor(id="demo", metadata=_meta(), capabilities=[_cap(fn="not callable")])


def test_self_dependency_rejected():
    with pytest.raises(PluginValidationError):
        PluginDescriptor(id="demo", metadata=_meta(), depends_on=["demo"])


def test_config_spec_missing_required():
    spec = PluginConfigSpec(env_prefix="SAM_DEMO", required_keys=("API_KEY",))
    assert spec.missing_required({}) == ["SAM_DEMO_API_KEY"]
    assert spec.missing_required({"SAM_DEMO_API_KEY": "x"}) == []


def test_config_spec_no_prefix():
    spec = PluginConfigSpec(required_keys=("FOO",))
    assert spec.missing_required({}) == ["FOO"]
