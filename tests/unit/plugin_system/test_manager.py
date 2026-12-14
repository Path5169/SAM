from __future__ import annotations

import pytest

from agent_system.registry import ToolRegistry
from plugin_system.descriptor import (
    PluginCapability,
    PluginConfigSpec,
    PluginContext,
    PluginDescriptor,
    PluginHealth,
    PluginHealthStatus,
    PluginMetadata,
)
from plugin_system.errors import (
    PluginLifecycleError,
    PluginNotFoundError,
    PluginRegistryError,
)
from plugin_system.manager import PluginManager


async def _research(**kwargs):
    return {"trends": []}


async def _publish(**kwargs):
    return {"published": True}


def _meta(name="Demo Plugin") -> PluginMetadata:
    return PluginMetadata(name=name, version="0.1.0", description="a demo plugin")


def _basic_descriptor(plugin_id="demo", **overrides) -> PluginDescriptor:
    defaults = dict(
        id=plugin_id,
        metadata=_meta(),
        capabilities=[
            PluginCapability(
                name=f"{plugin_id}.research",
                description="research something",
                parameters={"type": "object", "properties": {}},
                fn=_research,
            ),
        ],
    )
    defaults.update(overrides)
    return PluginDescriptor(**defaults)


# registration

def test_register_and_status():
    mgr = PluginManager(tool_registry=ToolRegistry())
    mgr.register(_basic_descriptor())
    rows = mgr.status()
    assert len(rows) == 1
    assert rows[0]["id"] == "demo"
    assert rows[0]["enabled"] is False
    assert rows[0]["health"] == "unknown"


def test_double_register_rejected():
    mgr = PluginManager(tool_registry=ToolRegistry())
    mgr.register(_basic_descriptor())
    with pytest.raises(PluginRegistryError):
        mgr.register(_basic_descriptor())


def test_unregister_unknown_is_noop():
    mgr = PluginManager(tool_registry=ToolRegistry())
    mgr.unregister("nope")  # should not raise


# enable/disable

def test_enable_registers_capabilities_in_tool_registry():
    registry = ToolRegistry()
    mgr = PluginManager(tool_registry=registry)
    mgr.register(_basic_descriptor())

    health = mgr.enable("demo")

    assert mgr.is_enabled("demo")
    assert registry.get("demo.research") is not None
    assert health.status == PluginHealthStatus.HEALTHY


def test_disable_unregisters_capabilities():
    registry = ToolRegistry()
    mgr = PluginManager(tool_registry=registry)
    mgr.register(_basic_descriptor())
    mgr.enable("demo")

    mgr.disable("demo")

    assert not mgr.is_enabled("demo")
    assert registry.get("demo.research") is None


def test_disable_unknown_plugin_raises():
    mgr = PluginManager(tool_registry=ToolRegistry())
    with pytest.raises(PluginNotFoundError):
        mgr.disable("nope")


def test_disable_already_disabled_is_noop():
    mgr = PluginManager(tool_registry=ToolRegistry())
    mgr.register(_basic_descriptor())
    mgr.disable("demo")  # never enabled -- should not raise


def test_enable_missing_required_config_raises_and_does_not_register_tools():
    registry = ToolRegistry()
    mgr = PluginManager(tool_registry=registry)
    mgr.register(_basic_descriptor(
        config=PluginConfigSpec(env_prefix="SAM_DEMO", required_keys=("API_KEY",)),
    ))

    with pytest.raises(PluginLifecycleError):
        mgr.enable("demo", env={})

    assert registry.get("demo.research") is None
    assert not mgr.is_enabled("demo")


def test_enable_with_required_config_present_succeeds():
    registry = ToolRegistry()
    mgr = PluginManager(tool_registry=registry)
    mgr.register(_basic_descriptor(
        config=PluginConfigSpec(env_prefix="SAM_DEMO", required_keys=("API_KEY",)),
    ))

    mgr.enable("demo", env={"SAM_DEMO_API_KEY": "secret"})

    assert mgr.is_enabled("demo")


def test_enable_missing_required_component_raises():
    mgr = PluginManager(tool_registry=ToolRegistry(), components={})
    mgr.register(_basic_descriptor(requires_components=["model_orchestrator"]))

    with pytest.raises(PluginLifecycleError):
        mgr.enable("demo")


def test_enable_with_required_component_present_succeeds_and_context_carries_it():
    seen = {}

    async def on_enable_capture(ctx: PluginContext):
        seen["components"] = ctx.components

    mgr = PluginManager(tool_registry=ToolRegistry(), components={"model_orchestrator": object()})
    descriptor = _basic_descriptor(
        requires_components=["model_orchestrator"],
        on_enable=lambda ctx: seen.update(components=ctx.components),
    )
    mgr.register(descriptor)

    mgr.enable("demo")

    assert "model_orchestrator" in seen["components"]


def test_on_enable_failure_rolls_back_tool_registration():
    registry = ToolRegistry()

    def failing_on_enable(ctx):
        raise RuntimeError("boom")

    mgr = PluginManager(tool_registry=registry)
    mgr.register(_basic_descriptor(on_enable=failing_on_enable))

    with pytest.raises(PluginLifecycleError):
        mgr.enable("demo")

    assert registry.get("demo.research") is None
    assert not mgr.is_enabled("demo")


# dependencies

def test_enable_pulls_in_hard_dependency_first():
    mgr = PluginManager(tool_registry=ToolRegistry())
    mgr.register(_basic_descriptor("base"))
    mgr.register(_basic_descriptor("addon", depends_on=["base"]))

    mgr.enable("addon")

    assert mgr.is_enabled("base")
    assert mgr.is_enabled("addon")


def test_enable_unregistered_hard_dependency_raises():
    mgr = PluginManager(tool_registry=ToolRegistry())
    mgr.register(_basic_descriptor("addon", depends_on=["missing_base"]))

    with pytest.raises(PluginRegistryError):
        mgr.enable("addon")


def test_dependency_cycle_detected():
    mgr = PluginManager(tool_registry=ToolRegistry())
    mgr.register(_basic_descriptor("a", depends_on=["b"]))
    mgr.register(_basic_descriptor("b", depends_on=["a"]))

    with pytest.raises(PluginRegistryError):
        mgr.enable("a")


def test_cannot_disable_dependency_while_dependent_enabled():
    mgr = PluginManager(tool_registry=ToolRegistry())
    mgr.register(_basic_descriptor("base"))
    mgr.register(_basic_descriptor("addon", depends_on=["base"]))
    mgr.enable("addon")

    with pytest.raises(PluginLifecycleError):
        mgr.disable("base")

    # disabling the dependent first, then the base, works fine
    mgr.disable("addon")
    mgr.disable("base")
    assert not mgr.is_enabled("base")


# health

def test_custom_health_check_used():
    def health_check(ctx):
        return PluginHealth(PluginHealthStatus.DEGRADED, detail="missing oauth token")

    mgr = PluginManager(tool_registry=ToolRegistry())
    mgr.register(_basic_descriptor(health_check=health_check))
    mgr.enable("demo")

    h = mgr.health("demo")
    assert h.status == PluginHealthStatus.DEGRADED
    assert "oauth" in h.detail


def test_health_check_exception_reported_unhealthy_not_raised():
    def broken_health_check(ctx):
        raise RuntimeError("kaboom")

    mgr = PluginManager(tool_registry=ToolRegistry())
    mgr.register(_basic_descriptor(health_check=broken_health_check))
    mgr.enable("demo")

    h = mgr.health("demo")
    assert h.status == PluginHealthStatus.UNHEALTHY


def test_health_of_disabled_plugin_is_disabled_status():
    mgr = PluginManager(tool_registry=ToolRegistry())
    mgr.register(_basic_descriptor())
    mgr.enable("demo")
    mgr.disable("demo")

    h = mgr.health("demo")
    assert h.status == PluginHealthStatus.DISABLED


# config-driven startup

def test_enable_from_config_unknown_id_raises():
    mgr = PluginManager(tool_registry=ToolRegistry())
    mgr.register(_basic_descriptor())

    with pytest.raises(PluginNotFoundError):
        mgr.enable_from_config(("demo", "does_not_exist"))


def test_enable_from_config_enables_all_named():
    mgr = PluginManager(tool_registry=ToolRegistry())
    mgr.register(_basic_descriptor("one"))
    mgr.register(_basic_descriptor("two"))

    mgr.enable_from_config(("one", "two"))

    assert mgr.is_enabled("one")
    assert mgr.is_enabled("two")


# namespace isolation

def test_disabled_plugin_capability_not_invokable_via_shared_registry():
    registry = ToolRegistry()
    mgr = PluginManager(tool_registry=registry)
    mgr.register(_basic_descriptor())
    mgr.enable("demo")
    mgr.disable("demo")

    assert registry.resolve("demo.research") is None

def test_plugin_capabilities_are_marked_as_plugin_origin():
    registry = ToolRegistry()
    mgr = PluginManager(tool_registry=registry)
    mgr.register(_basic_descriptor())
    mgr.enable("demo")
    assert registry.get("demo.research").origin == "plugin"
