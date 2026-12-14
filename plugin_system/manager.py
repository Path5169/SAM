"""
plugin_system/manager.py

PluginManager: the thing SAM Core actually talks to. Discovers/holds
PluginDescriptors, resolves dependency order the same way
component_registry.ComponentRegistry does for components (Kahn's-algorithm
topological sort, same failure-mode conventions), and owns the runtime
state a static descriptor deliberately doesn't (enabled/disabled,
health, when it was last toggled).

Boundary this enforces, on purpose: PluginManager NEVER constructs an
component. It receives already-built component instances (from whatever built
them -- component_registry.ComponentRegistry in this codebase) and hands the
ones a plugin declared via requires_components into that plugin's
PluginContext. This keeps "one-time construction of the biological
component graph" and "runtime-toggleable specializations" as two separate
concerns that happen to sit next to each other, not one system quietly
growing to do both.

Capability wiring: enabling a plugin registers each PluginCapability as
a real agent_system.registry.ToolSpec into the shared ToolRegistry.
SAM's LLM/agent layer therefore never has a special case for "this tool
came from a plugin" -- it calls registry.invoke("youtube.publish", ...)
exactly the way it calls any built-in tool. Disabling a plugin
unregisters those same tools, which is what makes "OFF means the model
cannot even see this capability, let alone use it" true structurally
instead of by convention.
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from .descriptor import (
    PluginCapability,
    PluginContext,
    PluginDescriptor,
    PluginHealth,
    PluginHealthStatus,
)
from .errors import (
    PluginLifecycleError,
    PluginNotFoundError,
    PluginRegistryError,
)

_log = logging.getLogger("sam.plugin_system.manager")


@dataclass
class PluginRecord:
    descriptor: PluginDescriptor
    enabled: bool = False
    health: PluginHealth = field(
        default_factory=lambda: PluginHealth(PluginHealthStatus.UNKNOWN)
    )
    last_toggled_at: Optional[float] = None
    # Names actually pushed into ToolRegistry, tracked separately from
    # descriptor.capabilities so disable() unregisters exactly what
    # enable() registered even if the descriptor mutated in between
    # (it shouldn't, but this is cheap insurance against exactly the
    # kind of drift bug a set-difference would silently mask).
    registered_tool_names: list[str] = field(default_factory=list)


class PluginManager:
    def __init__(self, *, tool_registry: Any, components: Optional[dict[str, Any]] = None) -> None:
        """
        tool_registry: an agent_system.registry.ToolRegistry instance
                       (or anything exposing the same
                       register(ToolSpec)/unregister(name) contract --
                       kept as a plain Any so this module doesn't need
                       to import agent_system just to type-hint it,
                       matching how ToolSpec itself avoids importing
                       specific tool implementations).
        components:        already-built component instances, id -> instance
                       (e.g. the dict component_registry.ComponentRegistry.
                       instances() returns after build_all()). Optional
                       because a PluginManager used only for
                       registration/inspection (tests, a dashboard
                       query) doesn't need a live application behind it.
        """
        self._tool_registry = tool_registry
        self._components = components or {}
        self._records: dict[str, PluginRecord] = {}

    # registration

    def register(self, descriptor: PluginDescriptor) -> None:
        if descriptor.id in self._records:
            raise PluginRegistryError(
                f"plugin {descriptor.id!r} registered twice -- if this is an "
                f"intentional replacement, unregister the old one first"
            )
        for dep in (*descriptor.depends_on, *descriptor.optional_deps):
            pass  # existence checked lazily at enable time, not here --
            # a plugin should be able to register in any order (same
            # reasoning component_registry defers dependency validation to
            # build_all(), not register()).
        self._records[descriptor.id] = PluginRecord(descriptor=descriptor)
        _log.info("plugin registered: id=%s version=%s", descriptor.id, descriptor.metadata.version)

    def register_many(self, descriptors: list[PluginDescriptor]) -> None:
        for d in descriptors:
            self.register(d)

    def unregister(self, plugin_id: str) -> None:
        record = self._records.get(plugin_id)
        if record is None:
            return
        if record.enabled:
            self.disable(plugin_id)
        del self._records[plugin_id]

    # ordering

    def _dependency_order(self, plugin_ids: list[str]) -> list[str]:
        """Topological sort restricted to the requested ids plus their
        hard dependencies, mirroring component_registry._topological_order's
        Kahn's-algorithm shape and error style exactly (same reasoning:
        one consistent "how does this codebase order a dependency graph"
        pattern, not a second one invented here)."""
        closure: set[str] = set()

        def _walk(pid: str) -> None:
            if pid in closure:
                return
            record = self._records.get(pid)
            if record is None:
                raise PluginRegistryError(
                    f"plugin {pid!r} requested but never registered"
                )
            closure.add(pid)
            for dep in record.descriptor.depends_on:
                if dep not in self._records:
                    raise PluginRegistryError(
                        f"plugin {pid!r} declares hard dependency on {dep!r}, "
                        f"which is not registered. Either register {dep!r} or "
                        f"move it to optional_deps."
                    )
                _walk(dep)

        for pid in plugin_ids:
            _walk(pid)

        in_degree = {pid: 0 for pid in closure}
        edges: dict[str, list[str]] = {pid: [] for pid in closure}
        for pid in closure:
            for dep in self._records[pid].descriptor.depends_on:
                edges[dep].append(pid)
                in_degree[pid] += 1

        ready = sorted([pid for pid, deg in in_degree.items() if deg == 0])
        order: list[str] = []
        while ready:
            current = ready.pop(0)
            order.append(current)
            for nxt in sorted(edges[current]):
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    ready.append(nxt)

        if len(order) != len(closure):
            remaining = closure - set(order)
            raise PluginRegistryError(
                f"dependency cycle detected among plugins: {sorted(remaining)}"
            )
        return order

    # enable/disable

    def enable(self, plugin_id: str, *, env: Optional[dict[str, str]] = None) -> PluginHealth:
        """Enables plugin_id and every hard dependency not already
        enabled, in dependency order. Returns plugin_id's own resulting
        health. Raises rather than partially enabling: if any plugin in
        the chain fails config validation, component-availability checks,
        or its on_enable hook, everything this call enabled (including
        earlier plugins in the same chain) is rolled back via disable(),
        so a failed enable() never leaves a half-wired plugin sitting in
        ToolRegistry.
        """
        env = os.environ if env is None else env
        order = self._dependency_order([plugin_id])
        to_enable = [pid for pid in order if not self._records[pid].enabled]

        enabled_this_call: list[str] = []
        try:
            for pid in to_enable:
                self._enable_one(pid, env=env)
                enabled_this_call.append(pid)
        except Exception:
            for pid in reversed(enabled_this_call):
                try:
                    self.disable(pid)
                except Exception:
                    _log.exception("rollback disable failed for %s after a failed enable() chain", pid)
            raise

        return self._records[plugin_id].health

    def _enable_one(self, plugin_id: str, *, env: dict[str, str]) -> None:
        record = self._records[plugin_id]
        desc = record.descriptor

        missing = desc.config.missing_required(env)
        if missing:
            raise PluginLifecycleError(
                f"plugin {plugin_id!r}: missing required config: {missing}"
            )

        missing_components = [oid for oid in desc.requires_components if oid not in self._components]
        if missing_components:
            raise PluginLifecycleError(
                f"plugin {plugin_id!r}: requires component(s) {missing_components} "
                f"which are not built/available. A plugin never builds an "
                f"component itself -- ensure component_registry built it first."
            )

        for dep in desc.depends_on:
            if not self._records[dep].enabled:
                raise PluginLifecycleError(
                    f"plugin {plugin_id!r}: hard dependency {dep!r} is not "
                    f"enabled (this should not happen if enable() computed "
                    f"dependency order correctly -- treat as a bug)"
                )

        prefix = desc.config.env_prefix
        resolved_config = {
            key: env[f"{prefix}_{key}" if prefix else key]
            for key in (*desc.config.required_keys, *desc.config.optional_keys)
            if (f"{prefix}_{key}" if prefix else key) in env
        }

        components_for_plugin = {oid: self._components[oid] for oid in desc.requires_components}
        ctx = PluginContext(
            plugin_id=plugin_id,
            config=resolved_config,
            tool_registry=self._tool_registry,
            components=components_for_plugin,
        )

        registered: list[str] = []
        try:
            for cap in desc.capabilities:
                self._tool_registry.register(_capability_to_tool_spec(cap), replace=True)
                registered.append(cap.name)

            if desc.on_enable is not None:
                desc.on_enable(ctx)
        except Exception as e:
            for name in registered:
                self._tool_registry.unregister(name)
            raise PluginLifecycleError(f"plugin {plugin_id!r} failed to enable: {e!r}") from e

        record.registered_tool_names = registered
        record.enabled = True
        record.last_toggled_at = time.time()
        record.health = self._run_health_check(record, ctx)
        _log.info("plugin enabled: id=%s capabilities=%s", plugin_id, registered)

    def disable(self, plugin_id: str) -> None:
        record = self._records.get(plugin_id)
        if record is None:
            raise PluginNotFoundError(f"plugin {plugin_id!r} not registered")
        if not record.enabled:
            return

        dependents = [
            pid for pid, r in self._records.items()
            if r.enabled and plugin_id in r.descriptor.depends_on
        ]
        if dependents:
            raise PluginLifecycleError(
                f"cannot disable {plugin_id!r}: still required by enabled "
                f"plugin(s) {dependents} -- disable those first"
            )

        desc = record.descriptor
        ctx = PluginContext(
            plugin_id=plugin_id,
            config={},
            tool_registry=self._tool_registry,
            components={oid: self._components[oid] for oid in desc.requires_components if oid in self._components},
        )
        if desc.on_disable is not None:
            try:
                desc.on_disable(ctx)
            except Exception:
                _log.exception("plugin %s on_disable hook raised -- continuing teardown anyway", plugin_id)

        for name in record.registered_tool_names:
            self._tool_registry.unregister(name)

        record.registered_tool_names = []
        record.enabled = False
        record.last_toggled_at = time.time()
        record.health = PluginHealth(PluginHealthStatus.DISABLED)
        _log.info("plugin disabled: id=%s", plugin_id)

    # health/status

    def _run_health_check(self, record: PluginRecord, ctx: PluginContext) -> PluginHealth:
        desc = record.descriptor
        if desc.health_check is None:
            return PluginHealth(PluginHealthStatus.HEALTHY, detail="no health_check declared; assumed healthy while enabled")
        try:
            return desc.health_check(ctx)
        except Exception as e:
            return PluginHealth(PluginHealthStatus.UNHEALTHY, detail=f"health_check raised: {e!r}")

    def health(self, plugin_id: str) -> PluginHealth:
        record = self._records.get(plugin_id)
        if record is None:
            raise PluginNotFoundError(f"plugin {plugin_id!r} not registered")
        if not record.enabled:
            return record.health if record.health.status == PluginHealthStatus.DISABLED else PluginHealth(PluginHealthStatus.UNKNOWN)
        ctx = PluginContext(
            plugin_id=plugin_id,
            config={},
            tool_registry=self._tool_registry,
            components={oid: self._components[oid] for oid in record.descriptor.requires_components if oid in self._components},
        )
        record.health = self._run_health_check(record, ctx)
        return record.health

    def status(self) -> list[dict[str, Any]]:
        """One row per registered plugin -- the shape a future dashboard
        panel (extending ComponentPulseRail's existing per-component pattern)
        would render directly."""
        rows = []
        for pid, record in sorted(self._records.items()):
            rows.append({
                "id": pid,
                "name": record.descriptor.metadata.name,
                "version": record.descriptor.metadata.version,
                "enabled": record.enabled,
                "health": record.health.status.value,
                "capabilities": [c.name for c in record.descriptor.capabilities],
                "last_toggled_at": record.last_toggled_at,
            })
        return rows

    def get(self, plugin_id: str) -> PluginRecord:
        record = self._records.get(plugin_id)
        if record is None:
            raise PluginNotFoundError(f"plugin {plugin_id!r} not registered")
        return record

    def is_enabled(self, plugin_id: str) -> bool:
        return self.get(plugin_id).enabled

    def enable_from_config(self, enabled_ids: tuple[str, ...], *, env: Optional[dict[str, str]] = None) -> None:
        """Convenience for startup: enable exactly the plugin ids named
        in SAMConfig.enabled_plugins, in the order dependencies require.
        Unknown ids are reported together (not one at a time) so a typo
        in an env var doesn't require multiple restart-fix-restart
        cycles to discover every mistake."""
        unknown = [pid for pid in enabled_ids if pid not in self._records]
        if unknown:
            raise PluginNotFoundError(
                f"SAM_ENABLED_PLUGINS names unregistered plugin id(s): {unknown} "
                f"(registered: {sorted(self._records)})"
            )
        for pid in enabled_ids:
            if not self._records[pid].enabled:
                self.enable(pid, env=env)


def _capability_to_tool_spec(cap: PluginCapability):
    # Deferred import: plugin_system must not require agent_system to be
    # importable just to define descriptors/tests that never touch a
    # real ToolRegistry (mirrors how descriptor.py never imports
    # agent_system at all).
    from agent_system.registry import ToolSpec

    return ToolSpec(
        name=cap.name,
        description=cap.description,
        parameters=cap.parameters,
        fn=cap.fn,
        origin="plugin",
        risk_tier=cap.risk_tier,
        owner_agent=None,
    )
