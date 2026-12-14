"""
plugin_system/bootstrap.py

Single entry point for turning the plugin system on, matching
agent_system.integration.bootstrap_agent_system's own "one function,
call it once, after the things it needs already exist" shape -- same
reason: isolated, reviewable, trivially revertible wiring rather than
hand-editing compose.py/main.py's existing boot sequence directly.

Call this AFTER both of these already exist:
  1. component_registry.ComponentRegistry.build_all() (or compose.py's existing
     construction path) -- so real component instances are available for
     any plugin that declares requires_components.
  2. agent_system.integration.bootstrap_agent_system(...) -- so a real
     ToolRegistry exists for plugin capabilities to register into.

    from component_registry.registry import ComponentRegistry
    from agent_system.integration import bootstrap_agent_system
    from plugin_system.bootstrap import bootstrap_plugins
    from config.sam_config import load_config

    cfg = load_config()
    component_registry = ComponentRegistry()
    component_registry.register_many(CORE_COMPONENTS)
    built = component_registry.build_all()

    agent_wiring = bootstrap_agent_system(built["brain"].instance, actuation_core=...)

    plugin_manager = bootstrap_plugins(
        cfg,
        tool_registry=agent_wiring["registry"],
        components=component_registry.instances(),
    )

Wired in as of Slice 5: `application/composition/compose_tiers.py`'s
`_compose_plugins()` calls this exact function, right after
`_compose_agent_system()` builds the real `ToolRegistry` above.
See REFACTOR_NOTES_2026-09-02_slice5.md for the wiring itself; nothing
in this module changed to make that true -- the call shape below is
still the real one `_compose_plugins()` uses. Zero plugins are enabled
by default (SAM_ENABLED_PLUGINS empty), so a normal boot still pays
nothing for this being wired in, consistent with "OFF means zero cost."
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from .manager import PluginManager

_log = logging.getLogger("sam.plugin_system.bootstrap")


def bootstrap_plugins(
    config: Any,
    *,
    tool_registry: Any,
    components: Optional[dict[str, Any]] = None,
) -> PluginManager:
    """
    config:        a config.sam_config.SAMConfig (or anything exposing
                   .plugins_dir and .enabled_plugins with the same
                   meaning -- kept as Any so this module doesn't force
                   a hard import-time dependency on sam_config just to
                   type-hint it).
    tool_registry: the shared agent_system.registry.ToolRegistry
                   returned by bootstrap_agent_system()["registry"].
    components:        already-built component instances (component_id -> instance).
                   Defaults to {} -- fine for plugins with no
                   requires_components; anything declaring one will fail
                   its enable() with a clear PluginLifecycleError if
                   the id isn't present, not a silent None.

    Returns the PluginManager with every discovered plugin registered
    and every id in config.enabled_plugins already enabled. Discovery
    failures for individual plugins are logged and skipped (see
    discovery.discover_plugins); a failure enabling one of the
    explicitly-requested ids in config.enabled_plugins DOES propagate
    -- the operator asked for it by name, so silently skipping it would
    hide a real misconfiguration instead of surfacing it.
    """
    from .discovery import discover_plugins

    manager = PluginManager(tool_registry=tool_registry, components=components or {})

    from config.app_paths import app_root, is_frozen

    # Search external/user plugins first in packaged mode so an updated
    # plugin can override the bundled default. In development there is only
    # the checked-in plugins/ tree, preserving the existing behavior.
    search_roots = [config.plugins_dir]
    builtin = app_root() / "plugins"
    if is_frozen() and builtin.resolve() != config.plugins_dir.resolve():
        search_roots.append(builtin)

    descriptors = discover_plugins(search_roots)
    for descriptor in descriptors:
        manager.register(descriptor)
    _log.info(
        "plugin_system: discovered %d plugin(s) under %s: %s",
        len(descriptors), config.plugins_dir, [d.id for d in descriptors],
    )

    if config.enabled_plugins:
        manager.enable_from_config(config.enabled_plugins)
        _log.info("plugin_system: enabled plugin(s): %s", list(config.enabled_plugins))
    else:
        _log.info("plugin_system: no plugins enabled (SAM_ENABLED_PLUGINS empty)")

    return manager
