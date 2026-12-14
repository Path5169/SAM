"""plugin_system.errors: exception hierarchy for plugin registration,
lifecycle, and invocation. Mirrors component_registry.ComponentRegistryError and
model_orchestrator.task_router.TaskRouterError's shared convention in
this codebase: fail loud and specific, name the plugin id and the exact
edge that broke, never swallow into a generic exception three layers
down.
"""
from __future__ import annotations


class PluginError(Exception):
    """Base class for every exception this package raises."""


class PluginValidationError(PluginError):
    """A PluginDescriptor (or one of its capabilities) failed structural
    validation at registration time -- same spirit as
    agent_system.registry.ToolValidationError."""


class PluginRegistryError(PluginError):
    """Duplicate id, missing/cyclic dependency, or a plugin referenced
    before it was registered."""


class PluginLifecycleError(PluginError):
    """A plugin's on_enable/on_disable hook raised, or enable/disable was
    called in an invalid state (e.g. disabling an already-disabled
    plugin's capabilities twice)."""


class PluginNotFoundError(PluginError):
    """Requested plugin id isn't registered."""
