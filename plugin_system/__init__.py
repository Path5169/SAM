"""
plugin_system: SAM Core's plugin/specialization layer.

One running SAM process; specializations (YouTube Studio, and later
Instagram/WhatsApp/Discord/browser-automation/device-control/...) are
declared as PluginDescriptors, discovered from a configurable directory
(dev mode: <repo root>/plugins), individually enabled/disabled at
runtime, and expose their capabilities through the SAME
agent_system.registry.ToolRegistry every built-in tool already uses --
so "one SAM app with toggleable specializations" and "eventually one
.exe" are both true without ever needing a second executable per
specialization. See docs/plugins/PLUGIN_AND_PACKAGING_READINESS.md for the design
note this slice was built against, and config/app_paths.py for the
dev/frozen path abstraction that keeps plugin discovery correct in
both modes.

Public surface:
    PluginDescriptor, PluginMetadata, PluginCapability, PluginConfigSpec,
    PluginPermissions, PluginHealth, PluginHealthStatus, PluginContext
        -- the declaration contract a plugin implements (descriptor.py)
    PluginManager
        -- register/enable/disable/health/status (manager.py)
    discover_plugins
        -- filesystem discovery (discovery.py)
    bootstrap_plugins
        -- single call tying config + discovery + manager together
           (bootstrap.py)
    PluginError and subclasses
        -- exception hierarchy (errors.py)
"""
from __future__ import annotations

from .bootstrap import bootstrap_plugins
from .descriptor import (
    PluginCapability,
    PluginConfigSpec,
    PluginContext,
    PluginDescriptor,
    PluginHealth,
    PluginHealthStatus,
    PluginMetadata,
    PluginPermissions,
)
from .discovery import discover_plugins
from .easy import CapabilityRegistry, easy_descriptor
from .errors import (
    PluginError,
    PluginLifecycleError,
    PluginNotFoundError,
    PluginRegistryError,
    PluginValidationError,
)
from .manager import PluginManager, PluginRecord
from .schema import PluginSchemaError, schema_from_signature
from .scaffold import scaffold_plugin

__all__ = [
    "bootstrap_plugins",
    "discover_plugins",
    "PluginCapability",
    "PluginConfigSpec",
    "PluginContext",
    "PluginDescriptor",
    "PluginHealth",
    "PluginHealthStatus",
    "PluginMetadata",
    "PluginPermissions",
    "PluginManager",
    "PluginRecord",
    "PluginError",
    "PluginLifecycleError",
    "PluginNotFoundError",
    "PluginRegistryError",
    "PluginValidationError",
    # Low-boilerplate authoring path (easy.py) and scaffolding (scaffold.py):
    "CapabilityRegistry",
    "easy_descriptor",
    "schema_from_signature",
    "PluginSchemaError",
    "scaffold_plugin",
]
