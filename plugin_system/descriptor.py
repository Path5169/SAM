"""
plugin_system/descriptor.py

The declarative contract every SAM specialization (YouTube Studio today;
Instagram/WhatsApp/Discord/browser-automation/device-control later)
implements to become a plugin SAM Core can discover, enable, disable,
and query without knowing anything about its internals.

Deliberately modeled on two patterns that already exist and are already
proven in this codebase, rather than inventing a third shape:

  - component_registry.ComponentDescriptor (id, factory, depends_on,
    optional_deps) -- reused verbatim for the dependency-declaration
    fields, same field names, same semantics. A plugin can depend on
    other plugins the same way an component depends on other components.
  - api_registry's adapter pattern (declarative metadata + config +
    tests per pluggable backend) -- reused for the "describe yourself
    declaratively, don't hand-wire yourself into a giant function"
    philosophy.

What this adds beyond ComponentDescriptor, per the explicit requirement
this slice is built against (metadata, capabilities, configuration,
lifecycle, dependencies, permissions, enable/disable state,
health/status):

  metadata      -> PluginMetadata
  capabilities  -> list[PluginCapability]  (tool-shaped; each becomes
                   one agent_system.registry.ToolSpec when the plugin
                   is enabled, so SAM's LLM/tool layer never has a
                   special case for "this tool came from a plugin")
  config        -> PluginConfigSpec (env-var convention, following
                   config/sam_config.py's existing SAM_<SUBSYSTEM>_<KEY>
                   pattern)
  lifecycle     -> on_enable / on_disable / health_check callables
  dependencies  -> depends_on / optional_deps (plugin ids), plus
                   requires_components (component ids that must already be
                   built -- a plugin never constructs an component itself)
  permissions   -> PluginPermissions
  enable/disable state, health/status -> owned by PluginManager (see
                   manager.py), not by the descriptor itself -- a
                   descriptor is a static declaration, state belongs to
                   the thing managing a running process.

A plugin is NOT a 23rd biological component. It sits one layer above the
component graph: components are built once at boot by component_registry; plugins
are toggled at runtime by PluginManager and talk to already-built
components (e.g. model_orchestrator for every model they need) rather than
owning any model/component lifecycle themselves.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable, Optional

from .errors import PluginValidationError

# Same shape agent_system.registry.ToolFn already uses -- a plugin
# capability IS a tool, just described here before it's handed to
# ToolRegistry.register() at enable time.
CapabilityFn = Callable[..., Awaitable[Any]]

_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")


class PluginHealthStatus(str, Enum):
    """Mirrors the health vocabulary docs/architecture/ARCHITECTURE.md already
    uses per-component (e.g. "healthy" / "partial" / "unhealthy"), made
    queryable at runtime instead of only living in a checked-in report."""
    UNKNOWN = "unknown"       # never enabled, or health_check not yet run
    HEALTHY = "healthy"
    DEGRADED = "degraded"     # running, but some capability isn't usable
    UNHEALTHY = "unhealthy"   # enabled but not functioning
    DISABLED = "disabled"     # deliberately off


@dataclass(frozen=True)
class PluginHealth:
    status: PluginHealthStatus
    detail: str = ""
    # Free-form, e.g. {"youtube.publish": "no OAuth token configured"} --
    # lets a plugin report per-capability health without inventing a new
    # top-level status enum value for every partial-availability case.
    capability_notes: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class PluginMetadata:
    name: str                 # human-readable, e.g. "YouTube Studio"
    version: str               # semantic version string, e.g. "0.1.0"
    description: str
    author: str = "SAM"


@dataclass(frozen=True)
class PluginPermissions:
    """Descriptive, not (yet) enforced -- this is the declared permission
    surface a future policy layer (or a human reviewing what a plugin
    can touch before enabling it) reads. Enforcement is real, non-trivial
    future work, same honesty convention TaskRouterError's module
    docstring uses for capabilities that don't have a real backend yet:
    this records the surface, it does not pretend to gate it today.
    """
    network_access: bool = False
    filesystem_write: bool = False
    # e.g. ["YOUTUBE_API_KEY", "YOUTUBE_OAUTH_TOKEN"] -- names only,
    # never the values; actual secrets stay in env/config, never here.
    credentials_required: tuple[str, ...] = field(default_factory=tuple)
    # True for anything that acts on a real external account/service on
    # the user's behalf (publishing a video, sending a message) as
    # opposed to read-only research/generation. Kept as its own flag
    # rather than folded into network_access because it's a materially
    # different risk tier (matches agent_system.registry's risk_tier
    # convention of one explicit field per meaningfully-different risk,
    # not a single boolean doing double duty).
    external_side_effects: bool = False
    notes: str = ""


@dataclass(frozen=True)
class PluginConfigSpec:
    """Declares a plugin's env-var surface, following
    config/sam_config.py's existing SAM_<SUBSYSTEM>_<KEY> convention --
    a plugin does NOT get its own parallel config system.

    env_prefix: e.g. "SAM_YOUTUBE" -> keys are looked up as
                SAM_YOUTUBE_<KEY>.
    required_keys: keys that must resolve to a non-empty value before
                the plugin can be enabled (checked by PluginManager at
                enable time, before on_enable() runs -- a plugin should
                never see a partially-configured environment inside its
                own lifecycle hook).
    optional_keys: keys with defaults the plugin's own code applies;
                listed here only so `describe()` can show operators
                what's tunable without reading the plugin's source.
    """
    env_prefix: str = ""
    required_keys: tuple[str, ...] = field(default_factory=tuple)
    optional_keys: tuple[str, ...] = field(default_factory=tuple)

    def missing_required(self, env: dict[str, str]) -> list[str]:
        missing = []
        for key in self.required_keys:
            full = f"{self.env_prefix}_{key}" if self.env_prefix else key
            if not env.get(full):
                missing.append(full)
        return missing


@dataclass(frozen=True)
class PluginCapability:
    """One tool-shaped thing a plugin can do, e.g. "youtube.research".
    Structurally the same information agent_system.registry.ToolSpec
    needs -- PluginManager builds a real ToolSpec from this at enable
    time (see manager.py) rather than duplicating validation logic here.

    name:        dotted, namespaced by plugin, e.g. "youtube.publish".
                 Convention, not enforced by this dataclass -- enforced
                 once, in PluginDescriptor.__post_init__ below, so every
                 capability across every plugin is checked the same way.
    parameters:  JSON-Schema object, same contract as ToolSpec.parameters.
    risk_tier:   same vocabulary as agent_system.registry.RiskTier
                 ("read_only" | "reversible" | "destructive" |
                 "system_control") -- reused, not reinvented, so the
                 Planner's existing risk gate applies to plugin
                 capabilities with zero special-casing.
    """
    name: str
    description: str
    parameters: dict[str, Any]
    fn: CapabilityFn
    risk_tier: str = "reversible"


@dataclass
class PluginDescriptor:
    """The full declaration one plugin registers with PluginManager.

    id:              unique, e.g. "youtube_studio". Also the required
                     prefix for every capability name below
                     (id "youtube_studio" enforces "youtube_studio.*"
                     is NOT required -- see __post_init__; capabilities
                     use a shorter conventional namespace like
                     "youtube.*" for readability, id is the registry
                     key, not the tool-name prefix. What IS enforced:
                     every capability name in a given descriptor shares
                     the SAME namespace prefix as each other, so one
                     plugin can't silently register tools under someone
                     else's namespace.
    metadata:        PluginMetadata
    capabilities:    list[PluginCapability] -- becomes ToolSpecs at
                     enable time, unregistered at disable time.
    config:          PluginConfigSpec
    permissions:     PluginPermissions
    depends_on:      other plugin ids that must be enabled first (hard).
    optional_deps:   other plugin ids used if present, skipped if not.
    requires_components: component ids (from component_registry) that must already
                     be built before this plugin can be enabled -- e.g.
                     ["model_orchestrator"]. Checked, never built, by
                     PluginManager: a plugin is a consumer of components,
                     never their constructor.
    on_enable:       optional callable(PluginContext) -> None. Runs
                     AFTER config validation and AFTER capabilities are
                     registered into ToolRegistry -- so an on_enable
                     hook can assume both are already true.
    on_disable:      optional callable(PluginContext) -> None. Runs
                     BEFORE capabilities are unregistered -- so it can
                     still reach its own tools during teardown if
                     needed (e.g. to cancel an in-flight job).
    health_check:    optional callable(PluginContext) -> PluginHealth.
                     If omitted, PluginManager reports HEALTHY whenever
                     the plugin is enabled and UNKNOWN when it isn't
                     (an honest default, not a fabricated pass).
    """
    id: str
    metadata: PluginMetadata
    capabilities: list[PluginCapability] = field(default_factory=list)
    config: PluginConfigSpec = field(default_factory=PluginConfigSpec)
    permissions: PluginPermissions = field(default_factory=PluginPermissions)
    depends_on: list[str] = field(default_factory=list)
    optional_deps: list[str] = field(default_factory=list)
    requires_components: list[str] = field(default_factory=list)
    on_enable: Optional[Callable[["PluginContext"], None]] = None
    on_disable: Optional[Callable[["PluginContext"], None]] = None
    health_check: Optional[Callable[["PluginContext"], PluginHealth]] = None

    def __post_init__(self) -> None:
        if not _ID_RE.match(self.id):
            raise PluginValidationError(
                f"plugin id {self.id!r} must be lowercase snake_case "
                f"(match {_ID_RE.pattern!r})"
            )
        if not self.metadata.name or not self.metadata.description:
            raise PluginValidationError(
                f"plugin {self.id!r}: metadata.name and metadata.description "
                f"are required -- these are what a human enabling a plugin "
                f"list sees, not optional decoration"
            )

        namespaces = set()
        seen_names = set()
        for cap in self.capabilities:
            if "." not in cap.name:
                raise PluginValidationError(
                    f"plugin {self.id!r}: capability {cap.name!r} must be "
                    f"namespaced as 'namespace.action' (e.g. 'youtube.publish')"
                )
            if cap.name in seen_names:
                raise PluginValidationError(
                    f"plugin {self.id!r}: capability {cap.name!r} declared twice"
                )
            seen_names.add(cap.name)
            namespaces.add(cap.name.split(".", 1)[0])
            if not isinstance(cap.parameters, dict) or cap.parameters.get("type") != "object":
                raise PluginValidationError(
                    f"plugin {self.id!r}: capability {cap.name!r} parameters "
                    f"must be a JSON-Schema object"
                )
            if not callable(cap.fn):
                raise PluginValidationError(
                    f"plugin {self.id!r}: capability {cap.name!r} fn must be callable"
                )

        if len(namespaces) > 1:
            raise PluginValidationError(
                f"plugin {self.id!r}: capabilities span multiple namespaces "
                f"{sorted(namespaces)!r} -- one plugin, one tool namespace, "
                f"so it's always obvious at a glance which plugin owns a "
                f"given tool name"
            )

        if self.id in self.depends_on or self.id in self.optional_deps:
            raise PluginValidationError(f"plugin {self.id!r} cannot depend on itself")


@dataclass
class PluginContext:
    """What a plugin's lifecycle hooks receive. Deliberately narrow --
    a plugin gets exactly the collaborators it needs (its own resolved
    config, the shared tool registry, and, if it declared
    requires_components, those component instances) and nothing else. It never
    receives the raw ComponentRegistry or PluginManager themselves, so a
    plugin structurally cannot reach into another plugin's internals or
    rebuild an component -- the same "capability exposure, not internal
    access" boundary agent_system.ToolRegistry already enforces for
    tools in general.
    """
    plugin_id: str
    config: dict[str, str]           # resolved env values for this plugin
    tool_registry: Any               # agent_system.registry.ToolRegistry
    components: dict[str, Any]           # requires_components id -> built instance
    event_sink: Optional[Callable[[str, dict], None]] = None
