"""
plugin_system/easy.py

The low-boilerplate path for writing a SAM plugin: plain, type-hinted
functions decorated with `@capability.capability(...)`, collected
automatically into the `PluginDescriptor` that plugin_system already
requires -- instead of hand-writing a `PluginCapability(...)` entry (with a
hand-written JSON-Schema dict) for every capability, separately from the
function itself.

This does not replace `PluginDescriptor`/`PluginCapability` or change
anything downstream -- discovery, `PluginManager`, `ToolRegistry` all work
exactly as before. A plugin written this way still ends with a module-level
`PLUGIN: PluginDescriptor`, the same contract `discovery.py` has always
required.

Minimal example (see plugins/youtube_studio/plugin.py for a complete,
real one):

    from plugin_system.easy import CapabilityRegistry, easy_descriptor

    capability = CapabilityRegistry("youtube")

    @capability.capability("research", description="Research trend signals for a topic.")
    async def research(topic: str, geo: str = "IN", limit: int = 10) -> dict:
        ...

    PLUGIN = easy_descriptor(
        id="youtube_studio",
        name="YouTube Studio",
        version="0.2.0",
        description="Modular YouTube research, content production, analytics, and official publishing.",
        capabilities=capability,
    )

`python -m plugin_system.scaffold new <name>` generates a plugin.py in
exactly this shape, so a brand-new plugin doesn't require copying and
hand-editing an existing one.
"""
from __future__ import annotations

from typing import Callable, Optional, Union

from .descriptor import (
    PluginCapability, PluginConfigSpec, PluginDescriptor, PluginMetadata,
    PluginPermissions,
)
from .schema import schema_from_signature


class CapabilityRegistry:
    """Collects capabilities declared with `@capability.capability(...)`
    inside one plugin module. One instance per plugin; `namespace` is fixed
    at construction (e.g. "youtube") and prefixed onto every action name,
    matching `PluginDescriptor`'s existing one-namespace-per-plugin rule.
    """

    def __init__(self, namespace: str):
        self.namespace = namespace
        self._capabilities: list[PluginCapability] = []

    def capability(
        self,
        action: str,
        *,
        description: str,
        risk_tier: str = "reversible",
        parameters: Optional[dict] = None,
    ) -> Callable[[Callable], Callable]:
        """Decorator. `action` is the unqualified name (e.g. "research"
        registers as "<namespace>.research"). The JSON-Schema `parameters`
        object is inferred from the function's type hints; pass `parameters`
        explicitly to override that for a signature schema.py can't infer
        (or don't want inferred).
        """
        def decorator(fn: Callable) -> Callable:
            schema = parameters if parameters is not None else schema_from_signature(fn)
            self._capabilities.append(
                PluginCapability(f"{self.namespace}.{action}", description, schema, fn, risk_tier)
            )
            return fn
        return decorator

    def all(self) -> list[PluginCapability]:
        return list(self._capabilities)

    def __len__(self) -> int:
        return len(self._capabilities)

    def __iter__(self):
        return iter(self._capabilities)


def easy_descriptor(
    *,
    id: str,
    name: str,
    version: str,
    description: str,
    capabilities: Union[CapabilityRegistry, list],
    author: str = "SAM",
    env_prefix: str = "",
    required_keys: tuple = (),
    optional_keys: tuple = (),
    depends_on: Optional[list] = None,
    optional_deps: Optional[list] = None,
    requires_components: Optional[list] = None,
    permissions: Optional[PluginPermissions] = None,
    on_enable: Optional[Callable] = None,
    on_disable: Optional[Callable] = None,
    health_check: Optional[Callable] = None,
) -> PluginDescriptor:
    """Builds a `PluginDescriptor` with sane empty defaults for everything
    except id/name/version/description/capabilities, so a minimal plugin
    doesn't need to spell out `PluginConfigSpec()`, `PluginPermissions()`,
    empty dependency lists, etc. by hand every time. Every field
    `PluginDescriptor` supports is still reachable here -- this only removes
    the need to state the defaults.
    """
    caps = capabilities.all() if isinstance(capabilities, CapabilityRegistry) else list(capabilities)
    return PluginDescriptor(
        id=id,
        metadata=PluginMetadata(name=name, version=version, description=description, author=author),
        capabilities=caps,
        config=PluginConfigSpec(env_prefix=env_prefix, required_keys=required_keys, optional_keys=optional_keys),
        permissions=permissions or PluginPermissions(),
        depends_on=depends_on or [],
        optional_deps=optional_deps or [],
        requires_components=requires_components or [],
        on_enable=on_enable,
        on_disable=on_disable,
        health_check=health_check,
    )
