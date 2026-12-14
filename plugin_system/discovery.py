"""
plugin_system/discovery.py

Finds plugin packages on disk and loads their PluginDescriptor.

Directory shape (one subdirectory per plugin, matching how components
already sit one-directory-per-component under components/):

    <plugins_dir>/
        youtube_studio/
            plugin.py         <- must define PLUGIN: PluginDescriptor,
                                  or a get_descriptor() -> PluginDescriptor
                                  function (checked in that order)
            ... any other files the plugin needs ...
        instagram/
            plugin.py
        ...

Deliberately filesystem/import-based, not entry-point/setuptools-based:
this codebase's whole component-loading story (application/composition/
paths.py) is already "add a directory to sys.path, import a known
module name," so plugin discovery matches an existing, understood
pattern rather than introducing packaging machinery (setuptools entry
points) this project doesn't otherwise use. If a future packaged build
wants entry-point-based discovery instead, that's an additional
discovery strategy to add here, not a replacement for this one -- dev
mode should keep working exactly as-is either way.

Where plugins_dir comes from: config.app_paths.plugins_dir() (dev mode:
<repo root>/plugins; a future frozen build: a per-user directory OUTSIDE
the executable) -- see that module's docstring for the full reasoning.
This module just walks whatever directory it's given; it doesn't decide
where that directory is.
"""
from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path
from typing import Iterable, Optional

from .descriptor import PluginDescriptor
from .errors import PluginValidationError

_log = logging.getLogger("sam.plugin_system.discovery")


def discover_plugins(plugins_dir: Path | Iterable[Path]) -> list[PluginDescriptor]:
    """Scans plugins_dir for subdirectories containing plugin.py and
    returns every successfully-loaded PluginDescriptor. A single bad
    plugin (import error, missing PLUGIN, failed descriptor validation)
    is logged and skipped -- one broken third-party-style plugin must
    never prevent every other plugin (or SAM itself) from starting,
    same "degrade honestly, don't cascade-fail" convention
    scheduler_system's psutil-absent handling already established.
    """
    # Accept one directory for backward compatibility, or multiple search
    # roots for packaged SAM. In a frozen build the shipped/builtin plugins
    # live beside the executable while user-installed plugins live in the
    # per-user data directory. User plugins win by id, so an independently
    # updated plugin can replace a bundled default without changing SAM.exe.
    roots = [Path(plugins_dir)] if isinstance(plugins_dir, (str, Path)) else [Path(p) for p in plugins_dir]
    descriptors: list[PluginDescriptor] = []
    seen_ids: set[str] = set()

    for root in roots:
        if not root.is_dir():
            _log.info("plugin_system: plugins dir %s does not exist -- skipped", root)
            continue
        for entry in sorted(root.iterdir()):
            if not entry.is_dir() or entry.name.startswith((".", "_")):
                continue
            plugin_file = entry / "plugin.py"
            if not plugin_file.is_file():
                continue
            try:
                descriptor = _load_descriptor(entry.name, plugin_file, source_root=root)
            except Exception:
                _log.exception("plugin_system: failed to load plugin from %s -- skipped", plugin_file)
                continue
            if descriptor is None:
                _log.warning(
                    "plugin_system: %s defines neither PLUGIN nor get_descriptor() -- skipped",
                    plugin_file,
                )
                continue
            if descriptor.id in seen_ids:
                _log.warning(
                    "plugin_system: duplicate plugin id %r found under %s -- earlier search root wins",
                    descriptor.id, root,
                )
                continue
            seen_ids.add(descriptor.id)
            descriptors.append(descriptor)

    return descriptors


def _load_descriptor(dir_name: str, plugin_file: Path, *, source_root: Path | None = None) -> Optional[PluginDescriptor]:
    # Include the source root in the transient module name so a bundled
    # plugin and an external plugin with the same folder name cannot alias
    # each other in sys.modules during discovery.
    import hashlib
    root_key = str(source_root or plugin_file.parent.parent).encode("utf-8")
    module_name = f"sam_plugin_{dir_name}_{hashlib.sha1(root_key).hexdigest()[:10]}"
    spec = importlib.util.spec_from_file_location(
        module_name, plugin_file, submodule_search_locations=[str(plugin_file.parent)]
    )
    if spec is None or spec.loader is None:
        raise PluginValidationError(f"could not build an import spec for {plugin_file}")

    module = importlib.util.module_from_spec(spec)
    # Plugin's own directory on sys.path for the duration of import, so
    # `import` statements of sibling files inside the plugin package
    # work the same way an component's import_root being on sys.path lets
    # components import their own siblings.
    plugin_root = str(plugin_file.parent)
    added_to_path = plugin_root not in sys.path
    if added_to_path:
        sys.path.insert(0, plugin_root)
    try:
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    finally:
        if added_to_path:
            try:
                sys.path.remove(plugin_root)
            except ValueError:
                pass

    descriptor = getattr(module, "PLUGIN", None)
    if descriptor is None:
        get_descriptor = getattr(module, "get_descriptor", None)
        if callable(get_descriptor):
            descriptor = get_descriptor()

    if descriptor is None:
        return None
    if not isinstance(descriptor, PluginDescriptor):
        raise PluginValidationError(
            f"{plugin_file}: PLUGIN/get_descriptor() must produce a "
            f"PluginDescriptor, got {type(descriptor)!r}"
        )
    if descriptor.id != dir_name:
        raise PluginValidationError(
            f"{plugin_file}: PluginDescriptor.id={descriptor.id!r} does not "
            f"match its directory name {dir_name!r} -- keep them identical "
            f"so 'the plugin in this folder' and 'the plugin with this id' "
            f"are always the same question"
        )
    return descriptor
