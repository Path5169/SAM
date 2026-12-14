from __future__ import annotations

from pathlib import Path

from plugin_system.discovery import discover_plugins

_GOOD_PLUGIN = '''
from plugin_system.descriptor import (
    PluginCapability, PluginDescriptor, PluginMetadata,
)

async def _research(**kwargs):
    return {{"ok": True}}

PLUGIN = PluginDescriptor(
    id="{plugin_id}",
    metadata=PluginMetadata(name="Good Plugin", version="0.1.0", description="works"),
    capabilities=[
        PluginCapability(
            name="{plugin_id}.research",
            description="research something",
            parameters={{"type": "object", "properties": {{}}}},
            fn=_research,
        ),
    ],
)
'''

_FACTORY_PLUGIN = '''
from plugin_system.descriptor import PluginDescriptor, PluginMetadata

def get_descriptor():
    return PluginDescriptor(
        id="{plugin_id}",
        metadata=PluginMetadata(name="Factory Plugin", version="0.2.0", description="works too"),
    )
'''

_BROKEN_PLUGIN = "this is not valid python !!!\n"

_NO_DESCRIPTOR_PLUGIN = "X = 1\n"

_ID_MISMATCH_PLUGIN = '''
from plugin_system.descriptor import PluginDescriptor, PluginMetadata

PLUGIN = PluginDescriptor(
    id="wrong_id",
    metadata=PluginMetadata(name="Bad", version="0.1.0", description="mismatched id"),
)
'''


def _write_plugin(base: Path, dir_name: str, source: str) -> None:
    plugin_dir = base / dir_name
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.py").write_text(source.format(plugin_id=dir_name))


def test_empty_dir_returns_empty_list(tmp_path):
    assert discover_plugins(tmp_path / "does_not_exist") == []


def test_discovers_good_plugin(tmp_path):
    _write_plugin(tmp_path, "good_plugin", _GOOD_PLUGIN)

    found = discover_plugins(tmp_path)

    assert len(found) == 1
    assert found[0].id == "good_plugin"
    assert [c.name for c in found[0].capabilities] == ["good_plugin.research"]


def test_discovers_via_get_descriptor_factory(tmp_path):
    _write_plugin(tmp_path, "factory_plugin", _FACTORY_PLUGIN)

    found = discover_plugins(tmp_path)

    assert len(found) == 1
    assert found[0].id == "factory_plugin"


def test_broken_plugin_is_skipped_not_raised(tmp_path):
    _write_plugin(tmp_path, "broken_plugin", _BROKEN_PLUGIN)

    found = discover_plugins(tmp_path)

    assert found == []


def test_plugin_with_no_descriptor_is_skipped(tmp_path):
    _write_plugin(tmp_path, "empty_plugin", _NO_DESCRIPTOR_PLUGIN)

    found = discover_plugins(tmp_path)

    assert found == []


def test_id_mismatch_is_skipped(tmp_path):
    _write_plugin(tmp_path, "right_dir_name", _ID_MISMATCH_PLUGIN)

    found = discover_plugins(tmp_path)

    assert found == []


def test_non_plugin_directories_ignored(tmp_path):
    (tmp_path / "not_a_plugin").mkdir()
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "stray_file.txt").write_text("hi")

    found = discover_plugins(tmp_path)

    assert found == []


def test_multiple_plugins_all_discovered(tmp_path):
    _write_plugin(tmp_path, "plugin_a", _GOOD_PLUGIN)
    _write_plugin(tmp_path, "plugin_b", _GOOD_PLUGIN)

    found = discover_plugins(tmp_path)

    assert sorted(d.id for d in found) == ["plugin_a", "plugin_b"]


def test_discovery_multiple_roots_prefers_first_duplicate(tmp_path):
    import textwrap
    root_a = tmp_path / "a" / "demo"
    root_b = tmp_path / "b" / "demo"
    for root, name in ((root_a, "First"), (root_b, "Second")):
        root.mkdir(parents=True)
        (root / "plugin.py").write_text(textwrap.dedent(f'''\
            from plugin_system.descriptor import PluginDescriptor, PluginMetadata\n            PLUGIN = PluginDescriptor(\n                id="demo",\n                metadata=PluginMetadata(name="{name}", version="1.0.0", description="test plugin"),\n            )\n        '''))
    found = discover_plugins([root_a.parent, root_b.parent])
    assert [d.metadata.name for d in found] == ["First"]
