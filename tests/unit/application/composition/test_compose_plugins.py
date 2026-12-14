"""application/composition/tests/test_compose_plugins.py

Unit tests for compose_tiers._compose_plugins() -- the slice-5 call
that wires the already-built plugin_system (descriptor/discovery/
manager/bootstrap, from an earlier slice) into SAM's real boot
sequence. Nothing about plugin_system itself is re-tested here (see
plugin_system/tests/); this only checks that compose_tiers calls it
correctly and degrades honestly when its prerequisite (a real
ToolRegistry from agent_system) isn't available.

Exercises _compose_plugins(ns) directly against a minimal fake `ns`,
the same shape every other compose_tiers phase function receives --
no full application boot required (compose_tiers.py's own docstring:
phases operate on a shared namespace, not on each other).
"""
from __future__ import annotations

from types import SimpleNamespace

from agent_system.registry import ToolRegistry
from application.composition.compose_tiers import _compose_plugins
from application.composition.cross_links import CrossLinkReport


def _fake_ns(*, with_tool_registry: bool, with_task_router: bool = False) -> SimpleNamespace:
    ns = SimpleNamespace()
    ns.report = CrossLinkReport()
    ns.brain_instance = SimpleNamespace()  # plain object; just needs to accept an attribute
    ns.agent_system_components = (
        {"registry": ToolRegistry()} if with_tool_registry else {}
    )
    ns.model_orchestrator_task_router = object() if with_task_router else None
    return ns


def test_skips_honestly_when_no_tool_registry():
    """No agent_system ToolRegistry -> plugin_manager stays None, and the
    reason is recorded via CrossLinkReport.skip(), not swallowed."""
    ns = _fake_ns(with_tool_registry=False)

    _compose_plugins(ns)

    assert ns.plugin_manager is None
    assert len(ns.report.wired) == 0
    assert len(ns.report.skipped) == 1
    name, reason = ns.report.skipped[0]
    assert name == "plugin_system"
    assert "ToolRegistry" in reason


def test_bootstraps_and_discovers_youtube_studio_plugin(monkeypatch):
    """With a real ToolRegistry present, _compose_plugins should
    discover the real plugins/youtube_studio component_registry from disk (no
    SAM_PLUGINS_DIR override -> dev-mode default, config/app_paths.py's
    <repo root>/plugins) and register it -- without enabling it, since
    SAM_ENABLED_PLUGINS is unset/empty by default."""
    monkeypatch.delenv("SAM_ENABLED_PLUGINS", raising=False)
    monkeypatch.delenv("SAM_PLUGINS_DIR", raising=False)

    ns = _fake_ns(with_tool_registry=True, with_task_router=True)

    _compose_plugins(ns)

    assert ns.plugin_manager is not None
    assert ns.brain_instance.plugin_manager is ns.plugin_manager

    status = ns.plugin_manager.status()
    ids = [row["id"] for row in status]
    assert "youtube_studio" in ids

    yt_row = next(row for row in status if row["id"] == "youtube_studio")
    assert yt_row["enabled"] is False  # opt-in only, nothing auto-enabled

    assert len(ns.report.wired) == 1
    assert "plugin_system bootstrapped" in ns.report.wired[0]
    assert len(ns.report.skipped) == 0


def test_enables_plugin_named_in_env(monkeypatch):
    """SAM_ENABLED_PLUGINS=youtube_studio should result in it actually
    enabled after this phase runs -- capabilities registered into the
    same ToolRegistry agent_system already produced."""
    monkeypatch.setenv("SAM_ENABLED_PLUGINS", "youtube_studio")
    monkeypatch.delenv("SAM_PLUGINS_DIR", raising=False)

    ns = _fake_ns(with_tool_registry=True, with_task_router=True)
    tool_registry = ns.agent_system_components["registry"]

    _compose_plugins(ns)

    assert ns.plugin_manager is not None
    assert ns.plugin_manager.is_enabled("youtube_studio") is True

    # Capabilities really landed in the SAME registry agent_system uses --
    # this is the whole point of the plugin architecture ("SAM's LLM/tool
    # system interacts with plugin capabilities through the same general
    # tool/skill architecture rather than knowing the internal
    # implementation of each plugin").
    for name in ("youtube.research", "youtube.create_video",
                 "youtube.generate_thumbnail", "youtube.publish"):
        assert tool_registry.get(name) is not None


def test_degrades_honestly_on_bootstrap_failure(monkeypatch):
    """If bootstrap_plugins() itself raises, compose must not crash --
    plugin_manager stays None and the failure is recorded as a skip,
    matching every other optional tier's try/except-and-continue
    convention in this file."""
    ns = _fake_ns(with_tool_registry=True)

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated bootstrap_plugins failure")

    import plugin_system
    monkeypatch.setattr(plugin_system, "bootstrap_plugins", _boom)

    _compose_plugins(ns)

    assert ns.plugin_manager is None
    assert len(ns.report.skipped) == 1
    name, reason = ns.report.skipped[0]
    assert name == "plugin_system"
    assert "simulated bootstrap_plugins failure" in reason
