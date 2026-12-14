"""Tiered composition helpers for SAM application."""
from __future__ import annotations

import logging
from typing import Any

_log = logging.getLogger("sam.application.compose_tiers")


def _compose_plugins(ns: Any) -> None:
    """Discover and register plugins once an agent_system ToolRegistry exists."""
    components = getattr(ns, "agent_system_components", None) or {}
    registry = components.get("registry") if isinstance(components, dict) else None
    if registry is None:
        ns.plugin_manager = None
        ns.report.skip("plugin_system", "agent_system ToolRegistry not available")
        return

    try:
        import plugin_system
        from config.sam_config import load_config

        cfg = load_config()
        comp_map = {}
        if getattr(ns, "brain_instance", None) is not None:
            comp_map["brain"] = ns.brain_instance
        if getattr(ns, "model_orchestrator_task_router", None) is not None:
            comp_map["model_orchestrator"] = ns.model_orchestrator_task_router
        manager = plugin_system.bootstrap_plugins(cfg, tool_registry=registry, components=comp_map)
        ns.plugin_manager = manager
        if getattr(ns, "brain_instance", None) is not None:
            ns.brain_instance.plugin_manager = manager
        ns.report.wire("plugin_system bootstrapped -> ToolRegistry")
    except Exception as exc:
        _log.warning("plugin_system composition failed (non-fatal): %s", exc)
        ns.plugin_manager = None
        ns.report.skip("plugin_system", f"raised: {exc!r}")
