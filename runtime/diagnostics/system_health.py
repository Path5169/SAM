"""integration_layer.health: unified health report across application + runtime.

Aggregates from:
  1. runtime.diagnostics.health.application_health_summary(): per-component status
  2. RuntimeContext: live subsystem presence
  3. Brain, Memory, KnowledgeGraph, KAMS: spot-checks
  4. Performance metrics: startup + routing latency
  5. Event system: bridge status + recent event count
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SubsystemHealth:
    name: str
    status: str          # "healthy" | "degraded" | "unhealthy" | "unknown"
    detail: str = ""
    latency_ms: Optional[float] = None


@dataclass
class PerformanceMetrics:
    """Runtime performance snapshot."""
    kg_node_count: int = 0
    kg_edge_count: int = 0
    kg_topic_count: int = 0
    memory_episode_count: int = 0
    active_sessions: int = 0
    event_router_recent: int = 0
    kams_active_goals: int = 0
    kams_mastered_topics: int = 0


@dataclass
class HealthReport:
    """Full health snapshot."""
    timestamp: float = field(default_factory=time.time)
    overall_status: str = "unknown"

    application: Optional[dict] = None
    subsystems: list[SubsystemHealth] = field(default_factory=list)

    brain: SubsystemHealth = field(default_factory=lambda: SubsystemHealth("brain", "unknown"))
    memory: SubsystemHealth = field(default_factory=lambda: SubsystemHealth("memory", "unknown"))
    frontend: SubsystemHealth = field(default_factory=lambda: SubsystemHealth("frontend_ws", "unknown"))
    knowledge_graph: SubsystemHealth = field(
        default_factory=lambda: SubsystemHealth("knowledge_graph", "unknown"))
    kams: SubsystemHealth = field(
        default_factory=lambda: SubsystemHealth("kams", "unknown"))
    event_system: SubsystemHealth = field(
        default_factory=lambda: SubsystemHealth("event_system", "unknown"))
    programming: SubsystemHealth = field(
        default_factory=lambda: SubsystemHealth("programming", "unknown"))
    plugins: SubsystemHealth = field(
        default_factory=lambda: SubsystemHealth("plugins", "unknown"))
    model_gateway: SubsystemHealth = field(
        default_factory=lambda: SubsystemHealth("model_gateway", "unknown"))

    metrics: PerformanceMetrics = field(default_factory=PerformanceMetrics)
    # One row per registered plugin (id/name/version/enabled/health/
    # capabilities/last_toggled_at), straight from
    # plugin_system.PluginManager.status() -- the detail a dashboard
    # panel needs; `plugins` above stays a one-line rollup like every
    # other SubsystemHealth field.
    plugins_detail: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "overall_status": self.overall_status,
            "application": self.application,
            "subsystems": [
                {"name": s.name, "status": s.status, "detail": s.detail, "latency_ms": s.latency_ms}
                for s in self.subsystems
            ],
            "brain": {"status": self.brain.status, "detail": self.brain.detail},
            "memory": {"status": self.memory.status, "detail": self.memory.detail},
            "frontend_ws": {"status": self.frontend.status, "detail": self.frontend.detail},
            "knowledge_graph": {"status": self.knowledge_graph.status, "detail": self.knowledge_graph.detail},
            "kams": {"status": self.kams.status, "detail": self.kams.detail},
            "event_system": {"status": self.event_system.status, "detail": self.event_system.detail},
            "programming": {"status": self.programming.status, "detail": self.programming.detail},
            "plugins": {"status": self.plugins.status, "detail": self.plugins.detail},
            "model_gateway": {"status": self.model_gateway.status, "detail": self.model_gateway.detail},
            "plugins_detail": self.plugins_detail,
            "metrics": {
                "kg_nodes": self.metrics.kg_node_count,
                "kg_edges": self.metrics.kg_edge_count,
                "active_sessions": self.metrics.active_sessions,
                "kams_goals": self.metrics.kams_active_goals,
                "kams_mastered": self.metrics.kams_mastered_topics,
                "event_router_recent": self.metrics.event_router_recent,
            },
        }


def health_check(context) -> HealthReport:
    """Build a HealthReport from a live RuntimeContext. Non-raising."""
    report = HealthReport()

    # Application-level rollup
    try:
        from runtime.diagnostics.health import application_health_summary
        report.application = application_health_summary(context.application)
    except Exception as exc:
        report.application = {"overall_status": "unhealthy", "error": str(exc)}

    # Runtime subsystem presence
    all_present = True
    for name, obj, label in [
        ("session_manager",  context.sessions,     "SessionManager"),
        ("event_router",     context.router,        "EventRouter"),
        ("chat_runtime",     context.chat,          "ChatRuntime"),
        ("voice_runtime",    context.voice_runtime, "VoiceRuntime"),
        ("event_bridge",     context.event_bridge,  "EventBusEventBridge"),
    ]:
        if obj is not None:
            report.subsystems.append(SubsystemHealth(name, "healthy", f"{label} present"))
        else:
            status = "degraded" if name in ("voice_runtime", "event_bridge") else "unhealthy"
            report.subsystems.append(SubsystemHealth(name, status, f"{label} not wired"))
            if status == "unhealthy":
                all_present = False

    # Session count
    try:
        if context.sessions:
            report.metrics.active_sessions = context.sessions.count()
    except Exception:
        pass

    # Brain reachability
    try:
        brain_adapter = context.application.adapters.get("brain")
        if brain_adapter is None:
            report.brain = SubsystemHealth("brain", "unhealthy", "brain adapter not in registry")
        else:
            t0 = time.perf_counter()
            hr = brain_adapter.health_check()
            latency = (time.perf_counter() - t0) * 1000
            status_value = getattr(hr.status, "value", str(hr.status))
            report.brain = SubsystemHealth("brain", status_value, hr.detail, latency_ms=round(latency, 2))
    except Exception as exc:
        report.brain = SubsystemHealth("brain", "unhealthy", f"health_check() raised: {exc!r}")

    # Memory reachability
    try:
        mem_adapter = context.application.adapters.get("memory")
        if mem_adapter is None:
            report.memory = SubsystemHealth("memory", "unhealthy", "memory adapter missing")
        else:
            t0 = time.perf_counter()
            hr = mem_adapter.health_check()
            latency = (time.perf_counter() - t0) * 1000
            status_value = getattr(hr.status, "value", str(hr.status))

            # Try to get episode count for metrics
            try:
                mem_inst = mem_adapter.instance
                if hasattr(mem_inst, "episodic"):
                    ep = mem_inst.episodic
                    count = ep.count() if hasattr(ep, "count") else 0
                    report.metrics.memory_episode_count = count
            except Exception:
                pass

            report.memory = SubsystemHealth("memory", status_value, hr.detail, latency_ms=round(latency, 2))
    except Exception as exc:
        report.memory = SubsystemHealth("memory", "unhealthy", f"health_check() raised: {exc!r}")

    # Frontend / WebSocket
    ws_status = "healthy" if context.running else "unhealthy"
    ws_detail = (
        "RuntimeContext.running=True; WebSocket server ready"
        if context.running
        else "RuntimeContext.running=False; WebSocket not started"
    )
    report.frontend = SubsystemHealth("frontend_ws", ws_status, ws_detail)

    # Knowledge Graph
    try:
        kg_adapter = context.application.adapters.get("knowledge_graph")
        if kg_adapter is None:
            try:
                from application.composition.knowledge_graph.service import get_service as _get_kg
                _kg = _get_kg()
                _healthy = _kg.is_healthy()
                _detail = _kg.health_detail()
                report.knowledge_graph = SubsystemHealth(
                    "knowledge_graph",
                    "healthy" if _healthy else "degraded",
                    f"singleton (no adapter): {_detail}",
                )
            except Exception:
                report.knowledge_graph = SubsystemHealth(
                    "knowledge_graph", "degraded", "KG adapter not admitted"
                )
        else:
            t0 = time.perf_counter()
            hr = kg_adapter.health_check()
            latency = (time.perf_counter() - t0) * 1000
            status_value = getattr(hr.status, "value", str(hr.status))
            report.knowledge_graph = SubsystemHealth(
                "knowledge_graph", status_value, hr.detail, latency_ms=round(latency, 2)
            )
            # Populate metrics
            try:
                kg_svc = context.application.knowledge_graph
                stats = kg_svc.get_stats()
                report.metrics.kg_node_count = stats.get("total_nodes", 0)
                report.metrics.kg_edge_count = stats.get("total_edges", 0)
                report.metrics.kg_topic_count = len(stats.get("topics_covered", []))
            except Exception:
                pass
    except Exception as exc:
        report.knowledge_graph = SubsystemHealth(
            "knowledge_graph", "unhealthy", f"check raised: {exc!r}"
        )

    # KAMS
    try:
        kams = getattr(context.application, "kams_controller", None)
        if kams is None:
            report.kams = SubsystemHealth("kams", "degraded", "KAMSController not wired")
        else:
            goals = len(getattr(kams, "_goals", {}) or {})
            report.metrics.kams_active_goals = goals
            # Try to get mastered topics count
            try:
                mastered = len([g for g in (getattr(kams, "_goals", {}) or {}).values()
                                if getattr(g, "mastery_score", 0) >= 0.8])
                report.metrics.kams_mastered_topics = mastered
            except Exception:
                pass
            avg_mastery = 0.0
            try:
                goals_dict = getattr(kams, "_goals", {}) or {}
                if goals_dict:
                    scores = [getattr(g, "mastery_score", 0.0) for g in goals_dict.values()]
                    avg_mastery = sum(scores) / len(scores) if scores else 0.0
            except Exception:
                pass
            report.kams = SubsystemHealth(
                "kams", "healthy",
                f"active goals={goals}, avg_mastery={avg_mastery:.3f}"
            )
    except Exception as exc:
        report.kams = SubsystemHealth("kams", "unhealthy", f"check raised: {exc!r}")

    # Event system
    try:
        if context.router is not None:
            recent = context.router.recent(50)
            report.metrics.event_router_recent = len(recent)
            bridge_ok = context.event_bridge is not None and getattr(context.event_bridge, "_attached", False)
            report.event_system = SubsystemHealth(
                "event_system", "healthy",
                f"router active, {len(recent)} recent events, bridge={'attached' if bridge_ok else 'detached'}"
            )
        else:
            report.event_system = SubsystemHealth("event_system", "unhealthy", "EventRouter not present")
    except Exception as exc:
        report.event_system = SubsystemHealth("event_system", "degraded", f"check raised: {exc!r}")

    # Programming Cortex
    try:
        pc = getattr(context.application, "programming", None)
        if pc is None:
            # Try via adapter
            pc_adapter = context.application.adapters.get("programming")
            pc = pc_adapter.instance if pc_adapter else None
        if pc is None:
            report.programming = SubsystemHealth("programming", "degraded", "not wired")
        else:
            is_active = getattr(pc, "is_active", lambda: True)()
            report.programming = SubsystemHealth(
                "programming",
                "healthy" if is_active else "degraded",
                f"active={is_active}, type={type(pc).__name__}"
            )
    except Exception as exc:
        report.programming = SubsystemHealth("programming", "degraded", f"check: {exc!r}")

    # Plugins (YouTube Studio today; Instagram/WhatsApp/... later)
    # Never affects overall_status below (same treatment as
    # programming): plugins are opt-in specializations,
    # not part of "is SAM Core itself healthy."
    try:
        plugin_manager = getattr(context.application, "plugin_manager", None)
        if plugin_manager is None:
            report.plugins = SubsystemHealth(
                "plugins", "degraded",
                "PluginManager not wired this boot (see cross_links skip "
                "entry for the reason -- usually agent_system unavailable)",
            )
        else:
            rows = plugin_manager.status()
            report.plugins_detail = rows
            enabled = [r["id"] for r in rows if r["enabled"]]
            unhealthy = [
                r["id"] for r in rows
                if r["enabled"] and r["health"] == "unhealthy"
            ]
            status = "unhealthy" if unhealthy else "healthy"
            report.plugins = SubsystemHealth(
                "plugins", status,
                f"{len(rows)} discovered, {len(enabled)} enabled "
                f"({', '.join(enabled) if enabled else 'none'})"
                + (f", unhealthy: {', '.join(unhealthy)}" if unhealthy else ""),
            )
    except Exception as exc:
        report.plugins = SubsystemHealth("plugins", "degraded", f"check raised: {exc!r}")

    # ModelGateway / local Ollama reachability
    try:
        import os as _os
        import urllib.request as _ureq
        backend = _os.environ.get("SAM_LLM_BACKEND", "ollama").lower()
        gw = getattr(context, "model_gateway", None)
        if backend == "ollama":
            base = _os.environ.get("SAM_LLM_BASE_URL", "http://127.0.0.1:11434/v1").rstrip("/")
            if base.endswith("/v1"):
                base = base[:-3]
            t0 = time.perf_counter()
            try:
                with _ureq.urlopen(f"{base}/api/tags", timeout=1.5) as resp:
                    ok = resp.status == 200
                latency = (time.perf_counter() - t0) * 1000
                if ok:
                    slot_count = len(getattr(gw, "_slots", {}) or {}) if gw is not None else 0
                    report.model_gateway = SubsystemHealth(
                        "model_gateway", "healthy",
                        f"Ollama reachable at {base}, {slot_count} model slots registered",
                        latency_ms=round(latency, 2),
                    )
                else:
                    report.model_gateway = SubsystemHealth(
                        "model_gateway", "degraded", f"Ollama returned HTTP {resp.status}",
                    )
            except Exception as _oll_exc:
                report.model_gateway = SubsystemHealth(
                    "model_gateway", "unhealthy",
                    f"Ollama unreachable at {base}: {_oll_exc}",
                )
        elif gw is not None:
            report.model_gateway = SubsystemHealth("model_gateway", "healthy", f"backend={backend}")
        else:
            report.model_gateway = SubsystemHealth("model_gateway", "degraded", f"backend={backend}, gateway not wired")
    except Exception as exc:
        report.model_gateway = SubsystemHealth("model_gateway", "degraded", f"check raised: {exc!r}")

    # Overall rollup
    application_ok = (report.application or {}).get("overall_status", "unknown") == "healthy"
    application_degraded = (report.application or {}).get("overall_status", "unknown") == "degraded"
    brain_ok    = report.brain.status == "healthy"
    memory_ok   = report.memory.status == "healthy"
    ws_ok       = report.frontend.status == "healthy"
    kg_ok       = report.knowledge_graph.status == "healthy"
    model_ok    = report.model_gateway.status == "healthy"

    if brain_ok and memory_ok and ws_ok and all_present and application_ok and kg_ok and model_ok:
        overall = "healthy"
    elif report.brain.status in ("healthy", "degraded") and report.memory.status in ("healthy", "degraded") and (application_ok or application_degraded):
        overall = "degraded"
    else:
        overall = "unhealthy"

    report.overall_status = overall
    return report


def print_health_report(report: HealthReport) -> None:
    """Pretty-print a HealthReport to stdout using ASCII symbols to avoid console encoding errors."""
    icon = {"healthy": "[OK]", "degraded": "[WARN]", "unhealthy": "[FAIL]", "unknown": "[?]"}.get
    org = report.application or {}
    m = report.metrics

    print("\n=== SAM Health Report ===")
    print(f"   Overall            : {icon(report.overall_status, '?')} {report.overall_status.upper()}")
    print(f"   Brain              : {icon(report.brain.status, '?')} {report.brain.status}  {report.brain.detail}")
    print(f"   Memory             : {icon(report.memory.status, '?')} {report.memory.status}  {report.memory.detail}")
    print(f"   KnowledgeGraph     : {icon(report.knowledge_graph.status, '?')} {report.knowledge_graph.status}"
          f"  nodes={m.kg_node_count}, edges={m.kg_edge_count}, topics={m.kg_topic_count}")
    print(f"   KAMS               : {icon(report.kams.status, '?')} {report.kams.status}  {report.kams.detail}")
    print(f"   EventSystem        : {icon(report.event_system.status, '?')} {report.event_system.status}"
          f"  {report.event_system.detail}")
    print(f"   ProgrammingCortex  : {icon(report.programming.status, '?')} {report.programming.status}"
          f"  {report.programming.detail}")
    print(f"   Plugins            : {icon(report.plugins.status, '?')} {report.plugins.status}"
          f"  {report.plugins.detail}")
    print(f"   ModelGateway       : {icon(report.model_gateway.status, '?')} {report.model_gateway.status}"
          f"  {report.model_gateway.detail}")
    print(f"   WebSocket          : {icon(report.frontend.status, '?')} {report.frontend.status}")
    # Duplicate block removed
