"""Modern application composition root for SAM (no legacy biological-organ architecture)."""
from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

from agent_system.execution_policy import ExecutionPolicy
from agent_system.registry import ToolRegistry
from agent_system.workspace_policy import default_policy
from brain.brain import Brain
from brain.knowledge.knowledge_graph import KnowledgeGraph
from config.app_paths import data_root
from intelligence.gateway.model_gateway import UnifiedModelGateway
from memory.core.memory_core import MemoryCore

from .communication.events import ALL_DOMAIN_CHANNELS, register_domain_channels
from .compose_tiers import _compose_plugins
from .cross_links import CrossLinkReport, attach_memory_to_event_bus

logger = logging.getLogger("sam.application.compose")


@dataclass
class SimpleHealthReport:
    status: Any
    detail: str
    metrics: dict[str, Any] = field(default_factory=dict)


class _HealthStatus:
    def __init__(self, value: str) -> None:
        self.value = value


HEALTHY = _HealthStatus("healthy")


class SimpleComponentAdapter:
    """Minimal adapter satisfying ApplicationCompositionLike + runtime.diagnostics.health."""

    def __init__(self, component_id: str, instance: Any, *, summary: str = "") -> None:
        self.component_id = component_id
        self.instance = instance
        self.summary = summary
        self.active = False

    def health_check(self) -> SimpleHealthReport:
        if hasattr(self.instance, "is_healthy") and not self.instance.is_healthy():
            return SimpleHealthReport(_HealthStatus("degraded"), "degraded")
        detail = self.summary or ("active" if self.active else "initialized")
        return SimpleHealthReport(HEALTHY, detail)


class _ChannelRegistry:
    def __init__(self) -> None:
        self._names: set[str] = set()

    def register(self, name: str) -> None:
        self._names.add(name)

    def exists(self, name: str) -> bool:
        return name in self._names


class _EventObj:
    def __init__(self, event_type: str, source: str, payload: Any) -> None:
        self.type = event_type
        self.source = source
        self.payload = payload


class SimpleEventBus:
    """Clean in-process pub/sub bus compatible with runtime.events.bridge_events."""

    def __init__(self) -> None:
        self.channels = _ChannelRegistry()
        self._subs: dict[str, list[tuple[str, Any]]] = {}
        self._active = False
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        for ch in ALL_DOMAIN_CHANNELS:
            self.channels.register(ch)

    def is_active(self) -> bool:
        return self._active

    async def activate(self) -> None:
        self._active = True

    async def shutdown(self) -> None:
        self._active = False
        self._subs.clear()

    def subscribe(self, subscriber_id: str, channel: str, handler: Any) -> None:
        self._subs.setdefault(channel, []).append((subscriber_id, handler))

    def detach_component(self, subscriber_id: str) -> int:
        removed = 0
        for ch, items in list(self._subs.items()):
            kept = [(sid, h) for sid, h in items if sid != subscriber_id]
            removed += len(items) - len(kept)
            self._subs[ch] = kept
        return removed

    def publish(self, channel: str, payload: Any, *, event_type: str = "event", source: str = "sam") -> None:
        ev = _EventObj(event_type, source, payload)
        for _sid, handler in list(self._subs.get(channel, ())):
            try:
                res = handler(ev)
                if asyncio.iscoroutine(res):
                    try:
                        loop = asyncio.get_running_loop()
                        task = loop.create_task(res)
                        self._bg_tasks.add(task)
                        task.add_done_callback(self._bg_tasks.discard)
                    except RuntimeError:
                        res.close()
            except Exception:
                pass


@dataclass
class ApplicationComposition:
    component_registry: Any
    adapters: dict[str, SimpleComponentAdapter]
    cross_links: CrossLinkReport
    bridges: dict[str, Any] = field(default_factory=dict)
    presentation_push_api: Any | None = None
    model_gateway: UnifiedModelGateway | None = None
    agent_system_components: dict[str, Any] = field(default_factory=dict)
    knowledge_graph: KnowledgeGraph | None = None
    memory_core: MemoryCore | None = None
    plugin_manager: Any | None = None
    kams_controller: Any | None = None
    brain: Brain | None = None


class _KnowledgeAcquisitionController:
    """Minimal active knowledge-acquisition state tracker."""

    def __init__(self) -> None:
        self._goals: dict[str, Any] = {}
        self._mastered: set[str] = set()

    def is_healthy(self) -> bool:
        return True

    def health_detail(self) -> str:
        return f"active, goals={len(self._goals)}"


def compose_application(*, memory_db_path: str | None = None) -> ApplicationComposition:
    """Assemble SAM's core components without legacy biological-organ wrappers."""
    report = CrossLinkReport()
    db_path = memory_db_path or str(data_root() / "data" / "memory.db")

    event_bus = SimpleEventBus()
    register_domain_channels(event_bus)

    memory_core = MemoryCore(db_path=db_path)
    kg = KnowledgeGraph(persist_path=data_root() / "data" / "knowledge_graph.json")

    default_model = os.environ.get("SAM_LLM_MODEL", "qwen2.5:7b")
    model_gateway = UnifiedModelGateway(default_model=default_model)

    registry = ToolRegistry()
    exec_policy = ExecutionPolicy()
    ws_policy = default_policy()
    registry._execution_policy = exec_policy
    try:
        from agent_system.hand_tools import register_hand_tools
        register_hand_tools(registry, workspace_policy=ws_policy)
    except Exception as exc:
        logger.warning("Could not register hand tools: %s", exc)

    brain = Brain(
        model_gateway=model_gateway,
        memory_core=memory_core,
        knowledge_graph=kg,
        tool_registry=registry,
    )

    attach_memory_to_event_bus(memory_core, event_bus)
    report.wire("MemoryCore -> EventBus(memory)")
    report.wire("Brain -> UnifiedModelGateway(qwen2.5:7b)")
    report.wire("Brain -> MemoryCore + KnowledgeGraph")

    ns = SimpleNamespace(
        report=report,
        brain_instance=brain,
        agent_system_components={
            "registry": registry,
            "execution_policy": exec_policy,
            "workspace_policy": ws_policy,
        },
        model_orchestrator_task_router=None,
        plugin_manager=None,
    )
    _compose_plugins(ns)

    adapters = {
        "event_bus": SimpleComponentAdapter("event_bus", event_bus, summary="in-process pub/sub"),
        "memory": SimpleComponentAdapter("memory", memory_core, summary="episodic/semantic/procedural/working"),
        "knowledge_graph": SimpleComponentAdapter("knowledge_graph", kg, summary=kg.health_detail()),
        "brain": SimpleComponentAdapter("brain", brain, summary=f"local model={default_model}"),
    }

    return ApplicationComposition(
        component_registry=None,
        adapters=adapters,
        cross_links=report,
        bridges={},
        model_gateway=model_gateway,
        agent_system_components=ns.agent_system_components,
        knowledge_graph=kg,
        memory_core=memory_core,
        plugin_manager=ns.plugin_manager,
        kams_controller=_KnowledgeAcquisitionController(),
        brain=brain,
    )


def birth(application: ApplicationComposition) -> list[str]:
    """Activate composed components in deterministic order."""
    order = ["event_bus", "memory", "knowledge_graph", "brain"]
    for cid in order:
        adapter = application.adapters.get(cid)
        if adapter is None:
            continue
        adapter.active = True
        inst = adapter.instance
        if cid == "memory" and hasattr(inst, "initialize"):
            inst.initialize()
        elif cid == "event_bus" and hasattr(inst, "_active"):
            inst._active = True
    return order


def shutdown(application: ApplicationComposition) -> None:
    """Gracefully shut down composed components."""
    kg = getattr(application, "knowledge_graph", None)
    if kg is not None and hasattr(kg, "save"):
        try:
            kg.save()
        except Exception:
            pass
    mem = getattr(application, "memory_core", None)
    if mem is not None and hasattr(mem, "shutdown"):
        try:
            mem.shutdown()
        except Exception:
            pass

    def _run_async_stop(coro_fn: Any) -> None:
        try:
            res = coro_fn()
            if asyncio.iscoroutine(res):
                try:
                    loop = asyncio.get_running_loop()
                    loop.create_task(res)
                except RuntimeError:
                    asyncio.run(res)
        except Exception:
            pass

    gateway = getattr(application, "model_gateway", None)
    if gateway is not None and hasattr(gateway, "shutdown"):
        _run_async_stop(gateway.shutdown)
    lifecycle = getattr(application, "model_orchestrator_llm_lifecycle", None)
    if lifecycle is not None and hasattr(lifecycle, "stop"):
        _run_async_stop(lifecycle.stop)
    for adapter in (getattr(application, "adapters", None) or {}).values():
        adapter.active = False
