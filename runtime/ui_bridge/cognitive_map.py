"""runtime/ui_bridge/cognitive_map.py

Builds SAM's authoritative live Cognitive Core topology (nodes, connections,
module states, inputs/outputs, dependencies, errors, and performance metrics)
from real RuntimeContext + ApplicationComposition telemetry.

Zero fake activity: every node state and edge pulse corresponds directly to
observed RuntimeEvents, TaskEngine state, IntegrationManager state, and
component health checks.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any

from ..diagnostics.health import application_health_summary
from ..models.events import RuntimeEvent, RuntimeEventKind


class OperationalState(StrEnum):
    """Authoritative companion operational states (never simulated)."""
    IDLE = "IDLE"
    OBSERVING = "OBSERVING"
    THINKING = "THINKING"
    PLANNING = "PLANNING"
    WORKING = "WORKING"
    WAITING_FOR_APPROVAL = "WAITING_FOR_APPROVAL"
    VERIFYING = "VERIFYING"
    BLOCKED = "BLOCKED"
    RECOVERING = "RECOVERING"
    COMPLETED = "COMPLETED"
    PAUSED = "PAUSED"


@dataclass(slots=True)
class NodeRuntimeState:
    id: str
    label: str
    role: str
    purpose: str
    group: str  # "core" | "cognition" | "io" | "execution" | "security" | "integrations"
    x: float
    y: float
    status: str = "idle"  # "idle" | "processing" | "waiting" | "completed" | "error" | "interrupted"
    current_task: str = "Standby"
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    dependencies: list[str] = field(default_factory=list)
    connected_to: list[str] = field(default_factory=list)
    recent_activity: list[str] = field(default_factory=list)
    error_count: int = 0
    last_error: str | None = None
    avg_latency_ms: float = 0.0
    event_count: int = 0
    last_active_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


STATIC_EDGES: tuple[dict[str, str], ...] = (
    {"id": "e-perc-core", "source": "perception", "target": "cognitive_core", "label": "Context & Voice"},
    {"id": "e-core-mem", "source": "cognitive_core", "target": "working_memory", "label": "Recall & Store"},
    {"id": "e-core-llm", "source": "cognitive_core", "target": "llm_gateway", "label": "Local Inference"},
    {"id": "e-core-exec", "source": "cognitive_core", "target": "executive", "label": "Plan & Dispatch"},
    {"id": "e-exec-tools", "source": "executive", "target": "tool_registry", "label": "Tool Execution"},
    {"id": "e-tools-sec", "source": "tool_registry", "target": "security", "label": "Policy & Approval"},
    {"id": "e-core-sec", "source": "cognitive_core", "target": "security", "label": "Auth Boundary"},
    {"id": "e-int-core", "source": "integrations", "target": "cognitive_core", "label": "Ingested Signals"},
    {"id": "e-int-notif", "source": "integrations", "target": "notifications", "label": "Proactive Alerts"},
    {"id": "e-exec-notif", "source": "executive", "target": "notifications", "label": "Task Outcomes"},
    {"id": "e-core-voice", "source": "cognitive_core", "target": "voice", "label": "Speech Synthesis"},
)


class CognitiveTelemetryTracker:
    """Tracks real-time module states, activity stream, and edge pulses from RuntimeEvents."""

    def __init__(self) -> None:
        self._nodes: dict[str, NodeRuntimeState] = self._init_nodes()
        self._activity: deque[dict[str, Any]] = deque(maxlen=150)
        self._recent_pulses: deque[dict[str, Any]] = deque(maxlen=40)

    @staticmethod
    def _init_nodes() -> dict[str, NodeRuntimeState]:
        defs = [
            NodeRuntimeState(
                id="cognitive_core",
                label="Cognitive Core",
                role="Central Coordinator",
                purpose="Coordinates reasoning, intent classification, dialogue, and cross-module routing.",
                group="core",
                x=0.50,
                y=0.46,
                inputs=["User Input", "Perception Signals", "Integration Events", "Memory Recall"],
                outputs=["Reasoning Plans", "Task Dispatch", "Responses", "Speech"],
                dependencies=["llm_gateway", "working_memory", "security"],
                connected_to=["perception", "working_memory", "llm_gateway", "executive", "security", "integrations", "voice"],
            ),
            NodeRuntimeState(
                id="perception",
                label="Perception & Screen",
                role="Sensory Input",
                purpose="Captures active window awareness, STT transcripts, and device events.",
                group="io",
                x=0.20,
                y=0.24,
                inputs=["Active Window", "Microphone Audio", "Companion Device"],
                outputs=["Normalized Percepts", "Transcripts"],
                dependencies=["voice"],
                connected_to=["cognitive_core"],
            ),
            NodeRuntimeState(
                id="working_memory",
                label="Memory & Knowledge",
                role="Episodic & KG Store",
                purpose="Maintains working memory, episodic traces, semantic vectors, and Knowledge Graph.",
                group="cognition",
                x=0.50,
                y=0.14,
                inputs=["Conversation Turns", "KAMS Concepts", "Consolidation"],
                outputs=["Episodic Context", "Graph Relations"],
                dependencies=[],
                connected_to=["cognitive_core"],
            ),
            NodeRuntimeState(
                id="llm_gateway",
                label="Local LLM Gateway",
                role="Ollama & VRAM Engine",
                purpose="Routes local Ollama inference, manages 6GB RTX 4050 VRAM residency, and model hot-swaps.",
                group="cognition",
                x=0.80,
                y=0.24,
                inputs=["Prompts", "Model Switch Requests"],
                outputs=["Token Streams", "Structured Decisions"],
                dependencies=[],
                connected_to=["cognitive_core"],
            ),
            NodeRuntimeState(
                id="executive",
                label="Task Executive",
                role="Autonomous Planner",
                purpose="Manages multi-step TaskEngine lifecycle: Planning -> Executing -> Verifying -> Approval.",
                group="execution",
                x=0.24,
                y=0.72,
                inputs=["Task Objectives", "User Approvals"],
                outputs=["Step Actions", "Task Status", "Notifications"],
                dependencies=["cognitive_core", "tool_registry", "security"],
                connected_to=["cognitive_core", "tool_registry", "notifications"],
            ),
            NodeRuntimeState(
                id="tool_registry",
                label="Tool & Plugin Mesh",
                role="Action Capabilities",
                purpose="Executes registered built-in tools, skills, and enabled plugins under policy checks.",
                group="execution",
                x=0.50,
                y=0.82,
                inputs=["Step Actions", "Plugin Calls"],
                outputs=["Execution Results", "Audit Records"],
                dependencies=["security"],
                connected_to=["executive", "security"],
            ),
            NodeRuntimeState(
                id="security",
                label="Security & Vault",
                role="Permission & DPAPI",
                purpose="Enforces PermissionEngine boundaries, Emergency Stop, and Windows DPAPI credential encryption.",
                group="security",
                x=0.76,
                y=0.72,
                inputs=["Approval Requests", "Credential Operations"],
                outputs=["Allow / Deny Verdicts", "Audit Log"],
                dependencies=[],
                connected_to=["tool_registry", "cognitive_core"],
            ),
            NodeRuntimeState(
                id="integrations",
                label="External Integrations",
                role="Authorized Sync",
                purpose="Monitors explicitly authorized Email, Calendar, Social, Storage, and Browser sources.",
                group="integrations",
                x=0.12,
                y=0.50,
                inputs=["DPAPI Credentials", "Sync Schedules"],
                outputs=["Intelligence Feed Items", "Sync Telemetry"],
                dependencies=["security"],
                connected_to=["cognitive_core", "notifications"],
            ),
            NodeRuntimeState(
                id="notifications",
                label="Notification Engine",
                role="Proactive Attention",
                purpose="Deduplicates, rate-limits, prioritizes, and explains proactive alerts.",
                group="io",
                x=0.88,
                y=0.50,
                inputs=["Integration Alerts", "Task Failures/Approvals"],
                outputs=["Prioritized Alerts", "Why Explanations"],
                dependencies=[],
                connected_to=["integrations", "executive"],
            ),
            NodeRuntimeState(
                id="voice",
                label="Voice Pipeline",
                role="STT / TTS Runtime",
                purpose="Handles Whisper speech recognition, Piper local TTS synthesis, and barge-in.",
                group="io",
                x=0.68,
                y=0.46,
                inputs=["Audio Chunks", "Spoken Replies"],
                outputs=["TTS Audio", "Voice State"],
                dependencies=[],
                connected_to=["cognitive_core"],
            ),
        ]
        return {n.id: n for n in defs}

    def _touch(
        self,
        node_id: str,
        *,
        status: str,
        task: str,
        edge_id: str | None = None,
        error: str | None = None,
        duration_ms: float | None = None,
    ) -> None:
        node = self._nodes.get(node_id)
        if node is None:
            return
        now = time.time()
        node.status = status
        node.current_task = task
        node.event_count += 1
        node.last_active_at = now
        node.recent_activity.insert(0, f"{time.strftime('%H:%M:%S')} — {task}")
        node.recent_activity = node.recent_activity[:12]
        if error:
            node.error_count += 1
            node.last_error = error
        if duration_ms is not None and duration_ms > 0:
            if node.avg_latency_ms <= 0:
                node.avg_latency_ms = round(duration_ms, 1)
            else:
                node.avg_latency_ms = round((node.avg_latency_ms * 0.7) + (duration_ms * 0.3), 1)
        if edge_id:
            self._recent_pulses.append({"edge_id": edge_id, "timestamp": now, "status": status})

    def record_runtime_event(self, event: RuntimeEvent) -> None:
        kind = event.kind
        payload = event.payload or {}
        now = event.created_at or time.time()

        if kind == RuntimeEventKind.INPUT_RECEIVED:
            self._touch("perception", status="completed", task="Captured user input", edge_id="e-perc-core")
            self._touch("cognitive_core", status="processing", task="Processing incoming request")
            self._add_activity("active", "cognitive_core", "Processing incoming message", "processing")
        elif kind == RuntimeEventKind.THOUGHT_STARTED:
            self._touch("cognitive_core", status="processing", task="Reasoning & planning", edge_id="e-core-llm")
            self._touch("llm_gateway", status="processing", task="Generating local inference")
            self._add_activity("active", "llm_gateway", "Local model inference started", "processing")
        elif kind == RuntimeEventKind.THOUGHT_PROGRESS:
            stage = str(payload.get("type") or payload.get("phase") or "Reasoning step")
            self._touch("cognitive_core", status="processing", task=stage, edge_id="e-core-llm")
        elif kind == RuntimeEventKind.THOUGHT_COMPLETE:
            self._touch("llm_gateway", status="completed", task="Inference complete", edge_id="e-core-llm")
            self._touch("cognitive_core", status="completed", task="Response synthesized")
            self._add_activity("completed", "cognitive_core", "Reasoning cycle completed", "completed")
        elif kind == RuntimeEventKind.THOUGHT_FAILED:
            err = str(payload.get("error") or "Inference failed")
            self._touch("cognitive_core", status="error", task="Reasoning error", error=err)
            self._add_activity("failed", "cognitive_core", "Reasoning cycle failed", "failed", error=err)
        elif kind == RuntimeEventKind.MEMORY_EVENT:
            ev_type = str(payload.get("type") or "Memory update")
            self._touch("working_memory", status="completed", task=ev_type, edge_id="e-core-mem")
            self._add_activity("completed", "working_memory", f"Memory: {ev_type}", "completed")
        elif kind == RuntimeEventKind.VOICE_STATE_CHANGED:
            phase = str(payload.get("phase") or payload.get("mode") or "active")
            st = "processing" if phase in ("listening", "speaking", "transcribing") else "idle"
            self._touch("voice", status=st, task=f"Voice: {phase}", edge_id="e-core-voice")
        elif kind == RuntimeEventKind.ACTIVITY:
            mod = str(payload.get("module") or "executive")
            action = str(payload.get("action") or payload.get("tool") or "Operation")
            st = str(payload.get("status") or "processing")
            cat = str(payload.get("category") or ("failed" if st == "error" else "active"))
            dur = payload.get("duration_ms")
            err = payload.get("error")
            target_node = "integrations" if mod == "integrations" else (
                "security" if "permission" in mod or "approval" in action.lower() else (
                    "tool_registry" if mod in ("tool", "tools", "tool_registry") else "executive"
                )
            )
            edge = "e-int-core" if target_node == "integrations" else "e-exec-tools"
            self._touch(target_node, status="error" if st in ("error", "failed") else ("waiting" if st == "waiting" else st), task=action, edge_id=edge, error=err, duration_ms=dur)
            self._add_activity(cat, target_node, action, st, integration=payload.get("integration"), duration_ms=dur, error=err, timestamp=now)
        elif kind == RuntimeEventKind.INTELLIGENCE_EVENT:
            title = str(payload.get("title") or "Intelligence update")
            prov = str(payload.get("provider_id") or "integrations")
            self._touch("integrations", status="completed", task=f"Ingested: {title[:40]}", edge_id="e-int-core")
            self._add_activity("monitoring", "integrations", f"Ingested: {title}", "completed", integration=prov, timestamp=now)
        elif kind == RuntimeEventKind.NOTIFICATION:
            title = str(payload.get("title") or "Alert")
            self._touch("notifications", status="completed", task=f"Alert: {title[:40]}", edge_id="e-int-notif")
            self._add_activity("completed", "notifications", f"Proactive alert: {title}", "completed", integration=payload.get("source"), timestamp=now)
        elif kind == RuntimeEventKind.WATCHDOG_ALERT:
            msg = str(payload.get("message") or payload.get("detail") or "Watchdog alert")
            level = str(payload.get("level") or payload.get("severity") or "warning").lower()
            source_mod = str(payload.get("source") or "").lower()
            # Only mark Security & Vault as error for actual security/vault/permission errors;
            # non-fatal runtime warnings (e.g. optional audio/TTS init) are logged in activity without turning Security red.
            is_sec = any(k in source_mod or k in msg.lower() for k in ("security", "permission", "vault", "auth", "policy"))
            if "ConnectionClosedOK" in msg or "connection rejected (auth failed)" in msg or "hf_token" in msg.lower() or "hf hub" in msg.lower():
                self._add_activity("monitoring", "cognitive_core" if "hf" in msg.lower() else "security", msg, "warning", timestamp=now)
            elif is_sec:
                self._touch("security", status="error", task=msg[:48], error=msg)
                self._add_activity("failed", "security", msg, "failed", error=msg, timestamp=now)
            else:
                target = "voice" if "voice" in msg.lower() or "tts" in msg.lower() or "jarvis" in msg.lower() else "cognitive_core"
                if level in ("error", "critical"):
                    self._touch(target, status="error", task=msg[:48], error=msg)
                    self._add_activity("failed", target, msg, "failed", error=msg, timestamp=now)
                else:
                    self._add_activity("monitoring", target, msg, "warning", error=msg, timestamp=now)

    def _add_activity(
        self,
        category: str,
        module: str,
        action: str,
        status: str,
        *,
        integration: str | None = None,
        duration_ms: float | None = None,
        error: str | None = None,
        timestamp: float | None = None,
    ) -> None:
        self._activity.appendleft({
            "id": f"act-{int((timestamp or time.time()) * 1000)}-{len(self._activity)}",
            "timestamp": timestamp or time.time(),
            "category": category,  # active | monitoring | scheduled | completed | failed | waiting_permission
            "module": module,
            "action": action,
            "status": status,
            "integration": integration,
            "duration_ms": duration_ms,
            "error": error,
        })

    def snapshot(self, context: Any) -> dict[str, Any]:
        now = time.time()
        # Decay transient processing/completed states back to idle after 8s, and transient errors after 30s
        for node in self._nodes.values():
            if node.status in ("processing", "completed") and node.last_active_at and (now - node.last_active_at) > 8.0:
                node.status = "idle"
                node.current_task = "Standby"
            elif node.status == "error" and node.last_active_at and (now - node.last_active_at) > 30.0:
                node.status = "idle"
                node.current_task = "Standby"

        # Heartbeat: while TaskEngine reports a live task, keep processing nodes
        # from decaying to idle during long steps.
        task_engine = getattr(context, "task_engine", None)
        if task_engine is not None and hasattr(task_engine, "store"):
            try:
                for t in task_engine.store.list_tasks(limit=10):
                    raw = getattr(t, "status", getattr(t, "state", ""))
                    st = str(getattr(raw, "value", raw)).upper()
                    if st in ("PLANNING", "EXECUTING", "RUNNING", "VERIFYING", "AWAITING_APPROVAL", "READY"):
                        for node in self._nodes.values():
                            if node.status == "processing":
                                node.last_active_at = now
                        break
            except Exception:
                pass

        # Reflect authoritative live backend state
        pe = getattr(context, "permission_engine", None)
        if pe is not None:
            if getattr(pe, "emergency_stopped", False):
                self._nodes["security"].status = "interrupted"
                self._nodes["security"].current_task = "Emergency Stop Engaged"
            elif self._nodes["security"].status == "interrupted":
                self._nodes["security"].status = "idle"
                self._nodes["security"].current_task = "Standby"

        te = getattr(context, "task_engine", None)
        op_state = OperationalState.IDLE
        op_detail = "Standby"
        if pe is not None and getattr(pe, "emergency_stopped", False):
            op_state = OperationalState.PAUSED
            op_detail = "Emergency stop engaged"

        if te is not None and hasattr(te, "store"):
            try:
                tasks = te.store.list_tasks(limit=10)
                def _st(t: Any) -> str:
                    raw = getattr(t, "status", getattr(t, "state", ""))
                    return str(getattr(raw, "value", raw)).upper()

                awaiting = [t for t in tasks if _st(t) == "AWAITING_APPROVAL"]
                blocked = [t for t in tasks if _st(t) in ("BLOCKED", "FAILED", "VERIFICATION_FAILED")]
                verifying = [t for t in tasks if _st(t) in ("EVALUATING", "OBSERVING")]
                planning = [t for t in tasks if _st(t) in ("UNDERSTANDING", "PLANNING", "RISK_ASSESSMENT")]
                running = [t for t in tasks if _st(t) in ("EXECUTING", "RUNNING", "READY")]
                if awaiting:
                    self._nodes["executive"].status = "waiting"
                    self._nodes["executive"].current_task = f"Awaiting approval ({len(awaiting)})"
                    op_state = OperationalState.WAITING_FOR_APPROVAL
                    op_detail = awaiting[0].objective[:64]
                elif blocked and op_state == OperationalState.IDLE:
                    op_state = OperationalState.BLOCKED
                    op_detail = str(getattr(blocked[0], "error", "") or blocked[0].objective)[:80]
                elif verifying and op_state == OperationalState.IDLE:
                    op_state = OperationalState.VERIFYING
                    op_detail = verifying[0].objective[:64]
                elif planning and op_state == OperationalState.IDLE:
                    op_state = OperationalState.PLANNING
                    op_detail = planning[0].objective[:64]
                elif running:
                    self._nodes["executive"].status = "processing"
                    self._nodes["executive"].current_task = running[0].objective[:48]
                    if op_state == OperationalState.IDLE:
                        op_state = OperationalState.WORKING
                        op_detail = running[0].objective[:64]
            except Exception:
                pass

        if op_state == OperationalState.IDLE:
            if self._nodes["cognitive_core"].status == "processing":
                op_state = OperationalState.THINKING
                op_detail = self._nodes["cognitive_core"].current_task
            elif self._nodes["perception"].status == "processing":
                op_state = OperationalState.OBSERVING
                op_detail = self._nodes["perception"].current_task
            elif self._nodes["cognitive_core"].status == "completed":
                op_state = OperationalState.COMPLETED
                op_detail = self._nodes["cognitive_core"].current_task

        im = getattr(context, "integration_manager", None)
        if im is not None:
            connected = [i for i in im.list_integrations() if i.get("connected")]
            if connected:
                self._nodes["integrations"].current_task = f"Monitoring {len(connected)} source(s)"

        pulses = [p for p in self._recent_pulses if (now - p["timestamp"]) < 3.5]
        health = application_health_summary(context.application) if getattr(context, "application", None) else {}

        # Keep global health summary consistent with live node error states
        error_nodes = [n for n in self._nodes.values() if n.status in ("error", "interrupted")]
        if error_nodes and isinstance(health, dict):
            health["node_errors"] = [n.id for n in error_nodes]
            if health.get("overall_status") == "healthy":
                health["overall_status"] = "degraded"

        return {
            "nodes": [n.to_dict() for n in self._nodes.values()],
            "edges": list(STATIC_EDGES),
            "pulses": pulses,
            "activity": list(self._activity)[:60],
            "health": health,
            "operational_state": op_state.value,
            "operational_detail": op_detail,
        }
