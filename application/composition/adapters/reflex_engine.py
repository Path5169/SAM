"""Adapter: ReflexEngine, driven through its in-process native bridge.

Beyond lifecycle this adapter also *drains the bridge outbox* on every health
probe.  The engine queues Brain notifications and escalations there, and
nothing else consumes them; left alone the lists grow without bound.  Recent
items are kept (bounded) on ``recent_brain_notifications`` / ``recent_escalations``
so they stay inspectable.
"""
from __future__ import annotations

from collections import deque

from component_registry.contracts.health import HealthReport, HealthStatus
from component_registry.metadata.identity import ComponentCategory

from ._base import BaseComponentAdapter


class ReflexEngineAdapter(BaseComponentAdapter):
    CATEGORY = ComponentCategory.CENTRAL
    SUMMARY = "Fast-path reflexes that react to signals without Brain/LLM deliberation."
    CAPABILITIES = ("reflex_execution", "fast_path_processing", "brain_notification", "signal_escalation")
    _OUTBOX_KEEP = 50

    def __init__(self, component_id, instance, **extras):
        super().__init__(component_id, instance, **extras)
        self.recent_brain_notifications: deque = deque(maxlen=self._OUTBOX_KEEP)
        self.recent_escalations: deque = deque(maxlen=self._OUTBOX_KEEP)
        self.drained_notifications = 0
        self.drained_escalations = 0

    def _transition(self, to_state: str) -> None:
        self.instance.call("health_supervisor_transition", {"to": to_state, "triggeredBy": "application"})

    def on_birth(self) -> None:
        def _go():
            self.instance.start()
            self.instance.call("construct", {})
        self._guard("birth", _go)
        self.phase = "born"

    def on_init(self) -> None:
        self._guard("init", lambda: self.instance.call("initialize"))
        self.phase = "initialized"

    def on_activate(self) -> None:
        self._guard("activate", lambda: self._transition("active"))   # makes the engine operational
        self.phase = "active"

    def on_sleep(self) -> None:
        self._guard("sleep", lambda: self._transition("suspended"))
        self.phase = "sleeping"

    def on_recover(self) -> None:
        self._guard("recover", lambda: self._transition("active"))
        self.phase = "active"

    def on_shutdown(self) -> None:
        self._guard("shutdown", lambda: self.instance.call("shutdown"))
        self._guard("shutdown", self.instance.stop)
        self.phase = "terminated"

    def drain_outbox(self) -> None:
        drained = self.instance.call("drain_events", timeout=5.0) or {}
        notes = drained.get("brainNotifications", [])
        escalations = drained.get("escalations", [])
        self.recent_brain_notifications.extend(notes)
        self.recent_escalations.extend(escalations)
        self.drained_notifications += len(notes)
        self.drained_escalations += len(escalations)

    def probe(self):
        if not self.instance.is_running():
            return HealthReport(HealthStatus.DEGRADED, "bridge not running")
        diagnostics = self.instance.call("diagnostics", timeout=5.0)
        if diagnostics is None:
            return HealthReport(HealthStatus.DEGRADED, "reflex engine not constructed yet")
        self._guard("drain", self.drain_outbox)
        total = float(diagnostics.get("totalExecutions", 0) or 0)
        failed = float(diagnostics.get("failedExecutions", 0) or 0)
        metrics = {"executions": total, "failed": failed,
                   "active_reflexes": float(diagnostics.get("activeReflexCount", 0) or 0),
                   "escalations_seen": float(self.drained_escalations)}
        if total >= 10 and failed / total > 0.5:
            return HealthReport(HealthStatus.DEGRADED, f"{int(failed)}/{int(total)} reflex executions failed", metrics)
        return HealthReport(HealthStatus.HEALTHY, f"{int(total)} executions, {int(failed)} failed", metrics)
