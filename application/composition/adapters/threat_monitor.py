"""Adapter: ThreatMonitor, driven through its in-process native bridge.

The bridge exposes ``start()/stop()/is_running()/call(action, payload)``;
actions: construct, initialize, suspend, resume, shutdown, observe,
integrity_report, register_component, call.
"""
from __future__ import annotations

from component_registry.contracts.health import HealthReport, HealthStatus
from component_registry.metadata.identity import ComponentCategory

from ._base import BaseComponentAdapter

_BAD = {"CRITICAL", "SEVERE", "COMPROMISED"}
_WARN = {"HIGH", "ELEVATED", "NOT_CONSTRUCTED"}


class ThreatMonitorAdapter(BaseComponentAdapter):
    CATEGORY = ComponentCategory.PROTECTIVE
    SUMMARY = "Observes component interactions, scores threats and reports integrity."
    CAPABILITIES = ("observe", "integrity_report", "threat_escalation", "quarantine")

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
        self.phase = "active"           # initialize() already activates the core

    def on_sleep(self) -> None:
        self._guard("sleep", lambda: self.instance.call("suspend"))
        self.phase = "sleeping"

    def on_recover(self) -> None:
        self._guard("recover", lambda: self.instance.call("resume"))
        self.phase = "active"

    def on_shutdown(self) -> None:
        self._guard("shutdown", lambda: self.instance.call("shutdown"))
        self._guard("shutdown", self.instance.stop)
        self.phase = "terminated"

    def probe(self):
        if not self.instance.is_running():
            return HealthReport(HealthStatus.DEGRADED, "bridge not running")
        report = self.instance.call("integrity_report", timeout=5.0) or {}
        level = str(report.get("overallStatus", "UNKNOWN")).upper()
        threats = report.get("activeThreats") or []
        metrics = {"active_threats": float(len(threats)),
                   "registered_components": float(report.get("registeredComponents", 0) or 0)}
        status = (HealthStatus.UNHEALTHY if level in _BAD
                  else HealthStatus.DEGRADED if level in _WARN else HealthStatus.HEALTHY)
        return HealthReport(status, f"integrity={level}", metrics)
