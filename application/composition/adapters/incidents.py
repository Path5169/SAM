"""Adapter: PainCore (signals/incidents). The lifecycle lives on ``core.lifecycle``;
without activating it ``PainCore.intake()`` silently drops every report."""
from __future__ import annotations

from component_registry.metadata.identity import ComponentCategory

from ._base import BaseComponentAdapter


class IncidentsAdapter(BaseComponentAdapter):
    CATEGORY = ComponentCategory.PROTECTIVE
    SUMMARY = "Incident/pain signalling: aggregates evidence of damage, strain and risk."
    CAPABILITIES = ("incident_intake", "severity_assessment", "escalation", "recovery_tracking")
    INIT_HOOKS = ("initialize",)
    ACTIVATE_HOOKS = ("activate",)
    SLEEP_HOOKS = ("suspend",)
    RECOVER_HOOKS = ("resume",)
    SHUTDOWN_HOOKS = ("shutdown",)

    def lifecycle_target(self):
        return getattr(self.instance, "lifecycle", self.instance)

    def probe(self):
        active = len(self.instance.active_states())
        return self.state_report(getattr(self.lifecycle_target(), "state", None), active_incidents=active)
