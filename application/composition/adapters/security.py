"""Adapter: SecurityCore. Lifecycle lives on ``core.lifecycle`` (SecurityLifecycleParticipant)."""
from __future__ import annotations

from component_registry.metadata.identity import ComponentCategory

from ._base import BaseComponentAdapter


class SecurityAdapter(BaseComponentAdapter):
    CATEGORY = ComponentCategory.PROTECTIVE
    SUMMARY = "Boundary protection: access control, exposure, privacy and trust."
    CAPABILITIES = ("access_control", "exposure_management", "privacy_shielding", "trust_evaluation")
    INIT_HOOKS = ("on_initialize",)
    ACTIVATE_HOOKS = ("on_activate",)
    SLEEP_HOOKS = ("on_suspend",)
    RECOVER_HOOKS = ("on_resume", "on_activate")
    SHUTDOWN_HOOKS = ("on_shutdown",)

    def lifecycle_target(self):
        return getattr(self.instance, "lifecycle", self.instance)

    def probe(self):
        return self.state_report(getattr(self.lifecycle_target(), "state", None))
