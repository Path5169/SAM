"""Adapter: MaintenanceCore (waste cleanup, driven by sleep windows)."""
from __future__ import annotations

from component_registry.metadata.identity import ComponentCategory

from ._base import BaseComponentAdapter


class MaintenanceAdapter(BaseComponentAdapter):
    CATEGORY = ComponentCategory.PROTECTIVE
    SUMMARY = "Housekeeping: detects and cleans waste during sleep windows."
    CAPABILITIES = ("waste_detection", "cleanup_cycles", "cleanup_policies")
    INIT_HOOKS = ("on_initialize",)
    ACTIVATE_HOOKS = ("on_activate",)
    SLEEP_HOOKS = ("on_suspend",)
    RECOVER_HOOKS = ("on_resume",)
    SHUTDOWN_HOOKS = ("on_shutdown",)
