"""Adapter: SelfCore (self_model), the application's model of itself."""
from __future__ import annotations

from component_registry.metadata.identity import ComponentCategory

from ._base import BaseComponentAdapter


class SelfModelAdapter(BaseComponentAdapter):
    CATEGORY = ComponentCategory.COGNITIVE
    SUMMARY = "Represents the application's own components, status and capabilities."
    CAPABILITIES = ("component_status", "capability_tracking", "self_description")
    INIT_HOOKS = ("on_initialize",)
    ACTIVATE_HOOKS = ("on_activate",)
    SLEEP_HOOKS = ("on_suspend",)
    RECOVER_HOOKS = ("on_resume",)
    SHUTDOWN_HOOKS = ("on_shutdown",)
