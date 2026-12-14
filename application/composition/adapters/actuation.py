"""Adapter: ActuationCore (files, terminal, apps, keyboard/mouse, media)."""
from __future__ import annotations

from component_registry.metadata.identity import ComponentCategory

from ._base import BaseComponentAdapter


class ActuationAdapter(BaseComponentAdapter):
    CATEGORY = ComponentCategory.ACTUATION
    SUMMARY = "Executes validated actions on the local machine."
    CAPABILITIES = ("file_ops", "directory_ops", "terminal", "applications", "keyboard", "mouse", "clipboard", "media")
    INIT_HOOKS = ("on_initialize",)       # -> ACTIVE
    ACTIVATE_HOOKS = ("on_activate",)
    SLEEP_HOOKS = ("on_suspend",)
    RECOVER_HOOKS = ("on_resume",)
    SHUTDOWN_HOOKS = ("on_shutdown",)

    def probe(self):
        lifecycle = getattr(self.instance, "lifecycle", None)
        return self.state_report(getattr(lifecycle, "state", None))
