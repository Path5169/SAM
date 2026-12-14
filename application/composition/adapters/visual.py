"""Adapter: VisualCortex (capabilities/visual). No lifecycle verbs of its own."""
from __future__ import annotations

from component_registry.metadata.identity import ComponentCategory

from ._base import BaseComponentAdapter


class VisualCortexAdapter(BaseComponentAdapter):
    CATEGORY = ComponentCategory.COGNITIVE
    SUMMARY = "Local visual workflows: create, modify, preview, inspect and export scenes."
    CAPABILITIES = ("create", "modify", "render_preview", "inspect", "export", "undo_redo")
