"""Adapter: ProgrammingCortex (capabilities/programming). No lifecycle verbs of its own."""
from __future__ import annotations

from component_registry.metadata.identity import ComponentCategory

from ._base import BaseComponentAdapter


class ProgrammingCortexAdapter(BaseComponentAdapter):
    CATEGORY = ComponentCategory.COGNITIVE
    SUMMARY = "Unified engineering path: implement, navigate, validate and evaluate code tasks."
    CAPABILITIES = ("implement", "navigate", "validate_project", "evaluate_task", "consolidate")
