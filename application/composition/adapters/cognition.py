"""Adapter: CognitivePipeline (cognitive evolution). Stateless; no lifecycle verbs."""
from __future__ import annotations

from component_registry.metadata.identity import ComponentCategory

from ._base import BaseComponentAdapter


class CognitiveEvolutionAdapter(BaseComponentAdapter):
    CATEGORY = ComponentCategory.COGNITIVE
    SUMMARY = "Cortex/engine pipeline that evolves cognition from experience."
    CAPABILITIES = ("cognitive_pipeline", "cortices", "engines")
