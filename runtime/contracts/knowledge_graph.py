"""
runtime/contracts/knowledge_graph.py

Runtime-layer contract for accessing the KnowledgeGraph through an
already-composed application.

Mirrors runtime.contracts.application's get_brain_instance() pattern:
read-only access via application.adapters, no component source modification.
"""
from __future__ import annotations

from typing import Any

from .application import ApplicationCompositionLike, RuntimeComponentMissingError


def get_knowledge_graph_instance(application: ApplicationCompositionLike) -> Any:
    """
    The live KnowledgeGraphService, unwrapped from KnowledgeGraphAdapter.

    Returns the KnowledgeGraphService if it was admitted into the ComponentRegistry.
    Raises RuntimeComponentMissingError if the KG was not wired during
    compose_application() (e.g. import failure of knowledge_acquisition_mastery).

    Callers should treat the returned service as opaque and use its
    public API: query_concept(), find_related(), store_concept_from_dict(),
    link_concepts_by_label(), get_stats(), is_healthy(), etc.
    """
    adapter = application.adapters.get("knowledge_graph")
    if adapter is None:
        raise RuntimeComponentMissingError("knowledge_graph")
    return adapter.instance


def get_knowledge_graph_safe(application: ApplicationCompositionLike) -> Any | None:
    """
    Like get_knowledge_graph_instance() but returns None instead of raising
    when the KG was not admitted.  Use when the KG is optional for the
    caller's purpose.
    """
    adapter = application.adapters.get("knowledge_graph")
    return adapter.instance if adapter is not None else None
