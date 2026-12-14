"""Singleton KnowledgeGraph service accessor."""
from __future__ import annotations

from brain.knowledge.knowledge_graph import KnowledgeGraph
from config.app_paths import data_root

_SERVICE: KnowledgeGraph | None = None


def get_service() -> KnowledgeGraph:
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = KnowledgeGraph(persist_path=data_root() / "data" / "knowledge_graph.json")
    return _SERVICE
