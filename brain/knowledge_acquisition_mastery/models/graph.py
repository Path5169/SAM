"""Graph model compatibility exports for memory and knowledge acquisition."""
from __future__ import annotations

from brain.knowledge.knowledge_graph import Edge as KnowledgeEdge
from brain.knowledge.knowledge_graph import EdgeType, KnowledgeGraph
from brain.knowledge.knowledge_graph import Node as KnowledgeNode

__all__ = ["EdgeType", "KnowledgeEdge", "KnowledgeGraph", "KnowledgeNode"]
