"""In-memory + JSON-persistable Knowledge Graph for SAM."""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

_log = logging.getLogger("sam.knowledge_graph")


class EdgeType(str, Enum):
    RELATED_TO = "related_to"
    DEPENDS_ON = "depends_on"
    PART_OF = "part_of"
    CAUSES = "causes"
    USES = "uses"
    HAS_ISSUE = "has_issue"
    HAS_FEATURE = "has_feature"
    OWNED_BY = "owned_by"


@dataclass
class Node:
    id: str
    type: str = "concept"
    label: str = ""
    attrs: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    concept_id: str | None = None
    topic: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.concept_id is None:
            self.concept_id = self.id
        if self.metadata and not self.attrs:
            self.attrs = dict(self.metadata)
        if not self.label:
            self.label = self.id

    @property
    def attributes(self) -> dict[str, Any]:
        return self.attrs


@dataclass
class Edge:
    source_id: str = ""
    relation: str = "related_to"
    target_id: str = ""
    confidence: float = 1.0
    created_at: float = field(default_factory=time.time)
    source_node_id: str | None = None
    target_node_id: str | None = None
    edge_type: EdgeType | str | None = None
    weight: float | None = None

    def __post_init__(self) -> None:
        if not self.source_id and self.source_node_id:
            self.source_id = self.source_node_id
        if not self.target_id and self.target_node_id:
            self.target_id = self.target_node_id
        if self.edge_type is not None:
            self.relation = (
                self.edge_type.value
                if isinstance(self.edge_type, Enum)
                else str(self.edge_type)
            )
        if self.weight is not None:
            self.confidence = float(self.weight)


class KnowledgeGraph:
    """Lightweight, deterministic entity-relationship graph."""

    def __init__(self, persist_path: str | Path | None = None) -> None:
        self.persist_path = Path(persist_path) if persist_path else None
        self._nodes: dict[str, Node] = {}
        self._edges: list[Edge] = []
        if self.persist_path and self.persist_path.is_file():
            self._load()

    def add_node(
        self,
        node: Node | None = None,
        *,
        id: str | None = None,
        type: str = "concept",
        label: str = "",
        **attrs: Any,
    ) -> Node:
        if node is None:
            if not id:
                raise ValueError("Node id is required.")
            node = Node(id=id, type=type, label=label or id, attrs=dict(attrs))
        self._nodes[node.id] = node
        return node

    def add_edge(
        self,
        source_or_edge: str | Edge,
        relation: str = "related_to",
        target_id: str | None = None,
        *,
        confidence: float = 1.0,
    ) -> Edge:
        if isinstance(source_or_edge, Edge):
            edge = source_or_edge
        else:
            if target_id is None:
                raise ValueError("target_id is required when adding edge by ids.")
            edge = Edge(
                source_id=source_or_edge,
                relation=relation,
                target_id=target_id,
                confidence=float(confidence),
            )
        self._edges.append(edge)
        return edge

    def get_node(self, node_id: str) -> Node | None:
        return self._nodes.get(node_id)

    def neighbors(self, node_id: str, relation: str | None = None) -> list[Node]:
        out: list[Node] = []
        for e in self._edges:
            if relation is not None and e.relation != relation:
                continue
            if e.source_id == node_id and e.target_id in self._nodes:
                out.append(self._nodes[e.target_id])
            elif e.target_id == node_id and e.source_id in self._nodes:
                out.append(self._nodes[e.source_id])
        return out

    def query_subgraph(
        self,
        node_id: str | None = None,
        depth: int = 1,
        *,
        keywords: list[str] | None = None,
        hops: int = 1,
        max_nodes: int = 10,
    ) -> Any:
        if keywords is not None:
            terms = [str(k).casefold() for k in keywords if str(k).strip()]
            matched: list[Node] = []
            seen: set[str] = set()
            for n in self._nodes.values():
                hay = f"{n.id} {n.label} {n.type} {n.attrs}".casefold()
                if any(t in hay for t in terms):
                    matched.append(n)
                    seen.add(n.id)
                    if len(matched) >= max_nodes:
                        break
            return matched

        visited: set[str] = set()
        frontier = [node_id] if node_id and node_id in self._nodes else []
        nodes: list[Node] = []
        edges: list[Edge] = []
        for _ in range(max(1, depth)):
            next_frontier: list[str] = []
            for nid in frontier:
                if nid in visited or nid not in self._nodes:
                    continue
                visited.add(nid)
                nodes.append(self._nodes[nid])
                for e in self._edges:
                    if e.source_id == nid:
                        edges.append(e)
                        if e.target_id not in visited:
                            next_frontier.append(e.target_id)
                    elif e.target_id == nid:
                        edges.append(e)
                        if e.source_id not in visited:
                            next_frontier.append(e.source_id)
            frontier = next_frontier
        return {"nodes": nodes, "edges": edges}

    def context_for(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        q = (query or "").strip().casefold()
        if not q:
            return []
        terms = [t for t in q.split() if len(t) > 1]
        scored: list[tuple[int, Node]] = []
        for node in self._nodes.values():
            hay = f"{node.id} {node.label} {node.type}".casefold()
            score = sum(1 for t in terms if t in hay)
            if score > 0:
                scored.append((score, node))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            {"id": n.id, "type": n.type, "label": n.label, "score": s, "attrs": n.attrs}
            for s, n in scored[:limit]
        ]

    def find_similar(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        return self.context_for(query, limit=limit)

    def get_stats(self) -> dict[str, int]:
        return {
            "total_nodes": len(self._nodes),
            "total_edges": len(self._edges),
            "total_topics": sum(1 for n in self._nodes.values() if n.type == "topic"),
        }

    def is_healthy(self) -> bool:
        return True

    def health_detail(self) -> str:
        stats = self.get_stats()
        return f"{stats['total_nodes']} nodes, {stats['total_edges']} edges"

    def save(self) -> None:
        if not self.persist_path:
            return
        self.persist_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "nodes": [
                {
                    "id": n.id,
                    "type": n.type,
                    "label": n.label,
                    "attrs": n.attrs,
                    "created_at": n.created_at,
                }
                for n in self._nodes.values()
            ],
            "edges": [
                {
                    "source_id": e.source_id,
                    "relation": e.relation,
                    "target_id": e.target_id,
                    "confidence": e.confidence,
                    "created_at": e.created_at,
                }
                for e in self._edges
            ],
        }
        # Atomic write: a crash mid-write must never truncate the live file.
        tmp_path = self.persist_path.with_name(self.persist_path.name + ".tmp")
        tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_path, self.persist_path)

    def _load(self) -> None:
        try:
            raw = json.loads(self.persist_path.read_text(encoding="utf-8"))
            # Parse everything first so a bad record cannot leave a half-loaded graph.
            nodes = [
                Node(
                    id=n["id"],
                    type=n.get("type", "concept"),
                    label=n.get("label", n["id"]),
                    attrs=dict(n.get("attrs") or {}),
                    created_at=float(n.get("created_at") or time.time()),
                )
                for n in raw.get("nodes") or []
            ]
            edges = [
                Edge(
                    source_id=e["source_id"],
                    relation=e.get("relation", "related_to"),
                    target_id=e["target_id"],
                    confidence=float(e.get("confidence", 1.0)),
                    created_at=float(e.get("created_at") or time.time()),
                )
                for e in raw.get("edges") or []
            ]
        except Exception as exc:
            self._quarantine_unreadable(exc)
            return
        for node in nodes:
            self.add_node(node)
        for edge in edges:
            self.add_edge(edge)

    def _quarantine_unreadable(self, exc: Exception) -> None:
        """Move an unreadable graph file aside so the next save() cannot overwrite it."""
        backup = self.persist_path.with_name(
            f"{self.persist_path.name}.corrupt-{time.strftime('%Y%m%d-%H%M%S')}"
        )
        try:
            os.replace(self.persist_path, backup)
            _log.warning(
                "Knowledge graph file %s could not be loaded (%r); preserved as %s and starting empty",
                self.persist_path, exc, backup,
            )
        except OSError as move_exc:
            _log.error(
                "Knowledge graph file %s could not be loaded (%r) and could not be moved aside (%r)",
                self.persist_path, exc, move_exc,
            )
