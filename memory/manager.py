"""memory/manager.py

Unified Memory Manager for SAM Cognitive Architecture (Definitive Architecture Layer 5).
Coordinates all memory tiers:
  - Working Memory: immediate context, active focus, scratchpad
  - Episodic Memory: experiences, past interactions, task outcomes
  - Semantic Memory: facts, concepts, domain knowledge
  - Procedural Memory: learned skills, workflows, tool execution patterns
  - Knowledge Graph: entity-relationship graph, similarity search, context expansion
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from .core.memory_core import MemoryCore
from .core.models import (
    MemoryType,
    RecallQuery,
    RecallResult,
    SalienceLevel,
)
from brain.knowledge.knowledge_graph import KnowledgeGraph, Node
from security.redaction import redact_structure, redact_text

_log = logging.getLogger("sam.memory.manager")


@dataclass
class WorkingContext:
    active_focus: str | None = None
    scratchpad: dict[str, Any] = field(default_factory=dict)
    conversation_turns: list[dict[str, Any]] = field(default_factory=list)
    active_task_id: str | None = None


@dataclass
class UnifiedRecallItem:
    source_tier: str  # "working", "episodic", "semantic", "procedural", "graph"
    content: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class UnifiedRecallResult:
    query: str
    items: list[UnifiedRecallItem] = field(default_factory=list)
    graph_context: list[str] = field(default_factory=list)


class MemoryManager:
    """The central unified memory manager for SAM.

    Integrates MemoryCore (episodic, semantic, procedural, working traces + SQLite persistence)
    with the semantic KnowledgeGraph (graph traversal, concept clustering, similarity matching).
    """

    def __init__(
        self,
        db_path: str | Path | None = None,
        knowledge_graph: KnowledgeGraph | None = None,
        memory_core: MemoryCore | None = None,
    ) -> None:
        if db_path is not None:
            self.db_path = str(db_path)
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        else:
            self.db_path = None

        if memory_core is not None:
            self.core = memory_core
            lifecycle = getattr(self.core, "_lifecycle", None)
            state_val = getattr(getattr(lifecycle, "state", None), "value", None)
            if state_val in (None, "created", "stopped") and hasattr(self.core, "initialize"):
                self.core.initialize()
        else:
            self.core = MemoryCore(db_path=self.db_path)
            self.core.initialize()

        self.graph = knowledge_graph or KnowledgeGraph()
        self._working_context = WorkingContext()
        self._scratchpad_expiry: dict[str, float] = {}

        # Re-hydrate knowledge graph from persistent core traces
        self._hydrate_graph_from_core()

        _log.info("MemoryManager initialized (db=%s, graph_nodes=%d)", self.db_path, len(self.graph._nodes))

    def _graph_add_node(self, node_id: str, node_type: str, label: str, **attrs: Any) -> None:
        """Add a node to whichever KnowledgeGraph implementation is attached."""
        if hasattr(self.graph, "query_subgraph"):
            self.graph.add_node(id=node_id, type=node_type, label=label, **attrs)
            return
        from brain.knowledge_acquisition_mastery.models.graph import KnowledgeNode
        self.graph.add_node(KnowledgeNode(
            id=node_id,
            concept_id=node_id,
            label=label,
            topic=str(attrs.get("category") or attrs.get("domain") or node_type),
            metadata={"type": node_type, **attrs},
        ))

    def _graph_add_edge(self, source_id: str, relation: str, target_id: str, confidence: float = 1.0) -> None:
        """Add an edge to whichever KnowledgeGraph implementation is attached."""
        if hasattr(self.graph, "query_subgraph"):
            self.graph.add_edge(source_id, relation, target_id, confidence=confidence)
            return
        from brain.knowledge_acquisition_mastery.models.graph import EdgeType, KnowledgeEdge
        edge_type = EdgeType.RELATED_TO
        for member in EdgeType:
            if member.value == relation:
                edge_type = member
                break
        self.graph.add_edge(KnowledgeEdge(
            source_node_id=source_id,
            target_node_id=target_id,
            edge_type=edge_type,
            weight=confidence,
        ))

    def _hydrate_graph_from_core(self) -> None:
        """Reconstruct the semantic KnowledgeGraph nodes and relations from persisted core traces."""
        try:
            traces = self.core._all_memories()
            for trace in traces:
                if trace.memory_type == MemoryType.SEMANTIC and hasattr(trace, "concept") and trace.concept:
                    concept = trace.concept
                    concept_id = f"concept_{concept.lower().replace(' ', '_')}"
                    content_attrs = trace.content.get("attributes", {}) if isinstance(trace.content, dict) else {}
                    self._graph_add_node(
                        concept_id,
                        "concept",
                        concept,
                        definition=getattr(trace, "definition", ""),
                        category=getattr(trace, "category", ""),
                        confidence=getattr(trace, "confidence", 1.0),
                        **content_attrs,
                    )
                elif trace.memory_type == MemoryType.EPISODIC and isinstance(trace.content, dict) and "task_id" in trace.content:
                    c = trace.content
                    task_id = c["task_id"]
                    self._graph_add_node(
                        f"task_{task_id}",
                        "task_outcome",
                        c.get("title", task_id),
                        title=c.get("title", ""),
                        success=c.get("success", False),
                        output=c.get("output", ""),
                        steps=c.get("steps", []),
                    )
                elif trace.memory_type == MemoryType.EPISODIC and isinstance(trace.content, dict) and trace.content.get("kind") == "project_record":
                    c = trace.content
                    pid = c.get("project_id", "")
                    if pid:
                        self._hydrate_project_graph(c)
                elif trace.memory_type == MemoryType.EPISODIC and isinstance(trace.content, dict) and trace.content.get("kind") == "decision_record":
                    c = trace.content
                    pid = c.get("project_id", "")
                    if pid:
                        self._graph_add_node(
                            f"decision_{trace.id}",
                            "decision",
                            f"[{pid}] {str(c.get('decision', ''))[:60]}",
                            project_id=pid,
                            problem=c.get("problem", ""),
                            outcome=c.get("outcome", ""),
                            still_relevant=c.get("still_relevant", True),
                        )
                        self._graph_add_edge(f"project_{pid}", "has_decision", f"decision_{trace.id}", confidence=1.0)
                elif trace.memory_type == MemoryType.PROCEDURAL and hasattr(trace, "skill_name") and trace.skill_name:
                    skill_name = trace.skill_name
                    skill_node_id = f"skill_{skill_name.lower().replace(' ', '_')}"
                    self._graph_add_node(
                        skill_node_id,
                        "skill",
                        skill_name,
                        domain=getattr(trace, "domain", ""),
                        step_count=len(getattr(trace, "steps", [])),
                    )
        except Exception as exc:
            _log.warning("Could not hydrate graph from core: %s", exc)

    def close(self) -> None:
        self.core.shutdown()

    def __enter__(self) -> MemoryManager:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    # --- Working Memory ---

    def set_focus(self, focus: str, task_id: str | None = None) -> None:
        self._working_context.active_focus = focus
        if task_id is not None:
            self._working_context.active_task_id = task_id
        # Also mirror to MemoryCore working memory slot
        self.core._working.push(
            content={"focus": focus, "task_id": task_id},
            label="focus",
            ttl_seconds=3600,
        )

    def set_scratchpad(self, key: str, value: Any, ttl_seconds: float = 300.0) -> None:
        self._working_context.scratchpad[key] = value
        self._scratchpad_expiry[key] = time.time() + ttl_seconds
        self.core._working.push(
            content=value if isinstance(value, dict) else {"val": value},
            label=f"scratch:{key}",
            ttl_seconds=int(ttl_seconds),
        )

    def get_scratchpad(self, key: str) -> Any | None:
        now = time.time()
        expiry = self._scratchpad_expiry.get(key)
        if expiry and now > expiry:
            self._working_context.scratchpad.pop(key, None)
            self._scratchpad_expiry.pop(key, None)
            return None
        return self._working_context.scratchpad.get(key)

    def get_working_context(self) -> WorkingContext:
        # Clean expired scratchpad entries
        now = time.time()
        expired = [k for k, exp in self._scratchpad_expiry.items() if now > exp]
        for k in expired:
            self._working_context.scratchpad.pop(k, None)
            self._scratchpad_expiry.pop(k, None)
        return self._working_context

    # --- Conversation & Episodic Memory ---

    def remember_turn(self, role: str, content: str, metadata: dict[str, Any] | None = None) -> str:
        safe_content = redact_text(content).text
        safe_meta = redact_structure(metadata or {})
        turn = {
            "role": role,
            "content": safe_content,
            "timestamp": time.time(),
            "metadata": safe_meta,
        }
        self._working_context.conversation_turns.append(turn)
        if len(self._working_context.conversation_turns) > 30:
            self._working_context.conversation_turns.pop(0)

        # Store episodic trace in core
        trace = self.core.remember_experience(
            content={"role": role, "text": safe_content, **safe_meta},
            participants=[role, "SAM"],
            salience=SalienceLevel.HIGH if role == "user" else SalienceLevel.NORMAL,
            source="conversation",
            tags={"conversation", role},
        )
        return trace.id

    def record_task_outcome(
        self,
        task_id: str,
        title: str,
        steps: list[dict[str, Any]],
        success: bool,
        output: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Record completed task into episodic memory and link into knowledge graph."""
        outcome_str = "SUCCESS" if success else "FAILED"
        safe_output = redact_text(output).text
        safe_steps = redact_structure(steps)
        safe_meta = redact_structure(metadata or {})
        trace = self.core.remember_experience(
            content={
                "task_id": task_id,
                "title": redact_text(title).text,
                "steps_count": len(safe_steps),
                "steps": safe_steps,
                "success": success,
                "output": safe_output,
                **safe_meta,
            },
            outcome=f"{outcome_str}: {safe_output[:100]}",
            emotional_valence=0.5 if success else -0.5,
            salience=SalienceLevel.HIGH,
            reward_signal=1.0 if success else 0.0,
            pain_signal=0.8 if not success else 0.0,
            tags={"task", outcome_str.lower()},
            source="task_engine",
        )

        # Add to knowledge graph as entity
        node_id = f"task_{task_id}"
        self._graph_add_node(
            node_id,
            "task_outcome",
            f"Task: {title[:60]}",
            task_id=task_id,
            success=success,
            output=output[:200],
        )

        return trace.id

    # --- Semantic Memory & Knowledge Graph ---

    def learn_concept(
        self,
        concept: str,
        definition: str = "",
        category: str = "",
        related_concepts: list[str] | None = None,
        confidence: float = 1.0,
        **attributes: Any,
    ) -> str:
        """Store concept in both semantic trace store and directed knowledge graph."""
        rel_dict: dict[str, list[str]] = {}
        if related_concepts:
            rel_dict["related_to"] = related_concepts

        flattened_attrs = dict(attributes)
        if "attributes" in flattened_attrs and isinstance(flattened_attrs["attributes"], dict):
            nested = flattened_attrs.pop("attributes")
            flattened_attrs.update(nested)

        trace = self.core.learn(
            concept=concept,
            definition=definition,
            category=category,
            content={"attributes": flattened_attrs},
            confidence=confidence,
            knowledge_relations=rel_dict,
            tags={category} if category else set(),
            source="learning",
        )

        # Add to knowledge graph
        concept_id = f"concept_{concept.lower().replace(' ', '_')}"
        self._graph_add_node(
            concept_id,
            "concept",
            concept,
            definition=definition,
            category=category,
            confidence=confidence,
            **flattened_attrs,
        )

        # Connect edges to related concepts
        if related_concepts:
            for related in related_concepts:
                rel_id = f"concept_{related.lower().replace(' ', '_')}"
                if rel_id not in self.graph._nodes:
                    self._graph_add_node(rel_id, "concept", related)
                self._graph_add_edge(concept_id, "related_to", rel_id, confidence=confidence)

        return trace.id

    # --- Procedural Memory ---

    def learn_skill(
        self,
        skill_name: str,
        steps: list[dict[str, Any]],
        preconditions: dict[str, Any] | None = None,
        postconditions: dict[str, Any] | None = None,
        domain: str = "",
    ) -> str:
        """Learn or update a procedural skill."""
        trace = self.core.learn_skill(
            skill_name=skill_name,
            steps=steps,
            preconditions=preconditions,
            postconditions=postconditions,
            domain=domain,
            tags={domain} if domain else set(),
            source="procedural_learning",
        )

        skill_node_id = f"skill_{skill_name.lower().replace(' ', '_')}"
        self._graph_add_node(
            skill_node_id,
            "skill",
            skill_name,
            domain=domain,
            step_count=len(steps),
        )

        return trace.id

    # --- Unified Recall ---

    def recall(
        self,
        query: str,
        limit: int = 5,
        memory_types: list[str] | None = None,
    ) -> UnifiedRecallResult:
        """Unified multi-tier recall across working, episodic, semantic, procedural, and graph."""
        results: list[UnifiedRecallItem] = []

        # 1. Check Working Memory scratchpad & focus
        q_lower = query.lower()
        if self._working_context.active_focus and q_lower in self._working_context.active_focus.lower():
            results.append(
                UnifiedRecallItem(
                    source_tier="working",
                    content=f"Active Focus: {self._working_context.active_focus}",
                    score=1.0,
                    metadata={"task_id": self._working_context.active_task_id},
                )
            )

        for k, v in self.get_working_context().scratchpad.items():
            if q_lower in k.lower() or q_lower in str(v).lower():
                results.append(
                    UnifiedRecallItem(
                        source_tier="working",
                        content=f"Scratchpad [{k}]: {v}",
                        score=0.9,
                    )
                )

        # 2. Query MemoryCore traces
        mapped_types: list[MemoryType] = []
        if memory_types:
            type_map = {
                "episodic": MemoryType.EPISODIC,
                "semantic": MemoryType.SEMANTIC,
                "procedural": MemoryType.PROCEDURAL,
            }
            mapped_types = [type_map[t] for t in memory_types if t in type_map]

        core_query = RecallQuery(
            query_text=query,
            max_results=limit,
            memory_types=mapped_types,
        )
        core_hits = self.core.recall(core_query)
        for hit in core_hits:
            m_type = getattr(hit.memory, "memory_type", "memory")
            tier_name = m_type.value if hasattr(m_type, "value") else str(m_type)
            content_summary = str(hit.memory.content)[:200]
            results.append(
                UnifiedRecallItem(
                    source_tier=tier_name,
                    content=content_summary,
                    score=hit.relevance_score,
                    metadata={"id": hit.memory.id, "salience": str(hit.memory.salience)},
                )
            )

        # 3. Query Knowledge Graph (supports both brain.knowledge.KnowledgeGraph and KAMS KnowledgeGraph)
        keywords = [w for w in query.split() if len(w) > 2]
        graph_nodes = []
        if keywords:
            if hasattr(self.graph, "query_subgraph"):
                graph_nodes = self.graph.query_subgraph(keywords=keywords, hops=1, max_nodes=5)
            elif hasattr(self.graph, "find_nodes"):
                graph_nodes = self.graph.find_nodes(keywords[0])[:5]
            elif hasattr(self.graph, "_nodes"):
                kw_lower = [k.lower() for k in keywords]
                for gnode in getattr(self.graph, "_nodes", {}).values():
                    lbl = str(getattr(gnode, "label", "") or getattr(gnode, "name", "")).lower()
                    if any(k in lbl for k in kw_lower):
                        graph_nodes.append(gnode)
                        if len(graph_nodes) >= 5:
                            break
        graph_context: list[str] = []
        for gnode in graph_nodes:
            ntype = str(getattr(gnode, "type", None) or getattr(gnode, "node_type", None) or "concept")
            nlabel = str(getattr(gnode, "label", None) or getattr(gnode, "name", None) or getattr(gnode, "id", ""))
            nattrs = getattr(gnode, "attributes", None) or getattr(gnode, "metadata", None) or {}
            summary = f"{ntype.capitalize()} '{nlabel}'"
            if isinstance(nattrs, dict) and "definition" in nattrs:
                summary += f": {nattrs['definition']}"
            graph_context.append(summary)
            results.append(
                UnifiedRecallItem(
                    source_tier="graph",
                    content=summary,
                    score=0.75,
                    metadata={"node_id": getattr(gnode, "id", nlabel), "type": ntype},
                )
            )

        # Sort combined results by score descending
        results.sort(key=lambda x: x.score, reverse=True)
        return UnifiedRecallResult(
            query=query,
            items=results[:limit],
            graph_context=graph_context,
        )

    # --- Consolidation ---

    def consolidate(self) -> dict[str, Any]:
        """Perform consolidation across stores: memory core consolidation + graph decay."""
        report = self.core.sleep_consolidation(depth=1.5)
        decayed_nodes = self.graph.temporal_decay(decay_rate=0.02) if hasattr(self.graph, "temporal_decay") else 0
        pruned_edges = (
            self.graph.confidence_filter(min_confidence=0.30)
            if hasattr(self.graph, "confidence_filter")
            else (self.graph.prune_weak_edges(min_weight=0.30) if hasattr(self.graph, "prune_weak_edges") else 0)
        )
        return {
            "consolidation_report": str(report),
            "decayed_nodes": decayed_nodes,
            "pruned_edges": pruned_edges,
        }

    # --- Decision & Outcome History ---

    def record_decision(
        self,
        *,
        project_id: str,
        problem: str,
        decision: str,
        rationale: str,
        alternatives: list[str] | None = None,
        assumptions: list[str] | None = None,
        outcome: str = "pending",
        still_relevant: bool = True,
    ) -> str:
        """Persist an engineering decision record with alternatives, assumptions, and outcome."""
        payload = redact_structure({
            "kind": "decision_record",
            "project_id": project_id,
            "problem": problem,
            "alternatives": list(alternatives or []),
            "decision": decision,
            "rationale": rationale,
            "assumptions": list(assumptions or []),
            "outcome": outcome,
            "still_relevant": still_relevant,
            "recorded_at": time.time(),
        })
        trace = self.core.remember_experience(
            content=payload,
            outcome=f"{decision[:80]} -> {outcome[:80]}",
            salience=SalienceLevel.HIGH,
            tags={"decision", f"project:{project_id}"},
            source="decision_memory",
        )
        node_id = f"decision_{trace.id}"
        self._graph_add_node(
            node_id,
            "decision",
            f"[{project_id}] {decision[:60]}",
            project_id=project_id,
            problem=payload["problem"],
            outcome=payload["outcome"],
            still_relevant=still_relevant,
        )
        return trace.id

    def recall_decisions(self, project_id: str | None = None, *, only_relevant: bool = True, limit: int = 10) -> list[dict[str, Any]]:
        """Retrieve stored decision records, optionally filtered by project and relevance."""
        decisions: list[dict[str, Any]] = []
        for trace in reversed(self.core._all_memories()):
            content = getattr(trace, "content", None)
            if not isinstance(content, dict) or content.get("kind") != "decision_record":
                continue
            if project_id and content.get("project_id") != project_id:
                continue
            if only_relevant and not content.get("still_relevant", True):
                continue
            decisions.append({"id": trace.id, **content})
            if len(decisions) >= limit:
                break
        return decisions

    # --- Companion Project Memory & Knowledge Graph Continuity ---

    @staticmethod
    def _slug(value: str) -> str:
        return "_".join(value.strip().lower().split())

    def _hydrate_project_graph(self, data: dict[str, Any]) -> None:
        pid = data.get("project_id", "")
        if not pid:
            return
        proj_node = f"project_{pid}"
        self._graph_add_node("user_principal", "user", "Mr. Parth")
        self._graph_add_node(
            proj_node,
            "project",
            data.get("name", pid),
            project_id=pid,
            status=data.get("status", "active"),
            architecture=data.get("architecture", ""),
        )
        self._graph_add_edge("user_principal", "owns", proj_node, confidence=1.0)
        for feat in data.get("features") or []:
            f_node = f"feature_{self._slug(str(feat))}"
            self._graph_add_node(f_node, "feature", str(feat), project_id=pid)
            self._graph_add_edge(proj_node, "contains", f_node, confidence=1.0)
        for dep in data.get("dependencies") or []:
            c_node = f"component_{self._slug(str(dep))}"
            self._graph_add_node(c_node, "component", str(dep), project_id=pid)
            self._graph_add_edge(proj_node, "depends_on", c_node, confidence=0.95)
        for issue in data.get("issues") or []:
            i_node = f"issue_{self._slug(str(issue)[:48])}"
            self._graph_add_node(i_node, "issue", str(issue), project_id=pid)
            self._graph_add_edge(proj_node, "has_issue", i_node, confidence=0.95)

    def remember_project(
        self,
        project_id: str,
        name: str,
        *,
        description: str = "",
        architecture: str = "",
        features: list[str] | None = None,
        issues: list[str] | None = None,
        dependencies: list[str] | None = None,
        deadlines: list[dict[str, Any]] | None = None,
        status: str = "active",
        provenance: str = "observed",
        evidence: str = "",
    ) -> str:
        """Persist or update structured project memory and link it in the Knowledge Graph."""
        existing = self.recall_project(project_id)
        merged_features = list(dict.fromkeys([*(existing.get("features", []) if existing else []), *(features or [])]))
        merged_issues = list(dict.fromkeys([*(existing.get("issues", []) if existing else []), *(issues or [])]))
        merged_deps = list(dict.fromkeys([*(existing.get("dependencies", []) if existing else []), *(dependencies or [])]))
        merged_deadlines = list(deadlines) if deadlines is not None else list((existing or {}).get("deadlines", []))

        payload = redact_structure({
            "kind": "project_record",
            "project_id": project_id,
            "name": name or (existing or {}).get("name", project_id),
            "description": description or (existing or {}).get("description", ""),
            "architecture": architecture or (existing or {}).get("architecture", ""),
            "features": merged_features,
            "issues": merged_issues,
            "dependencies": merged_deps,
            "deadlines": merged_deadlines,
            "status": status,
            "provenance": provenance,
            "evidence": evidence,
            "updated_at": time.time(),
        })
        trace = self.core.remember_experience(
            content=payload,
            outcome=f"Project {project_id}: {status}",
            salience=SalienceLevel.HIGH,
            tags={"project", f"project:{project_id}"},
            source=f"project_memory:{provenance}",
        )
        self._hydrate_project_graph(payload)
        return trace.id

    def link_project_entity(
        self,
        project_id: str,
        *,
        feature: str | None = None,
        component: str | None = None,
        issue: str | None = None,
        decision_id: str | None = None,
        evidence: str = "",
    ) -> None:
        """Create evidence-backed Knowledge Graph links for a project."""
        proj_node = f"project_{project_id}"
        self._graph_add_node("user_principal", "user", "Mr. Parth")
        if proj_node not in getattr(self.graph, "_nodes", {}):
            self._graph_add_node(proj_node, "project", project_id, project_id=project_id, evidence=evidence)
        self._graph_add_edge("user_principal", "owns", proj_node, confidence=1.0)

        f_node = None
        if feature:
            f_node = f"feature_{self._slug(feature)}"
            self._graph_add_node(f_node, "feature", feature, project_id=project_id, evidence=evidence)
            self._graph_add_edge(proj_node, "contains", f_node, confidence=1.0)

        c_node = None
        if component:
            c_node = f"component_{self._slug(component)}"
            self._graph_add_node(c_node, "component", component, project_id=project_id, evidence=evidence)
            if f_node:
                self._graph_add_edge(f_node, "depends_on", c_node, confidence=0.95)
            else:
                self._graph_add_edge(proj_node, "depends_on", c_node, confidence=0.95)

        i_node = None
        if issue:
            i_node = f"issue_{self._slug(issue[:48])}"
            self._graph_add_node(i_node, "issue", issue, project_id=project_id, evidence=evidence)
            target_parent = c_node or f_node or proj_node
            self._graph_add_edge(target_parent, "has_issue", i_node, confidence=0.95)

        if decision_id and i_node:
            d_node = f"decision_{decision_id}"
            if d_node not in getattr(self.graph, "_nodes", {}):
                self._graph_add_node(d_node, "decision", decision_id, project_id=project_id, evidence=evidence)
            self._graph_add_edge(i_node, "resolved_by", d_node, confidence=1.0)

    def recall_project(self, project_id_or_name: str) -> dict[str, Any] | None:
        """Retrieve the latest persisted state for a project by ID or name."""
        needle = project_id_or_name.strip().lower()
        for trace in reversed(self.core._all_memories()):
            content = getattr(trace, "content", None)
            if not isinstance(content, dict) or content.get("kind") != "project_record":
                continue
            pid = str(content.get("project_id", "")).lower()
            pname = str(content.get("name", "")).lower()
            if needle == pid or needle == pname or (needle and (needle in pid or needle in pname)):
                decisions = self.recall_decisions(project_id=content.get("project_id"), limit=5)
                return {"id": trace.id, **content, "decisions": decisions}
        return None

    def list_projects(self, *, limit: int = 20) -> list[dict[str, Any]]:
        """List latest state of all known projects."""
        seen: dict[str, dict[str, Any]] = {}
        for trace in reversed(self.core._all_memories()):
            content = getattr(trace, "content", None)
            if not isinstance(content, dict) or content.get("kind") != "project_record":
                continue
            pid = content.get("project_id")
            if pid and pid not in seen:
                seen[pid] = {"id": trace.id, **content}
                if len(seen) >= limit:
                    break
        return list(seen.values())

    def resolve_project_continuation(self, hint: str = "") -> dict[str, Any] | None:
        """Resolve 'continue what we were doing' to the most relevant active project."""
        if hint:
            matched = self.recall_project(hint)
            if matched is not None:
                return matched
        projects = self.list_projects(limit=20)
        active = [p for p in projects if p.get("status", "active") == "active"]
        if active:
            active.sort(key=lambda p: float(p.get("updated_at", 0.0)), reverse=True)
            top = active[0]
            top["decisions"] = self.recall_decisions(project_id=top.get("project_id"), limit=5)
            return top
        return projects[0] if projects else None

    # --- Preference Memory (Explicit vs Inferred, Correctable) ---

    @staticmethod
    def _provenance_rank(provenance: str) -> int:
        return {"explicit_user": 3, "observed": 2, "inferred": 1}.get(provenance, 1)

    def set_preference(
        self,
        key: str,
        value: Any,
        *,
        provenance: str = "explicit_user",
        confidence: float = 1.0,
        evidence: str = "",
        allow_override_explicit: bool = False,
    ) -> str:
        """Store a user preference with provenance and confidence.

        Inferred preferences cannot silently overwrite explicit user statements.
        """
        existing = self.get_preference(key)
        if existing is not None and not allow_override_explicit:
            if existing.get("provenance") == "explicit_user" and provenance != "explicit_user":
                return str(existing.get("id", ""))

        safe_val = redact_structure(value)
        payload = redact_structure({
            "kind": "preference_record",
            "key": key,
            "value": safe_val,
            "provenance": provenance,
            "confidence": max(0.0, min(1.0, float(confidence))),
            "evidence": evidence,
            "updated_at": time.time(),
        })
        trace = self.core.remember_experience(
            content=payload,
            outcome=f"Preference {key}={safe_val}",
            salience=SalienceLevel.HIGH if provenance == "explicit_user" else SalienceLevel.NORMAL,
            tags={"preference", f"pref:{key}"},
            source=f"preference:{provenance}",
        )
        return trace.id

    def correct_preference(self, key: str, new_value: Any, *, evidence: str = "explicit_user_correction") -> str:
        """Explicitly correct a stored preference (overrides any prior inferred or explicit value)."""
        return self.set_preference(
            key,
            new_value,
            provenance="explicit_user",
            confidence=1.0,
            evidence=evidence,
            allow_override_explicit=True,
        )

    def get_preference(self, key: str) -> dict[str, Any] | None:
        for trace in reversed(self.core._all_memories()):
            content = getattr(trace, "content", None)
            if isinstance(content, dict) and content.get("kind") == "preference_record" and content.get("key") == key:
                return {"id": trace.id, **content}
        return None

    def list_preferences(self) -> list[dict[str, Any]]:
        seen: dict[str, dict[str, Any]] = {}
        for trace in reversed(self.core._all_memories()):
            content = getattr(trace, "content", None)
            if isinstance(content, dict) and content.get("kind") == "preference_record":
                k = content.get("key")
                if k and k not in seen:
                    seen[k] = {"id": trace.id, **content}
        return list(seen.values())

    # --- Semantic Fact Contradiction Detection & Reconciliation ---

    def remember_fact(
        self,
        subject: str,
        predicate: str,
        value: str,
        *,
        provenance: str = "observed",
        confidence: float = 0.85,
        evidence: str = "",
        sensitive_authorized: bool = False,
    ) -> dict[str, Any]:
        """Store a structured fact and reconcile contradictions with existing facts."""
        red_val = redact_text(value)
        clean_value = value if sensitive_authorized else red_val.text

        subj_norm = subject.strip()
        pred_norm = predicate.strip()
        existing_active = [
            f for f in self.recall_facts(subject=subj_norm, include_superseded=False)
            if f.get("predicate", "").lower() == pred_norm.lower()
        ]

        superseded_ids: list[str] = []
        contradiction_detected = False
        new_rank = (self._provenance_rank(provenance), float(confidence))

        for old in existing_active:
            if str(old.get("value", "")).strip() == clean_value.strip():
                continue
            contradiction_detected = True
            old_rank = (self._provenance_rank(str(old.get("provenance", "inferred"))), float(old.get("confidence", 0.5)))
            if new_rank >= old_rank:
                superseded_ids.append(str(old["id"]))
                # Mark superseded in-place on stored trace content if mutable
                for tr in self.core._all_memories():
                    if tr.id == old["id"] and isinstance(tr.content, dict):
                        tr.content["superseded"] = True
                        tr.content["superseded_at"] = time.time()

        payload = {
            "kind": "fact_record",
            "subject": subj_norm,
            "predicate": pred_norm,
            "value": clean_value,
            "provenance": provenance,
            "confidence": max(0.0, min(1.0, float(confidence))),
            "evidence": redact_text(evidence).text if evidence else "",
            "superseded": False,
            "contradiction_reconciled": contradiction_detected,
            "recorded_at": time.time(),
        }
        trace = self.core.remember_experience(
            content=payload,
            outcome=f"{subj_norm} {pred_norm} {clean_value[:80]}",
            salience=SalienceLevel.HIGH if provenance == "explicit_user" else SalienceLevel.NORMAL,
            tags={"fact", f"subject:{subj_norm.lower()}"},
            source=f"fact:{provenance}",
        )
        return {
            "trace_id": trace.id,
            "contradiction_detected": contradiction_detected,
            "superseded_ids": superseded_ids,
            "active_value": clean_value,
        }

    def recall_facts(self, subject: str | None = None, *, include_superseded: bool = False) -> list[dict[str, Any]]:
        facts: list[dict[str, Any]] = []
        subj_lower = subject.strip().lower() if subject else None
        for trace in reversed(self.core._all_memories()):
            content = getattr(trace, "content", None)
            if not isinstance(content, dict) or content.get("kind") != "fact_record":
                continue
            if not include_superseded and content.get("superseded", False):
                continue
            if subj_lower and str(content.get("subject", "")).lower() != subj_lower:
                continue
            facts.append({"id": trace.id, **content})
        return facts

    # --- Retention & Deletion Controls ---

    def forget_memory(self, memory_id: str) -> bool:
        """Delete a specific memory trace from stores, index, and associations."""
        deleted = False
        for tier in (self.core._episodic, self.core._semantic, self.core._procedural):
            if hasattr(tier, "delete") and tier.delete(memory_id):
                deleted = True
        if deleted:
            if hasattr(self.core, "_index") and hasattr(self.core._index, "remove"):
                self.core._index.remove(memory_id)
            if hasattr(self.core, "_associations") and hasattr(self.core._associations, "remove_memory"):
                self.core._associations.remove_memory(memory_id)
            persistence = getattr(self.core, "_persistence", None)
            if persistence is not None and hasattr(persistence, "delete"):
                try:
                    persistence.delete(memory_id)
                except Exception:
                    pass
        return deleted

    def forget_by_tag(self, tag: str) -> int:
        """Delete all memories carrying the given tag."""
        count = 0
        for trace in list(self.core._all_memories()):
            tags = getattr(trace, "tags", set()) or set()
            if tag in tags and self.forget_memory(trace.id):
                count += 1
        return count

    def prune_expired(self, max_age_seconds: float, *, now: float | None = None) -> int:
        """Prune memories older than max_age_seconds."""
        ts = time.time() if now is None else now
        cutoff = ts - max_age_seconds
        pruned = 0
        for trace in list(self.core._all_memories()):
            created = getattr(trace, "created_at", None)
            if created is not None:
                created_ts = created.timestamp() if hasattr(created, "timestamp") else float(created)
                if created_ts < cutoff and self.forget_memory(trace.id):
                    pruned += 1
        return pruned
