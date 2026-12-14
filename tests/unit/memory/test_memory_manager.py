"""Tests for Unified MemoryManager (Layer 5)."""
from __future__ import annotations

import tempfile
import time
from pathlib import Path
import pytest

from memory.manager import MemoryManager


@pytest.fixture
def temp_db():
    with tempfile.TemporaryDirectory() as tmpdir:
        yield str(Path(tmpdir) / "test_memory.db")


class TestMemoryManager:
    def test_working_memory_focus_and_scratchpad(self, temp_db):
        with MemoryManager(db_path=temp_db) as mgr:
            mgr.set_focus("Fixing bug in parser", task_id="task-123")
            mgr.set_scratchpad("temp_var", 42, ttl_seconds=2.0)

            ctx = mgr.get_working_context()
            assert ctx.active_focus == "Fixing bug in parser"
            assert ctx.active_task_id == "task-123"
            assert mgr.get_scratchpad("temp_var") == 42

            # Test TTL expiration
            time.sleep(2.1)
            assert mgr.get_scratchpad("temp_var") is None

    def test_conversation_turns_and_episodic_storage(self, temp_db):
        with MemoryManager(db_path=temp_db) as mgr:
            t1 = mgr.remember_turn("user", "Can you build the frontend?", {"intent": "build"})
            t2 = mgr.remember_turn("SAM", "Building the frontend now.")

            assert t1 is not None
            assert t2 is not None

            ctx = mgr.get_working_context()
            assert len(ctx.conversation_turns) == 2
            assert ctx.conversation_turns[0]["role"] == "user"
            assert ctx.conversation_turns[1]["role"] == "SAM"

    def test_task_outcome_recording(self, temp_db):
        with MemoryManager(db_path=temp_db) as mgr:
            tid = "t-99"
            steps = [{"action": "build", "status": "ok"}]
            trace_id = mgr.record_task_outcome(
                task_id=tid,
                title="Compile TypeScript",
                steps=steps,
                success=True,
                output="Build passed with 0 errors",
            )
            assert trace_id is not None
            # Check knowledge graph contains node
            node = mgr.graph.get_node(f"task_{tid}")
            assert node is not None
            assert node.attributes["success"] is True

    def test_learn_concept_and_knowledge_graph(self, temp_db):
        with MemoryManager(db_path=temp_db) as mgr:
            trace_id = mgr.learn_concept(
                concept="FastAPI",
                definition="A modern Python web framework",
                category="framework",
                related_concepts=["Python", "Starlette"],
            )
            assert trace_id is not None

            # Node should exist in graph
            node = mgr.graph.get_node("concept_fastapi")
            assert node is not None
            assert node.attributes["category"] == "framework"

            # Neighbors should be linked
            neighbors = mgr.graph.neighbors("concept_fastapi", relation="related_to")
            labels = [n.label for n in neighbors]
            assert "Python" in labels
            assert "Starlette" in labels

    def test_learn_skill_procedural(self, temp_db):
        with MemoryManager(db_path=temp_db) as mgr:
            trace_id = mgr.learn_skill(
                skill_name="deploy_service",
                steps=[{"step": 1, "tool": "docker_build"}, {"step": 2, "tool": "docker_push"}],
                domain="devops",
            )
            assert trace_id is not None
            node = mgr.graph.get_node("skill_deploy_service")
            assert node is not None
            assert node.attributes["step_count"] == 2

    def test_unified_recall_multi_tier(self, temp_db):
        with MemoryManager(db_path=temp_db) as mgr:
            mgr.set_focus("Optimizing database queries")
            mgr.learn_concept("PostgreSQL", definition="Relational database", category="database")
            mgr.remember_turn("user", "How do we speed up PostgreSQL?")

            recall_res = mgr.recall("PostgreSQL", limit=5)
            assert recall_res.query == "PostgreSQL"
            assert len(recall_res.items) > 0

            # At least one hit should reference PostgreSQL or database
            contents = [item.content for item in recall_res.items]
            assert any("PostgreSQL" in c or "database" in c.lower() for c in contents)

    def test_consolidation(self, temp_db):
        with MemoryManager(db_path=temp_db) as mgr:
            mgr.learn_concept("TempConcept", definition="Short-lived note")
            result = mgr.consolidate()
            assert "consolidation_report" in result
            assert "decayed_nodes" in result
            assert "pruned_edges" in result
