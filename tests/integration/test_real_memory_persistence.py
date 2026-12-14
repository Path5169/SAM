"""tests/integration/test_real_memory_persistence.py

Verification test for Phase 2, Section 5: Real Memory Persistence Across Restarts.
Tests that the real SQLite storage layer persists and reloads:
1. Previously completed task & outcome.
2. Previously learned project fact / concept.
3. Procedural pattern.
4. Memory correction / update.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
import pytest

from memory.manager import MemoryManager


@pytest.fixture
def db_path():
    with tempfile.TemporaryDirectory() as tmpdir:
        yield str(Path(tmpdir) / "persistent_memory.db")


class TestRealMemoryPersistence:
    def test_persistence_across_restart(self, db_path):
        # ==========================================
        # SESSION 1: Learn, execute, record, correct
        # ==========================================
        session1_mgr = MemoryManager(db_path=db_path)
        try:
            # 1. Learn project fact
            session1_mgr.learn_concept(
                concept="ProjectPhoenix",
                definition="High-performance distributed telemetry collector",
                category="project",
                attributes={"status": "active", "lead": "DevOps"},
            )

            # 2. Record completed task outcome
            session1_mgr.record_task_outcome(
                task_id="tsk-phoenix-001",
                title="Configure Prometheus metrics scraping",
                steps=[
                    {"step": 1, "action": "inspect_config", "status": "completed"},
                    {"step": 2, "action": "update_yaml", "status": "completed"},
                ],
                success=True,
                output="Scraping target added on port 9090",
            )

            # 3. Record procedural pattern
            session1_mgr.record_task_outcome(
                task_id="tsk-pattern-build",
                title="Standard python build and test sequence",
                steps=[
                    {"step": 1, "tool": "hand.read_file", "params": {"path": "pyproject.toml"}},
                    {"step": 2, "tool": "hand.execute_command", "params": {"command": "pytest"}},
                ],
                success=True,
                output="Build succeeded with clean pytest",
            )

            # 4. Record initial memory and then an explicit correction
            session1_mgr.learn_concept(
                concept="DeployTarget",
                definition="AWS us-east-1 production cluster",
                category="infrastructure",
            )
            # Correction: User corrects target to Local Docker
            session1_mgr.learn_concept(
                concept="DeployTarget",
                definition="Local Docker swarm cluster (corrected from AWS)",
                category="infrastructure",
                attributes={"corrected": True, "superseded": "AWS us-east-1"},
            )

        finally:
            session1_mgr.close()

        # ==========================================
        # SESSION 2: Full restart (New MemoryManager instance)
        # ==========================================
        session2_mgr = MemoryManager(db_path=db_path)
        try:
            # A. Retrieve learned project fact
            recall_fact = session2_mgr.recall("ProjectPhoenix", limit=5)
            assert len(recall_fact.items) > 0
            matching_fact = [it for it in recall_fact.items if "ProjectPhoenix" in it.content]
            assert len(matching_fact) > 0
            assert "telemetry collector" in matching_fact[0].content

            # B. Retrieve previously completed task and outcome
            task_node = session2_mgr.graph.get_node("task_tsk-phoenix-001")
            assert task_node is not None
            assert task_node.attributes["success"] is True
            assert task_node.attributes["output"] == "Scraping target added on port 9090"
            assert task_node.attributes["title"] == "Configure Prometheus metrics scraping"

            # C. Retrieve procedural build pattern
            pattern_node = session2_mgr.graph.get_node("task_tsk-pattern-build")
            assert pattern_node is not None
            assert pattern_node.attributes["steps"][1]["tool"] == "hand.execute_command"

            # D. Retrieve memory correction
            deploy_node = session2_mgr.graph.get_node("concept_deploytarget")
            assert deploy_node is not None
            assert "Local Docker swarm" in deploy_node.attributes["definition"]
            assert deploy_node.attributes["corrected"] is True
            assert deploy_node.attributes["superseded"] == "AWS us-east-1"

            # E. Recall query for deploy target yields corrected state
            recall_deploy = session2_mgr.recall("DeployTarget", limit=3)
            assert any("Local Docker" in it.content for it in recall_deploy.items)

        finally:
            session2_mgr.close()
