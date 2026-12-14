"""tests/unit/memory/test_companion_memory_continuity.py

Tests for companion memory continuity: project memory, preference provenance,
fact contradiction reconciliation, knowledge graph links, persistence across
restart, secret redaction, and retention controls.
"""
from __future__ import annotations

from pathlib import Path

from memory.manager import MemoryManager


def test_project_memory_and_kg_persist_across_restart(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    mm1 = MemoryManager(db_path=db)
    mm1.remember_project(
        "nexusflow",
        "NexusFlow",
        description="Device orchestration platform",
        architecture="Event-driven local pipeline",
        features=["device_sync", "validation_suite"],
        issues=["missing integration verification"],
        dependencies=["event_router"],
        provenance="observed",
        evidence="repo inspection",
    )
    dec_id = mm1.record_decision(
        project_id="nexusflow",
        problem="missing integration verification",
        decision="Add end-to-end harness test",
        rationale="Unit tests alone do not verify device workflow",
    )
    mm1.link_project_entity(
        "nexusflow",
        feature="validation_suite",
        component="event_router",
        issue="missing integration verification",
        decision_id=dec_id,
        evidence="test_harness_audit",
    )
    mm1.close()

    # Reopen from disk
    mm2 = MemoryManager(db_path=db)
    proj = mm2.recall_project("NexusFlow")
    assert proj is not None
    assert proj["name"] == "NexusFlow"
    assert "validation_suite" in proj["features"]
    assert "missing integration verification" in proj["issues"]
    assert len(proj["decisions"]) >= 1

    # Knowledge graph re-hydrated
    assert "project_nexusflow" in mm2.graph._nodes
    cont = mm2.resolve_project_continuation()
    assert cont is not None
    assert cont["project_id"] == "nexusflow"
    mm2.close()


def test_preference_provenance_and_correction(tmp_path: Path) -> None:
    mm = MemoryManager(db_path=tmp_path / "mem.db")
    mm.set_preference("tone", "concise", provenance="explicit_user", confidence=1.0)
    # Inferred preference must not overwrite explicit user preference
    mm.set_preference("tone", "verbose", provenance="inferred", confidence=0.6)
    pref = mm.get_preference("tone")
    assert pref is not None
    assert pref["value"] == "concise"
    assert pref["provenance"] == "explicit_user"

    # Explicit correction updates it
    mm.correct_preference("tone", "detailed")
    pref2 = mm.get_preference("tone")
    assert pref2 is not None
    assert pref2["value"] == "detailed"
    mm.close()


def test_fact_contradiction_detection_and_reconciliation(tmp_path: Path) -> None:
    mm = MemoryManager(db_path=tmp_path / "mem.db")
    r1 = mm.remember_fact("SAM", "default_model", "qwen2.5:7b", provenance="inferred", confidence=0.7)
    assert not r1["contradiction_detected"]

    r2 = mm.remember_fact("SAM", "default_model", "qwen2.5:3b-instruct", provenance="explicit_user", confidence=1.0)
    assert r2["contradiction_detected"]
    assert len(r2["superseded_ids"]) == 1
    assert r2["active_value"] == "qwen2.5:3b-instruct"

    active = mm.recall_facts("SAM", include_superseded=False)
    assert len(active) == 1
    assert active[0]["value"] == "qwen2.5:3b-instruct"
    mm.close()


def test_redaction_and_retention_deletion(tmp_path: Path) -> None:
    mm = MemoryManager(db_path=tmp_path / "mem.db")
    mm.remember_turn("user", "My API key is sk-proj-1234567890abcdef1234567890abcdef")
    turns = mm.get_working_context().conversation_turns
    assert "1234567890abcdef" not in turns[-1]["content"]

    tid = mm.set_preference("temp_note", "ephemeral", provenance="inferred", confidence=0.5)
    assert mm.forget_memory(tid) is True
    assert mm.get_preference("temp_note") is None
    mm.close()
