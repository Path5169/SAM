"""tests/unit/runtime/test_proactive_intelligence_engine.py

Tests for UnifiedEventIntake, ContextualUnderstandingEngine, 4 delivery behaviors,
focus-mode deferral, email draft preparation, and return briefings.
"""
from __future__ import annotations

from pathlib import Path

from memory.manager import MemoryManager
from runtime.autonomy.proactive_engine import (
    DeliveryBehavior,
    EventIntakeRecord,
    InteractionDecision,
    ProactiveIntelligenceEngine,
    ProactivePolicy,
)


def test_intake_deduplicates_and_expires(tmp_path: Path) -> None:
    eng = ProactiveIntelligenceEngine(state_path=tmp_path / "pro.json")
    r1 = EventIntakeRecord(
        source="build",
        category="build_failure",
        title="pytest failed",
        observed_fact="2 tests failed in test_router.py",
        evidence="exit code 1",
        urgency="high",
        importance=0.85,
        confidence=0.95,
    )
    r2 = EventIntakeRecord(
        source="build",
        category="build_failure",
        title="pytest failed",
        observed_fact="2 tests failed in test_router.py",
        evidence="exit code 1",
        urgency="high",
        importance=0.85,
        confidence=0.95,
    )
    ev1 = eng.evaluate_intake(r1, now=1000.0, hour=14)
    ev2 = eng.evaluate_intake(r2, now=1010.0, hour=14)
    assert ev1.decision == InteractionDecision.INITIATE_CHAT
    assert ev1.delivery_behavior == DeliveryBehavior.IMMEDIATE
    assert ev2.decision == InteractionDecision.SILENT
    assert ev2.reason == "intake_dedup_or_expired"


def test_email_scenario_prepares_draft_without_sending(tmp_path: Path) -> None:
    eng = ProactiveIntelligenceEngine(state_path=tmp_path / "pro.json")
    rec = EventIntakeRecord(
        source="gmail",
        category="email",
        title="NexusFlow release timeline",
        observed_fact="Email from lead asking for validation status",
        project_id="nexusflow",
        importance=0.8,
        confidence=0.9,
        urgency="normal",
        context={
            "can_draft_reply": True,
            "sender": "lead@example.com",
            "subject": "NexusFlow release timeline",
            "active_project": True,
        },
    )
    ev = eng.evaluate_intake(rec, now=2000.0, hour=14)
    assert ev.prepared_artifact is not None
    assert ev.prepared_artifact["kind"] == "email_draft"
    assert ev.prepared_artifact["requires_approval"] is True
    assert "Nothing has been sent" in ev.prepared_artifact["body"]


def test_focus_mode_defers_non_urgent_and_return_briefing_summarizes(tmp_path: Path) -> None:
    policy = ProactivePolicy(focus_mode=True)
    eng = ProactiveIntelligenceEngine(state_path=tmp_path / "pro.json", policy=policy)
    rec = EventIntakeRecord(
        source="git",
        category="task_continuation",
        title="Integration test reminder",
        observed_fact="NexusFlow still lacks integration verification",
        importance=0.75,
        confidence=0.9,
        urgency="normal",
    )
    ev = eng.evaluate_intake(rec, now=3000.0, hour=14)
    assert ev.delivery_behavior == DeliveryBehavior.DEFERRED_SUGGESTION
    assert ev.decision == InteractionDecision.REMEMBER_ONLY

    brief = eng.generate_return_briefing(
        1800.0,
        developments=[
            {"title": "Trivial log", "summary": "cache hit", "importance": 0.2},
            {"title": "Build failure", "summary": "1 regression in router", "importance": 0.9, "urgency": "high"},
        ],
    )
    assert "Build failure" in brief
    assert "Trivial log" not in brief
    assert "Integration test reminder" in brief


def test_project_context_boosts_relevance(tmp_path: Path) -> None:
    mm = MemoryManager(db_path=tmp_path / "mem.db")
    mm.remember_project("nexusflow", "NexusFlow", status="active")
    eng = ProactiveIntelligenceEngine(state_path=tmp_path / "pro.json")
    eng.context_engine.memory_manager = mm

    rec = EventIntakeRecord(
        source="ci",
        category="build_failure",
        title="Device workflow failed",
        observed_fact="Integration test failed",
        project_id="nexusflow",
        importance=0.7,
        confidence=0.9,
        urgency="normal",
        context={"recent_change": "updated event_router.py"},
    )
    ev = eng.evaluate_intake(rec, now=4000.0, hour=14)
    assert ev.prepared_artifact is not None
    assert ev.prepared_artifact["kind"] == "recovery_suggestion"
    assert "event_router.py" in ev.prepared_artifact["probable_cause"]
    mm.close()
