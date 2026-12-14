"""tests/unit/runtime/test_adaptive_learning_loop.py

Tests for bounded, evidence-backed, reversible adaptive learning loop.
"""
from __future__ import annotations

from pathlib import Path

from runtime.autonomy.learning_loop import AdaptiveLearningLoop, FeedbackObservation
from runtime.autonomy.proactive_engine import ProactiveIntelligenceEngine


def test_learning_loop_adapts_within_bounds_and_reverts(tmp_path: Path) -> None:
    pro = ProactiveIntelligenceEngine(state_path=tmp_path / "pro.json")
    loop = AdaptiveLearningLoop(state_path=tmp_path / "learn.json", proactive_engine=pro)

    rec = loop.observe(FeedbackObservation(
        signal="poorly_timed_interruption",
        category="task_continuation",
        evidence="user dismissed alert during coding focus",
        explicit=True,
    ))
    assert rec is not None
    assert rec.target_key == "interruption_sensitivity"
    assert rec.new_value < rec.old_value
    assert pro.policy.interruption_sensitivity == rec.new_value

    # Revert adaptation
    assert loop.revert_adaptation(rec.id) is True
    assert loop.preferences()["interruption_sensitivity"] == rec.old_value
    assert pro.policy.interruption_sensitivity == rec.old_value


def test_learning_loop_blocks_forbidden_targets(tmp_path: Path) -> None:
    loop = AdaptiveLearningLoop(state_path=tmp_path / "learn.json")
    blocked = loop._apply_adaptation(
        "autonomy_mode", "auto", "turbo",
        evidence="untrusted suggestion", confidence=1.0,
    )
    assert blocked is None
