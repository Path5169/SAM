"""Tests for cognition.coordinator and cognitive subsystems."""
from __future__ import annotations

import pytest
from unittest.mock import MagicMock

from cognition import (
    CognitiveCoordinator,
    IntentionState,
    Modality,
    RiskLevel,
)
from cognition.subsystems.perception import PerceptionSubsystem
from cognition.subsystems.attention import AttentionSubsystem
from cognition.subsystems.intentions import IntentionSubsystem
from cognition.subsystems.decision import DecisionSubsystem
from cognition.subsystems.reflection import ReflectionSubsystem
from cognition.subsystems.metacognition import MetacognitionSubsystem


class TestPerceptionSubsystem:
    def test_ingest_text(self):
        p = PerceptionSubsystem()
        percept = p.ingest_text("Hello SAM", source="user")
        assert percept.modality == Modality.TEXT
        assert percept.content == "Hello SAM"
        assert percept.source == "user"

    def test_ingest_tool_result(self):
        p = PerceptionSubsystem()
        percept = p.ingest_tool_result("hand.read_file", "file contents", success=True)
        assert percept.modality == Modality.TOOL_RESULT
        assert percept.content["tool"] == "hand.read_file"
        assert percept.content["success"] is True


class TestAttentionSubsystem:
    def test_filter_user_input(self):
        a = AttentionSubsystem()
        p = PerceptionSubsystem()
        percept = p.ingest_text("Check system status")
        focus = a.filter_and_focus(percept)
        assert focus.salience >= 0.9
        assert not focus.interruption

    def test_emergency_interruption(self):
        a = AttentionSubsystem()
        p = PerceptionSubsystem()
        percept = p.ingest_text("STOP everything immediately abort")
        focus = a.filter_and_focus(percept)
        assert focus.salience == 1.0
        assert focus.urgency == 1.0
        assert focus.interruption is True


class TestIntentionsSubsystem:
    def test_lifecycle(self):
        im = IntentionSubsystem()
        rec = im.create_intention("Audit code", origin="user", priority=8)
        assert rec.state == IntentionState.PROPOSED
        assert rec.priority == 8

        im.set_state(rec.intention_id, IntentionState.ACTIVE, task_id="task-123")
        updated = im.get(rec.intention_id)
        assert updated is not None
        assert updated.state == IntentionState.ACTIVE
        assert updated.task_id == "task-123"


class TestDecisionAndReflection:
    def test_decision_risk_levels(self):
        from cognition.schemas import PlanStep
        d = DecisionSubsystem()

        step_routine = PlanStep(step_id="1", action_type="tool", target="hand.read_file", risk_level=RiskLevel.ROUTINE)
        dec_routine = d.evaluate_step(step_routine)
        assert not dec_routine.requires_approval

        step_consequential = PlanStep(step_id="2", action_type="tool", target="hand.execute_command", risk_level=RiskLevel.CONSEQUENTIAL)
        dec_consequential = d.evaluate_step(step_consequential)
        assert dec_consequential.requires_approval

    def test_reflection_evaluation(self):
        r = ReflectionSubsystem()
        success_eval = r.evaluate_result("action-1", "file created successfully")
        assert success_eval.succeeded is True
        assert success_eval.matches_expectation is True
        assert not success_eval.should_retry

        fail_eval = r.evaluate_result("action-2", "", error="Permission denied")
        assert fail_eval.succeeded is False
        assert fail_eval.should_retry is True


def test_cognitive_coordinator_full_pass():
    import asyncio

    async def _run():
        coord = CognitiveCoordinator()
        plan, decision, intention = await coord.process_user_objective(
            "Inspect the repository and identify three bugs",
            tool_catalog=["hand.read_file", "hand.write_file", "workspace.find_files"]
        )
        assert plan is not None
        assert len(plan.steps) > 0
        assert intention.state == IntentionState.ACTIVE
        assert decision is not None

        # Test reflection
        eval_res = coord.evaluate_step_outcome(
            action_id=plan.steps[0].step_id,
            observed_result={"files": ["a.py", "b.py"]},
            expected_outcome=plan.steps[0].expected_outcome,
        )
        assert eval_res.succeeded is True

    asyncio.run(_run())


def test_cognitive_coordinator_with_memory_manager():
    import asyncio
    from unittest.mock import MagicMock
    from memory.manager import UnifiedRecallResult, UnifiedRecallItem

    async def _run():
        mock_mem = MagicMock()
        mock_mem.recall.return_value = UnifiedRecallResult(
            query="test",
            items=[UnifiedRecallItem(source_tier="semantic", content="Existing repo facts", score=0.9)]
        )

        coord = CognitiveCoordinator(memory_manager=mock_mem)
        plan, decision, intention = await coord.process_user_objective(
            "Prepare test environment",
            active_task_id="task-42",
        )
        assert plan is not None
        assert intention.state == IntentionState.ACTIVE
        mock_mem.set_focus.assert_called_once_with("Prepare test environment", task_id="task-42")
        mock_mem.remember_turn.assert_called_once_with("user", "Prepare test environment")
        mock_mem.recall.assert_called_once_with("Prepare test environment", limit=3)

    asyncio.run(_run())

