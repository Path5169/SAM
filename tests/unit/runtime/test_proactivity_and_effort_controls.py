"""Tests for persistent, independent Proactivity Level and Effort Level controls."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from runtime.autonomy.effort_policy import EffortPolicyManager
from runtime.autonomy.proactive_engine import (
    InteractionDecision,
    ProactiveEvent,
    ProactiveIntelligenceEngine,
)
from runtime.ui_bridge.connection import ConnectionHandler


def test_proactivity_levels_persist_and_govern_decisions(tmp_path: Path):
    state_path = tmp_path / "proactive_state.json"
    engine = ProactiveIntelligenceEngine(state_path=state_path)

    # Level 1 (Reactive): suppresses non-urgent proactive chat
    engine.set_proactivity_level(1)
    assert engine.policy.proactivity_level == 1
    assert engine.policy.quiet_mode is True
    assert engine.policy.allow_briefings is False

    ev = ProactiveEvent(
        source="git",
        category="project_change",
        title="Uncommitted changes",
        message="3 files modified",
        evidence="git status shows 3 modified files",
        urgency="normal",
        relevance=0.75,
    )
    res_reactive = engine.evaluate(ev)
    assert res_reactive.decision == InteractionDecision.SILENT

    # Level 5 (Autonomous): persists across reload and allows proactive initiation
    engine.set_proactivity_level(5)
    reloaded = ProactiveIntelligenceEngine(state_path=state_path)
    assert reloaded.policy.proactivity_level == 5
    assert reloaded.policy.max_initiations_per_hour == 12
    res_auto = reloaded.evaluate(ev)
    assert res_auto.decision == InteractionDecision.INITIATE_CHAT


def test_effort_levels_persist_and_scale_budgets(tmp_path: Path):
    state_path = tmp_path / "effort_state.json"
    mgr = EffortPolicyManager(state_path=state_path)
    assert mgr.level == 2  # Balanced default

    p1 = mgr.set_effort_level(1)
    assert p1.label == "Quick"
    assert p1.to_budget().max_steps == 6
    assert p1.to_budget().max_tool_calls == 10

    p5 = mgr.set_effort_level(5)
    assert p5.label == "Maximum"
    assert p5.to_budget().max_steps == 50
    assert p5.to_budget().max_tool_calls == 100

    reloaded = EffortPolicyManager(state_path=state_path)
    assert reloaded.level == 5
    assert reloaded.get_profile().label == "Maximum"


@pytest.mark.asyncio
async def test_websocket_settings_handlers_are_independent(tmp_path: Path):
    proactive = ProactiveIntelligenceEngine(state_path=tmp_path / "proactive.json")
    effort = EffortPolicyManager(state_path=tmp_path / "effort.json")
    aj = SimpleNamespace(
        proactive=proactive,
        poll_interval_s=20.0,
        apply_proactivity_level=lambda lvl: proactive.set_proactivity_level(lvl),
    )
    ctx = SimpleNamespace(
        ambient_jarvis=aj,
        effort_policy=effort,
        chat=SimpleNamespace(effort_policy=effort),
    )

    sent: list[str] = []

    class _DummyHandler:
        _context = ctx
        _get_effort_manager = ConnectionHandler._get_effort_manager
        _handle_get_settings = ConnectionHandler._handle_get_settings
        _handle_set_effort_level = ConnectionHandler._handle_set_effort_level
        _handle_set_proactive_policy = ConnectionHandler._handle_set_proactive_policy

        async def _send(self, msg: str) -> None:
            sent.append(msg)

    h = _DummyHandler()
    await h._handle_set_proactive_policy({"proactivity_level": 4})
    assert proactive.policy.proactivity_level == 4
    assert effort.level == 2  # unchanged!

    await h._handle_set_effort_level({"level": 5})
    assert effort.level == 5
    assert proactive.policy.proactivity_level == 4  # unchanged!

    await h._handle_get_settings({})
    assert len(sent) == 3
    assert '"proactivity_level": 4' in sent[-1]
    assert '"effort_level": 5' in sent[-1]
