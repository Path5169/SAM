"""Regression: session approvals must be resettable (BUG-011).

``ConnectionHandler._handle_set_autonomy_mode`` and the ``/permissions reset``
chat command both called ``ExecutionPolicy.reset_session_approval()``, which did
not exist. Switching to review/auto therefore raised AttributeError after the
PermissionEngine mode had already changed (UI got an error instead of an ack),
and "always allow" grants on the live PermissionEngine were never revoked.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agent_system.execution_policy import ApprovalRequired, ExecutionPolicy
from security.permission_engine import (
    AutonomyMode,
    PermissionEngine,
    PolicyDecisionOutcome,
)


class _Spec:
    def __init__(self, name: str, risk_tier: str):
        self.name = name
        self.risk_tier = risk_tier


def test_execution_policy_reset_clears_session_grants_but_keeps_persistent_ones():
    policy = ExecutionPolicy(max_autonomous_risk="reversible")
    danger = _Spec("danger.tool", "system_control")
    other = _Spec("other.tool", "system_control")

    policy.approve("persistent.tool")
    policy.allow_for_session("danger.tool")
    policy.authorize(danger, {})  # session grant works

    policy.allow_for_session()  # allow-all
    policy.authorize(other, {})

    policy.reset_session_approval()

    with pytest.raises(ApprovalRequired):
        policy.authorize(danger, {})
    with pytest.raises(ApprovalRequired):
        policy.authorize(other, {})
    # explicit approve() is not a session grant and must survive a reset
    policy.authorize(_Spec("persistent.tool", "system_control"), {})


def test_revoke_session_approvals_closes_review_mode_leak_but_keeps_task_grants():
    engine = PermissionEngine()
    engine.set_autonomy_mode("review")
    spec = _Spec("some.write_tool", "reversible")  # PRODUCTIVE tier

    assert engine.evaluate(spec, {}).outcome == PolicyDecisionOutcome.REQUIRE_APPROVAL

    engine.grant_session_approval("some.write_tool")
    assert engine.evaluate(spec, {}).outcome == PolicyDecisionOutcome.ALLOW

    engine.grant_task_approval("task.tool")
    engine.revoke_session_approvals()

    assert engine.evaluate(spec, {}).outcome == PolicyDecisionOutcome.REQUIRE_APPROVAL
    assert "task.tool" in engine.task_approved_tools


def _handler_stub(engine: PermissionEngine, policy: ExecutionPolicy):
    sent: list[str] = []

    async def _send(message: str) -> None:
        sent.append(message)

    stub = SimpleNamespace(
        _context=SimpleNamespace(
            permission_engine=engine,
            application=SimpleNamespace(
                agent_system_components={"registry": SimpleNamespace(_execution_policy=policy)}
            ),
        ),
        _send=_send,
    )
    return stub, sent


@pytest.mark.asyncio
@pytest.mark.parametrize("target,expected_risk", [("review", "read_only"), ("auto", "reversible")])
async def test_bridge_mode_downgrade_acks_and_revokes_grants(target, expected_risk):
    from runtime.ui_bridge.connection import ConnectionHandler

    engine = PermissionEngine()
    engine.set_autonomy_mode("turbo")
    engine.grant_session_approval("some.write_tool")
    policy = ExecutionPolicy()
    policy.allow_for_session()
    stub, sent = _handler_stub(engine, policy)

    # Previously raised AttributeError: 'ExecutionPolicy' has no 'reset_session_approval'.
    await ConnectionHandler._handle_set_autonomy_mode(stub, {"mode": target})

    assert engine.autonomy_mode == AutonomyMode(target)
    assert engine.approved_for_session == set()
    assert policy._session_allow_all is False
    assert policy.max_autonomous_risk == expected_risk
    types = [json.loads(m)["type"] for m in sent]
    assert "autonomy_mode" in types


@pytest.mark.asyncio
async def test_bridge_turbo_switch_still_works():
    from runtime.ui_bridge.connection import ConnectionHandler

    engine = PermissionEngine()
    policy = ExecutionPolicy()
    stub, sent = _handler_stub(engine, policy)

    await ConnectionHandler._handle_set_autonomy_mode(stub, {"mode": "turbo"})

    assert engine.autonomy_mode == AutonomyMode.TURBO
    assert policy._session_allow_all is True
    assert policy.max_autonomous_risk == "system_control"
