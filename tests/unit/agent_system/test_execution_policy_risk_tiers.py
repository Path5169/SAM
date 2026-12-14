from __future__ import annotations

import pytest

from agent_system.execution_policy import ExecutionPolicy


class _FakeSpec:
    def __init__(self, name: str, risk_tier: str):
        self.name = name
        self.risk_tier = risk_tier


def test_read_only_and_reversible_run_autonomously_by_default():
    policy = ExecutionPolicy()
    policy.authorize(_FakeSpec("some.read", "read_only"), {})
    policy.authorize(_FakeSpec("some.write", "reversible"), {})  # no exception


def test_destructive_and_system_control_require_approval_by_default():
    policy = ExecutionPolicy()
    with pytest.raises(PermissionError):
        policy.authorize(_FakeSpec("some.destroy", "destructive"), {})
    with pytest.raises(PermissionError):
        policy.authorize(_FakeSpec("some.system", "system_control"), {})


def test_explicit_approval_unblocks_a_normally_gated_tool():
    policy = ExecutionPolicy()
    policy.approve("some.system")
    policy.authorize(_FakeSpec("some.system", "system_control"), {})  # no exception
    policy.revoke("some.system")
    with pytest.raises(PermissionError):
        policy.authorize(_FakeSpec("some.system", "system_control"), {})


def test_denied_tools_always_blocked_even_if_low_risk():
    policy = ExecutionPolicy()
    policy.denied_tools.add("some.read")
    with pytest.raises(PermissionError):
        policy.authorize(_FakeSpec("some.read", "read_only"), {})


def test_capability_approve_and_start_are_not_self_servable_by_default():
    # Regression for a real bug found during a production-readiness audit:
    # capability.approve is the ENTIRE gate CapabilityPolicy.check_start()
    # checks, and capability.start actually executes freshly cloned code
    # from an arbitrary GitHub URL. Both were originally registered at
    # risk_tier="reversible" in application/composition/compose_tiers.py's
    # _compose_skills_and_capabilities(), which is AT ExecutionPolicy's
    # default max_autonomous_risk ceiling -- meaning an agent turn could
    # call capability.install -> capability.approve -> capability.start
    # back to back with no human ever asked. Both must sit ABOVE the
    # default autonomous ceiling (see the "system_control" fix in
    # compose_tiers.py) so a human has to explicitly approve them.
    policy = ExecutionPolicy()
    for name in ("capability.approve", "capability.start"):
        with pytest.raises(PermissionError):
            policy.authorize(_FakeSpec(name, "system_control"), {})

    # capability.inspect/install/list/stop are intentionally still
    # autonomous -- inspecting a repo, cloning it to disk without running
    # it, listing state, and stopping something already running are all
    # much lower-consequence than making the "may now execute" decision
    # or actually executing.
    for name, tier in (
        ("capability.inspect", "read_only"),
        ("capability.list", "read_only"),
        ("capability.install", "reversible"),
        ("capability.stop", "reversible"),
    ):
        policy.authorize(_FakeSpec(name, tier), {})  # no exception
