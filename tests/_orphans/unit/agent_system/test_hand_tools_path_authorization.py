"""Integration-style tests: does the real register_hand_tools() closure
actually refuse unauthorized paths BEFORE ever reaching actuation_core, and
proceed normally for authorized ones?

Uses a FakeActuationCore (records calls, returns a canned result) rather than
the real ActuationCore, so these tests need neither pyautogui nor the real
filesystem/OS -- consistent with how other components' own test suites fake
out cross-component dependencies instead of importing the real thing (see
core/idle_cycle/tests/conftest.py's FakeRecoveryComponent
etc.). actuation.core.action's Action/ActionStatus/ExecutionResult (component: actuation)
ARE imported for real, though -- they're plain dataclasses/enums with no
pyautogui dependency (confirmed: only actuation's controllers/engines
need pyautogui, not core.action/core.result), and using the real ones
means these tests exercise the exact Action shape hand_tools.py builds,
not a hand-maintained approximation of it.
"""
from __future__ import annotations

import pytest

from agent_system.hand_tools import register_hand_tools
from agent_system.registry import ToolRegistry
from agent_system.workspace_policy import WorkspacePolicy, WorkspacePolicyError

from actuation.core.action import ActionStatus
from actuation.core.result import ExecutionResult


class FakeActuationCore:
    """Records every Action it's asked to execute and returns a canned
    success result."""

    def __init__(self) -> None:
        self.calls: list = []

    def execute(self, action):
        self.calls.append(action)
        return ExecutionResult(
            action_id=action.action_id,
            status=ActionStatus.SUCCEEDED,
            output=f"fake output for {action.action_type}",
        )


@pytest.fixture
def sandbox_policy(tmp_path):
    allowed = tmp_path / "workspace"
    allowed.mkdir()
    return WorkspacePolicy(allowed_roots=[allowed], _include_default_blocklist=False), allowed


@pytest.fixture
def registry_and_core(sandbox_policy):
    policy, allowed = sandbox_policy
    registry = ToolRegistry()
    fake_core = FakeActuationCore()
    register_hand_tools(registry, fake_core, workspace_policy=policy)
    return registry, fake_core, policy, allowed


class TestReadFile:
    @pytest.mark.asyncio
    async def test_rejects_path_outside_policy_without_calling_actuation_core(self, registry_and_core, tmp_path):
        registry, fake_core, _policy, _allowed = registry_and_core
        outside = tmp_path / "elsewhere" / "secret.txt"

        with pytest.raises(WorkspacePolicyError):
            await registry.invoke("hand.read_file", path=str(outside))

        assert fake_core.calls == []  # policy check happens before dispatch, not after

    @pytest.mark.asyncio
    async def test_accepts_path_inside_policy_and_calls_actuation_core(self, registry_and_core):
        registry, fake_core, _policy, allowed = registry_and_core
        target = allowed / "notes.txt"

        result = await registry.invoke("hand.read_file", path=str(target))

        assert len(fake_core.calls) == 1
        assert fake_core.calls[0].params["path"] == str(target.resolve())
        assert "fake output" in result


class TestWriteFile:
    @pytest.mark.asyncio
    async def test_rejects_write_into_read_only_root(self, tmp_path):
        ro = tmp_path / "readonly"
        ro.mkdir()
        policy = WorkspacePolicy(
            allowed_roots=[ro], read_only_roots=[ro], _include_default_blocklist=False,
        )
        registry = ToolRegistry()
        fake_core = FakeActuationCore()
        register_hand_tools(registry, fake_core, workspace_policy=policy)

        with pytest.raises(WorkspacePolicyError):
            await registry.invoke("hand.write_file", path=str(ro / "notes.txt"), content="hi")

        assert fake_core.calls == []

    @pytest.mark.asyncio
    async def test_accepts_write_into_writable_root(self, registry_and_core):
        registry, fake_core, _policy, allowed = registry_and_core
        await registry.invoke("hand.write_file", path=str(allowed / "notes.txt"), content="hi")
        assert len(fake_core.calls) == 1


class TestDeleteFile:
    @pytest.mark.asyncio
    async def test_rejects_blocked_path_even_inside_allowed_root(self, tmp_path):
        allowed = tmp_path / "home"
        blocked = allowed / ".ssh"
        allowed.mkdir()
        blocked.mkdir()
        policy = WorkspacePolicy(
            allowed_roots=[allowed], blocked_roots=[blocked], _include_default_blocklist=False,
        )
        registry = ToolRegistry()
        fake_core = FakeActuationCore()
        register_hand_tools(registry, fake_core, workspace_policy=policy)

        with pytest.raises(WorkspacePolicyError):
            await registry.invoke("hand.delete_file", path=str(blocked / "id_rsa"))

        assert fake_core.calls == []


class TestFindFile:
    @pytest.mark.asyncio
    async def test_bare_desktop_alias_uses_default_roots(self, registry_and_core):
        registry, fake_core, _policy, _allowed = registry_and_core
        await registry.invoke("hand.find_file", filename="sam", search_roots=["Desktop"])
        assert len(fake_core.calls) == 1
        assert "search_roots" not in fake_core.calls[0].params

    @pytest.mark.asyncio
    async def test_direct_find_file_raises_on_disallowed_search_root(self, registry_and_core, tmp_path):
        registry, fake_core, _policy, _allowed = registry_and_core
        outside = tmp_path / "elsewhere"

        with pytest.raises(WorkspacePolicyError):
            await registry.invoke("hand.find_file", filename="x.txt", search_roots=[str(outside)])

        assert fake_core.calls == []

    @pytest.mark.asyncio
    async def test_find_file_with_no_search_roots_is_unaffected(self, registry_and_core):
        # Omitting search_roots means actuation_core's OWN default search
        # roots apply (Desktop/Documents/Downloads) -- this policy has
        # no opinion on that case, only on an explicit override.
        registry, fake_core, _policy, _allowed = registry_and_core
        await registry.invoke("hand.find_file", filename="x.txt")
        assert len(fake_core.calls) == 1


class TestFindAndOpenFileComposite:
    @pytest.mark.asyncio
    async def test_returns_graceful_message_for_disallowed_search_root(self, registry_and_core, tmp_path):
        # Unlike the direct hand.find_file tool above, the composite
        # tool CATCHES WorkspacePolicyError and returns a descriptive
        # string -- matching this function's own established convention
        # of narrating every failure branch rather than raising (see
        # hand_tools.py's _make_find_and_open_tool_fn docstring).
        registry, fake_core, _policy, _allowed = registry_and_core
        outside = tmp_path / "elsewhere"

        result = await registry.invoke(
            "hand.find_and_open_file", filename="x.txt", search_roots=[str(outside)],
        )

        assert isinstance(result, str)
        assert "Nothing was searched or opened" in result
        assert fake_core.calls == []


class TestBackwardCompatibilityNoPolicy:
    @pytest.mark.asyncio
    async def test_omitting_workspace_policy_leaves_tools_unrestricted(self, tmp_path):
        registry = ToolRegistry()
        fake_core = FakeActuationCore()
        register_hand_tools(registry, fake_core)  # no workspace_policy at all

        anywhere = tmp_path / "totally" / "unrelated" / "place.txt"
        result = await registry.invoke("hand.read_file", path=str(anywhere))

        assert len(fake_core.calls) == 1  # not blocked -- pre-Phase-1 behavior preserved
        assert "fake output" in result

    def test_omitting_workspace_policy_logs_a_warning(self, caplog):
        import logging

        registry = ToolRegistry()
        fake_core = FakeActuationCore()
        with caplog.at_level(logging.WARNING, logger="sam.agent_system.hand_tools"):
            register_hand_tools(registry, fake_core)

        assert any("no workspace_policy provided" in r.message for r in caplog.records)
