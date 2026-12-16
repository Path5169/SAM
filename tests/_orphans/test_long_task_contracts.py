from __future__ import annotations

import types

import pytest

from agent_system.llm_bridge_v2 import (
    _canonical_tool,
    _normalise_steps_envelope,
    canonicalize_tool_call,
    expand_tool_call,
)
from model_orchestrator.models import TaskType
from model_orchestrator.task_router import TaskClassifier
from runtime.chat.runtime import ChatRuntime, PendingAction
from agent_system.execution_policy import ApprovalRequired, ExecutionPolicy
from runtime.events.router import EventRouter
from runtime.session.manager import SessionManager
from brain.action.agent_loop import AgentLoop
from brain.executive.types import Plan, Step


def test_model_aliases_are_canonicalized_before_planner_execution():
    available = ["hand.create_dir", "hand.create_file", "hand.write_file", "hand.list_dir"]
    assert _canonical_tool("mkdir", available) == "hand.create_dir"
    assert _canonical_tool("create_file", available) == "hand.create_file"
    assert _canonical_tool("write_file", available) == "hand.write_file"
    assert _canonical_tool("file_management", available) is None
    envelope = _normalise_steps_envelope({"steps": [{
        "type": "tool", "payload": {"name": "mkdir", "args": {"directory": "Desktop/SAM_TEST"}}
    }]}, available)
    assert envelope["tool_calls"][0]["tool_name"] == "hand.create_dir"
    assert envelope["tool_calls"][0]["tool_args"] == {"path": "Desktop/SAM_TEST"}


def test_generic_file_management_nested_action_is_resolved_safely():
    available = ["hand.create_dir", "hand.create_file", "hand.write_file", "hand.list_dir"]
    resolved = canonicalize_tool_call(
        "file_management",
        {"action": "create_folder", "name": "SAM_TEST", "location": "Desktop"},
        available,
    )
    assert resolved == ("hand.create_dir", {"path": "Desktop/SAM_TEST"})
    assert canonicalize_tool_call(
        "file_system", {"action": "create_folder", "name": "SAM_TEST", "path": "Desktop"}, available
    ) == ("hand.create_dir", {"path": "Desktop/SAM_TEST"})
    assert canonicalize_tool_call("file_management", {"name": "SAM_TEST"}, available) is None


def test_file_system_create_files_expands_to_granular_verified_steps():
    available = ["hand.create_file", "hand.write_file"]
    expanded = expand_tool_call(
        "file_system",
        {"action": "create_files", "folder": "Desktop/SAM_TEST",
         "files": {"a.txt": "one", "b.txt": "two"}},
        available,
    )
    assert expanded == [
        ("hand.create_file", {"path": "Desktop/SAM_TEST/a.txt"}),
        ("hand.write_file", {"path": "Desktop/SAM_TEST/a.txt", "content": "one"}),
        ("hand.create_file", {"path": "Desktop/SAM_TEST/b.txt"}),
        ("hand.write_file", {"path": "Desktop/SAM_TEST/b.txt", "content": "two"}),
    ]
    assert expand_tool_call("file_system", {"action": "create_files", "folder": "x"}, available) is None


def test_latest_os_wrapper_is_normalized_at_agent_loop_boundary():
    loop = object.__new__(AgentLoop)
    loop._action = types.SimpleNamespace(
        _tool_registry=types.SimpleNamespace(_tools={"hand.create_dir": object()}),
        _tools={},
    )
    plan = Plan(
        goal_id=None,
        steps=[Step("tool", {"name": "os", "args": {
            "action": "create_folder", "folder_name": "SAM_TEST", "location": "Desktop"
        }})],
        rationale="test", confidence=0.9,
    )
    normalized = loop._normalize_tool_plan(plan)
    assert normalized.steps[0].payload == {"name": "hand.create_dir", "args": {"path": "Desktop/SAM_TEST"}}


def test_generic_policy_requires_and_allows_one_exact_approval():
    policy = ExecutionPolicy(max_autonomous_risk="reversible")
    spec = types.SimpleNamespace(name="hand.write_file", risk_tier="destructive")
    args = {"path": "Desktop/example.txt", "content": "hello"}
    with pytest.raises(ApprovalRequired):
        policy.authorize(spec, args)
    policy.approve_once(spec.name, args)
    policy.authorize(spec, args)


def test_workflow_approval_covers_different_protected_tools_temporarily():
    policy = ExecutionPolicy(max_autonomous_risk="read_only")
    write_spec = types.SimpleNamespace(name="hand.write_file", risk_tier="destructive")
    command_spec = types.SimpleNamespace(name="hand.run_command", risk_tier="system_control")
    with pytest.raises(ApprovalRequired):
        policy.authorize(write_spec, {"path": "x", "content": "y"})
    token = policy.allow_for_task("*")
    try:
        policy.authorize(write_spec, {"path": "x", "content": "y"})
        policy.authorize(command_spec, {"command": "echo ok"})
    finally:
        policy.reset_task_approval(token)
    with pytest.raises(ApprovalRequired):
        policy.authorize(command_spec, {"command": "echo ok"})


def test_compound_filesystem_request_is_computer_action():
    result = TaskClassifier().classify(
        "Create a folder called SAM_TEST on my Desktop, then list the folder."
    )
    assert result.task_type == TaskType.COMPUTER_ACTION


@pytest.mark.asyncio
async def test_approval_resumes_the_same_structured_action():
    class Brain:
        async def think(self, text, role="user"):
            raise AssertionError("approval must not re-enter the LLM")

    app = types.SimpleNamespace(
        adapters={"brain": types.SimpleNamespace(instance=Brain())},
        bridges={}, presentation_push_api=None, model_gateway=None,
        component_registry=None,
    )
    sessions = SessionManager()
    session = sessions.create()
    runtime = ChatRuntime(app, sessions, EventRouter())
    calls = []

    async def resume():
        calls.append("executed")
        return "Verified action result"

    runtime.set_pending_action(session.id, PendingAction(
        task_id="task-1", planned_steps=[{"name": "hand.delete_file"}],
        affected_resources=["Desktop/SAM_TEST"], risk="high",
        approval_required=True, resume=resume,
    ))
    output = await runtime.handle_text(session.id, "yes")
    assert output.text == "Verified action result"
    assert calls == ["executed"]
    assert runtime.get_pending_action(session.id) is None
