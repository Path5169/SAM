"""Regression: ordinary questions must reach the model when memory is empty."""
import json
from types import SimpleNamespace

import pytest

from brain.executive.planner import Planner
from brain.executive.turn_context import recent_turns, reset_recent_turns, set_recent_turns


@pytest.mark.asyncio
async def test_unknown_factual_question_reaches_local_llm():
    calls = []

    async def llm(system, messages):
        calls.append((system, messages))
        return json.dumps({
            "steps": [{"type": "respond", "payload": {"content": "A model-produced explanation."}}],
            "rationale": "answer question", "confidence": 0.9,
        })

    planner = Planner(llm_caller=llm, identity_context=lambda: "You are SAM.")
    ctx = SimpleNamespace(
        raw_input="Can you tell me about black holes?",
        active_goal=None, working_context={}, knowledge_nodes=[],
        self_state={"llm_available": True},
        signal=SimpleNamespace(salience=0.9),
        uncertainty=SimpleNamespace(summary=lambda: {}),
    )
    plan = await planner.plan(ctx)
    assert len(calls) == 1
    assert plan.steps[0].payload["content"] == "A model-produced explanation."


@pytest.mark.asyncio
async def test_greeting_keeps_fast_local_path():
    async def llm(*args):
        raise AssertionError("a greeting should not require the model")

    planner = Planner(llm_caller=llm, identity_context=lambda: "You are SAM.")
    ctx = SimpleNamespace(
        raw_input="hello", active_goal=None, working_context={}, knowledge_nodes=[],
        self_state={"llm_available": True}, signal=SimpleNamespace(salience=0.9),
        uncertainty=SimpleNamespace(summary=lambda: {}),
    )
    plan = await planner.plan(ctx)
    assert plan.steps[0].type == "respond"


@pytest.mark.asyncio
async def test_factual_question_uses_local_caller_without_agent_tools():
    calls = []

    async def local_llm(system, messages):
        calls.append("local")
        return json.dumps({"steps": [{"type": "respond", "payload": {
            "content": "The local model answered."}}], "rationale": "answer", "confidence": 0.9})

    async def tool_llm(system, messages):
        calls.append("tool")
        raise AssertionError("ordinary factual chat must not invoke tool routing")

    planner = Planner(llm_caller=tool_llm, identity_context=lambda: "You are SAM.")
    planner._general_llm = local_llm
    ctx = SimpleNamespace(
        raw_input="tell me about black holes", active_goal=None, working_context={},
        knowledge_nodes=[], self_state={"llm_available": True},
        signal=SimpleNamespace(salience=0.9),
        uncertainty=SimpleNamespace(summary=lambda: {}),
    )
    plan = await planner.plan(ctx)
    assert calls == ["local"]
    assert plan.steps[0].payload["content"] == "The local model answered."


@pytest.mark.asyncio
async def test_plain_factual_chat_cannot_become_an_action():
    async def forbidden_tool_plan(*args):
        raise AssertionError("tool planner should not be used for factual chat")

    async def plain_chat(system, messages):
        return "Black holes are regions of spacetime with an event horizon."

    planner = Planner(llm_caller=forbidden_tool_plan, identity_context=lambda: "SAM")
    planner._plain_chat_llm = plain_chat
    ctx = SimpleNamespace(
        raw_input="TELL ME ABOUT BLACK HOLE", active_goal=None, working_context={},
        knowledge_nodes=[], self_state={"llm_available": True},
        signal=SimpleNamespace(salience=0.9),
        uncertainty=SimpleNamespace(summary=lambda: {}),
    )
    plan = await planner.plan(ctx)
    assert [step.type for step in plan.steps] == ["respond"]
    assert plan.rationale == "local_factual_chat"
    assert "event horizon" in plan.steps[0].payload["content"]


@pytest.mark.asyncio
async def test_unclassified_conversation_does_not_call_agent_tools():
    async def forbidden(*args):
        raise AssertionError("ordinary conversation must not trigger agent tools")

    async def conversational(system, messages):
        return "I understand the request; could you clarify who you mean?"

    planner = Planner(llm_caller=forbidden, identity_context=lambda: "SAM")
    planner._plain_chat_llm = conversational
    ctx = SimpleNamespace(
        raw_input="so if you see my friend send them home to me",
        active_goal=None, working_context={}, knowledge_nodes=[],
        self_state={"llm_available": True}, signal=SimpleNamespace(salience=0.9),
        uncertainty=SimpleNamespace(summary=lambda: {}),
    )
    plan = await planner.plan(ctx)
    assert plan.rationale == "local_factual_chat"
    assert plan.steps[0].type == "respond"


@pytest.mark.asyncio
async def test_explicit_file_action_keeps_tool_path():
    async def agent(system, messages):
        return json.dumps({"steps": [{"type": "respond", "payload": {
            "content": "I will inspect the requested file."}}], "rationale": "action", "confidence": 0.9})

    async def forbidden(*args):
        raise AssertionError("explicit file actions must not go to plain chat")

    planner = Planner(llm_caller=agent, identity_context=lambda: "SAM")
    planner._plain_chat_llm = forbidden
    ctx = SimpleNamespace(
        raw_input="inspect the file named report on my desktop",
        active_goal=None, working_context={}, knowledge_nodes=[],
        self_state={"llm_available": True}, signal=SimpleNamespace(salience=0.9),
        uncertainty=SimpleNamespace(summary=lambda: {}),
    )
    await planner.plan(ctx)


@pytest.mark.asyncio
async def test_plain_chat_gets_prior_turns_in_order():
    messages_seen = []

    async def plain_chat(system, messages):
        messages_seen.extend(messages)
        return "We were discussing the blue notebook, sir."

    planner = Planner(llm_caller=None, identity_context=lambda: "SAM")
    planner._plain_chat_llm = plain_chat
    ctx = SimpleNamespace(
        raw_input="what color was it?", active_goal=None, working_context={},
        knowledge_nodes=[], self_state={"llm_available": True},
        signal=SimpleNamespace(salience=0.9),
        uncertainty=SimpleNamespace(summary=lambda: {}),
    )
    token = set_recent_turns((("user", "I have a blue notebook."),
                              ("assistant", "I can help with the notebook, sir.")))
    try:
        await planner.plan(ctx)
    finally:
        reset_recent_turns(token)
    assert [message["role"] for message in messages_seen] == ["user", "assistant", "user"]
    assert messages_seen[0]["content"] == "I have a blue notebook."
    assert messages_seen[-1]["content"] == "what color was it?"
    assert recent_turns() == ()
