"""Regression from a live run: a multi-step request was hijacked by the
'list Desktop' shortcut, which listed the Desktop and reported it as the answer
while the create steps never ran."""
import json
from types import SimpleNamespace

import pytest

from brain.executive.planner import Planner
from brain.executive.request_shape import is_multi_step_request as multi
from runtime.chat.runtime import _requests_desktop_listing

CREATE_THEN_LIST = ('Create a folder called SAM_TEST on my Desktop. Inside it create 3 files: '
                    'a.txt containing "one", b.txt containing "two", and c.txt containing "three". '
                    'Then list the folder and tell me what is in it.')


def test_live_failure_prompt_is_compound_but_would_have_matched_listing_shortcut():
    assert _requests_desktop_listing(CREATE_THEN_LIST, [])   # the shortcut that hijacked it
    assert multi(CREATE_THEN_LIST)                           # ...is now bypassed by this guard


@pytest.mark.parametrize("text", [
    "In SAM_TEST on my Desktop, read a.txt, b.txt and c.txt, then create summary.txt with the words.",
    "make a folder on my desktop and then put a file in it",
    "read a.txt and delete b.txt",
])
def test_compound_requests_detected(text):
    assert multi(text)


@pytest.mark.parametrize("text", [
    "list the files on my desktop",
    "show me my desktop files",
    "create a folder called Napoleon on my desktop",
    "create a file named notes on my desktop and inside it write hello",
    "check the file named todo on my desktop",
    "what is a black hole",
])
def test_single_requests_keep_fast_shortcuts(text):
    assert not multi(text)


@pytest.mark.asyncio
async def test_planner_sends_compound_request_to_tool_model_not_plain_chat():
    seen = []

    async def llm(system, messages):
        seen.append(json.loads(messages[0]["content"])["input"])
        return json.dumps({"steps": [{"type": "tool", "payload": {
            "name": "hand.create_dir", "args": {"path": "Desktop/SAM_TEST"}}}],
            "rationale": "tool_call:hand.create_dir", "confidence": 0.85})

    async def plain(system, messages):
        raise AssertionError("compound action must not be answered as plain chat")

    planner = Planner(llm_caller=llm, identity_context=lambda: "You are SAM.")
    planner._plain_chat_llm = plain
    ctx = SimpleNamespace(
        raw_input="In SAM_TEST on my Desktop, read a.txt then create summary.txt",
        active_goal=None, working_context={}, knowledge_nodes=[],
        self_state={"llm_available": True}, signal=SimpleNamespace(salience=0.9),
        uncertainty=SimpleNamespace(summary=lambda: {}),
    )
    plan = await planner.plan(ctx)
    assert plan.steps[0].type == "tool"
    assert len(seen) == 1
