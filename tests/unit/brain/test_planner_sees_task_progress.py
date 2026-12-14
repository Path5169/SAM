"""The model prompt on pass 2+ must contain the real tool log (the root cause
of 'fails / claims done': previously it never saw tool results)."""
import json
from types import SimpleNamespace

import pytest

from brain.executive.planner import Planner
from brain.executive.turn_context import reset_progress, set_progress


def _ctx(text):
    return SimpleNamespace(
        raw_input=text, active_goal=None, working_context={}, knowledge_nodes=[],
        self_state={"llm_available": True}, signal=SimpleNamespace(salience=0.9),
        uncertainty=SimpleNamespace(summary=lambda: {}),
    )


@pytest.mark.asyncio
async def test_prompt_contains_tool_log_mid_task():
    seen = []

    async def llm(system, messages):
        seen.append((system, json.loads(messages[0]["content"])))
        return json.dumps({"steps": [{"type": "respond", "payload": {"content": "ok"}}],
                           "rationale": "x", "confidence": 0.9})

    planner = Planner(llm_caller=llm, identity_context=lambda: "You are SAM.")
    tok = set_progress({"goal": "create folder A then file B", "note": "", "steps": [
        {"n": 1, "tool": "create_dir", "args": {"path": "Desktop/A"}, "ok": True,
         "detail": "The folder 'A' was created on your Desktop."}]})
    try:
        await planner.plan(_ctx("create folder A then file B"))
    finally:
        reset_progress(tok)
    system, payload = seen[0]
    assert payload["task_progress"]["recent_steps"][0]["tool"] == "create_dir"
    assert "was created" in payload["task_progress"]["recent_steps"][0]["result"]
    assert "REAL log" in system


@pytest.mark.asyncio
async def test_no_progress_key_on_first_pass():
    seen = []

    async def llm(system, messages):
        seen.append(json.loads(messages[0]["content"]))
        return json.dumps({"steps": [{"type": "respond", "payload": {"content": "ok"}}],
                           "rationale": "x", "confidence": 0.9})

    planner = Planner(llm_caller=llm, identity_context=lambda: "You are SAM.")
    await planner.plan(_ctx("create folder A then file B"))
    assert "task_progress" not in seen[0]
