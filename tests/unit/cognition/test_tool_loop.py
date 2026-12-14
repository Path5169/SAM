"""Tests for cognition.coordinator.tool_loop."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent_system.execution_policy import ApprovalRequired, ExecutionPolicy
from agent_system.registry import ToolRegistry, ToolSpec
from cognition.coordinator.tool_loop import _extract_tool_call, _format_tool_catalog, run_tool_loop


class _FakeGateway:
    def __init__(self, responses: list[str], *, error: str = "") -> None:
        self._responses = list(responses)
        self._error = error
        self.calls: list[dict] = []
        self._initialized = True

    async def generate(self, req):
        self.calls.append({"system": req.system_prompt, "messages": list(req.messages)})
        if self._error and not self._responses:
            return SimpleNamespace(text="", error=self._error, model_used="fake")
        txt = self._responses.pop(0) if self._responses else ""
        return SimpleNamespace(text=txt, error="", model_used="fake")


def test_extract_tool_call_variants():
    assert _extract_tool_call("Just a normal reply.") is None
    assert _extract_tool_call('```json\n{"tool": "system.health", "args": {}}\n```') == ("system.health", {})
    assert _extract_tool_call('{"tool": "hand.read_file", "arguments": {"path": "a.txt"}}') == (
        "hand.read_file",
        {"path": "a.txt"},
    )
    name, bad_args = _extract_tool_call('{"tool": "hand.read_file", "args": ["a.txt"]}')
    assert name == "hand.read_file"
    assert not isinstance(bad_args, dict)


def test_format_tool_catalog_shows_required_and_types():
    reg = ToolRegistry()
    reg.register(ToolSpec(
        name="hand.read_file",
        description="Read a file",
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}, "max_chars": {"type": "integer"}},
            "required": ["path"],
        },
    ))
    cat = _format_tool_catalog(reg)
    assert "hand.read_file(path: string [required], max_chars?: integer)" in cat


@pytest.mark.asyncio
async def test_run_tool_loop_recovers_from_invalid_args_and_synthesizes_at_step_limit():
    reg = ToolRegistry()
    calls = []

    async def read_fn(path: str) -> str:
        calls.append(path)
        return f"contents of {path}"

    reg.register(ToolSpec(
        name="hand.read_file",
        description="Read a file",
        parameters={"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        fn=read_fn,
    ))

    gw = _FakeGateway([
        '{"tool": "hand.read_file", "args": {"wrong": 1}}',  # step 1: invalid args
        '{"tool": "hand.read_file", "args": {"path": "ok.txt"}}',  # step 2 (max_steps=2): valid call
        "The file ok.txt contains: contents of ok.txt",  # synthesis call
    ])

    text, tools = await run_tool_loop(
        model_gateway=gw,
        system_prompt="Be concise.",
        messages=[{"role": "user", "content": "Read ok.txt"}],
        tool_registry=reg,
        max_steps=2,
    )
    assert calls == ["ok.txt"]
    assert tools == ["hand.read_file"]
    assert "contents of ok.txt" in text


@pytest.mark.asyncio
async def test_run_tool_loop_propagates_approval_required():
    reg = ToolRegistry()
    reg._execution_policy = ExecutionPolicy(max_autonomous_risk="reversible")

    async def del_fn(path: str) -> str:
        return "deleted"

    reg.register(ToolSpec(
        name="hand.delete_file",
        description="Delete a file",
        parameters={"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        fn=del_fn,
        risk_tier="destructive",
    ))

    gw = _FakeGateway(['{"tool": "hand.delete_file", "args": {"path": "x.txt"}}'])
    with pytest.raises(ApprovalRequired):
        await run_tool_loop(
            model_gateway=gw,
            system_prompt="Be concise.",
            messages=[{"role": "user", "content": "Delete x.txt"}],
            tool_registry=reg,
            max_steps=3,
        )
