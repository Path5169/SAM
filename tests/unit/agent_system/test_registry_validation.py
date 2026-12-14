"""Tests for ToolRegistry schema validation, timeouts, and failure handling."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from agent_system.execution_policy import ApprovalRequired, ExecutionPolicy
from agent_system.registry import ToolRegistry, ToolSpec, ToolValidationError


@pytest.mark.asyncio
async def test_registry_validates_required_and_unexpected_args():
    reg = ToolRegistry()
    called = []

    async def read_fn(path: str) -> str:
        called.append(path)
        return f"read:{path}"

    reg.register(ToolSpec(
        name="hand.read_file",
        description="Read a file",
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string", "minLength": 1}},
            "required": ["path"],
        },
        fn=read_fn,
    ))

    with pytest.raises(ToolValidationError, match="missing required argument"):
        await reg.invoke("hand.read_file")
    with pytest.raises(ToolValidationError, match="unexpected argument"):
        await reg.invoke("hand.read_file", path="a.txt", bogus=123)
    with pytest.raises(ToolValidationError, match="expected string"):
        await reg.invoke("hand.read_file", path=42)
    with pytest.raises(ToolValidationError, match="length >="):
        await reg.invoke("hand.read_file", path="")
    assert called == []

    res = await reg.invoke("hand.read_file", path="hello.txt")
    assert res == "read:hello.txt"
    assert called == ["hello.txt"]


@pytest.mark.asyncio
async def test_registry_enforces_timeout():
    reg = ToolRegistry()

    async def slow_tool() -> str:
        await asyncio.sleep(0.5)
        return "done"

    reg.register(ToolSpec(
        name="slow.op",
        description="Slow op",
        parameters={"type": "object", "properties": {}},
        fn=slow_tool,
        timeout_seconds=0.05,
    ))

    with pytest.raises(asyncio.TimeoutError):
        await reg.invoke("slow.op")


@pytest.mark.asyncio
async def test_registry_detects_structured_failure_and_records_invoke():
    reg = ToolRegistry()
    records = []
    reg._invoke_listeners.append(records.append)

    async def fail_obj() -> SimpleNamespace:
        return SimpleNamespace(success=False, error="app missing")

    async def fail_dict() -> dict:
        return {"success": False, "error": "bad state"}

    reg.register(ToolSpec(name="fail.obj", description="fail", fn=fail_obj))
    reg.register(ToolSpec(name="fail.dict", description="fail", fn=fail_dict))

    with pytest.raises(RuntimeError, match="app missing"):
        await reg.invoke("fail.obj")
    with pytest.raises(RuntimeError, match="bad state"):
        await reg.invoke("fail.dict")

    assert len(records) == 2
    assert all(not r.success for r in records)


@pytest.mark.asyncio
async def test_registry_enforces_execution_policy_approval():
    reg = ToolRegistry()
    reg._execution_policy = ExecutionPolicy(max_autonomous_risk="reversible")
    executed = []

    async def delete_fn(path: str) -> str:
        executed.append(path)
        return "deleted"

    reg.register(ToolSpec(
        name="hand.delete_file",
        description="Delete file",
        parameters={"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        fn=delete_fn,
        risk_tier="destructive",
    ))

    with pytest.raises(ApprovalRequired):
        await reg.invoke("hand.delete_file", path="x.txt")
    assert executed == []
