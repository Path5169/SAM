import asyncio
import pytest

from agent_system.registry import ToolRegistry, ToolSpec
from agent_system.execution_policy import ExecutionPolicy


@pytest.mark.asyncio
async def test_registry_authorizer_is_unskippable_before_tool_fn():
    called = []
    async def fn(**kwargs):
        called.append(kwargs)
        return 'ok'
    reg = ToolRegistry()
    reg.register(ToolSpec('danger', 'A deliberately dangerous test tool.', {'type':'object','properties':{}}, fn, risk_tier='system_control'))
    policy = ExecutionPolicy(max_autonomous_risk='reversible')
    reg.set_authorizer(policy.authorize)
    with pytest.raises(PermissionError):
        await reg.invoke('danger')
    assert called == []
    policy.approve('danger')
    assert await reg.invoke('danger') == 'ok'
    assert called == [{}]
