import pytest

from agent_system.hand_tools import register_hand_tools
from agent_system.registry import ToolRegistry
from application.control.os_control import OSControl
from application.control.permissions import PermissionEngine, Risk


class FakeCore:
    def __init__(self): self.calls=[]
    def execute(self, action): self.calls.append(action); return type('R', (), {'succeeded': True, 'output':'executed', 'error':None})()


@pytest.mark.asyncio
async def test_hand_tools_use_os_control_for_host_actions(tmp_path):
    core = FakeCore()
    perms = PermissionEngine(require_confirmation_for={Risk.HIGH, Risk.CRITICAL})
    os_control = OSControl(core, perms)
    reg = ToolRegistry()
    register_hand_tools(reg, core, workspace_policy=None, os_control=os_control)
    assert await reg.invoke('hand.type_text', text='hello') == 'executed'
    with pytest.raises(PermissionError):
        await reg.invoke('hand.execute_command', command='echo hi')
    assert len(core.calls) == 1
    perms.grant('execute_command')
    assert await reg.invoke('hand.execute_command', command='echo hi') == 'executed'
    assert len(core.calls) == 2
