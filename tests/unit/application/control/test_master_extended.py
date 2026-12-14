import asyncio
from application.control.master import MasterAgent
from application.control.permissions import Risk
from application.control.device import DeviceNode
from application.control.automation import Automation
from agent_system.workspace_policy import WorkspacePolicy

def test_master_status_devices_automation(tmp_path):
    async def cb(): return 'ok'
    a=MasterAgent(workspace_policy=WorkspacePolicy([tmp_path]))
    a.devices.register(DeviceNode('laptop','Laptop',{'chat','coding'}))
    a.automations.add(Automation('a','heartbeat',3600,cb))
    st=a.status()
    assert st['name']=='SAM' and st['devices']==1 and st['automations']==1 and 'whatsapp' in st['connectors']

def test_connector_requires_configuration(tmp_path):
    async def run():
        a=MasterAgent(workspace_policy=WorkspacePolicy([tmp_path]))
        r=await a.execute('connector',name='whatsapp',operation='send_text',to='123',text='hi')
        assert not r.success and 'not configured' in (r.error or '').lower()
    asyncio.run(run())

def test_system_control_can_run_after_explicit_approval(tmp_path):
    async def run():
        a=MasterAgent(workspace_policy=WorkspacePolicy([tmp_path]))
        r=await a.execute('run_command',risk=Risk.CRITICAL,command=['python','-c','print(7)'],approved=True)
        assert r.success and r.output['returncode']==0 and r.output['stdout'].strip()=='7'
    asyncio.run(run())
