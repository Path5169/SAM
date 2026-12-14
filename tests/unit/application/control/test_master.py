import asyncio
from agent_system.workspace_policy import WorkspacePolicy
from application.control.master import MasterAgent
from application.control.permissions import Risk
def test_file_and_permissions(tmp_path):
    async def run():
        a=MasterAgent(workspace_policy=WorkspacePolicy([tmp_path]))
        r=await a.execute('create_file',path=str(tmp_path/'x.txt'),content='hello');assert r.success
        r=await a.execute('run_command',risk=Risk.CRITICAL,command=['python','-c','print(1)']);assert not r.success and 'Confirmation' in(r.error or '')
    asyncio.run(run())
def test_connectors_are_explicit():
    a=MasterAgent(workspace_policy=WorkspacePolicy([]));assert {'email','whatsapp','instagram','github','discord'} <= {c.name for c in a.connectors.list()}
