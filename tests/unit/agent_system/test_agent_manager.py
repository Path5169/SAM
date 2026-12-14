import pytest
from agent_system.orchestrator import AgentManager, AgentOrchestrator, SubAgentRunner
from agent_system.registry import ToolRegistry

@pytest.mark.asyncio
async def test_agent_manager_deploys_scoped_agent():
    reg = ToolRegistry()
    async def fn(goal): return f'done:{goal}'
    def factory(spec, registry): return SubAgentRunner(spec, fn)
    manager = AgentManager(AgentOrchestrator(reg, factory))
    result = await manager.deploy('research the task', role='researcher', tools=[])
    assert result.results[0].success
    assert result.results[0].output == 'done:research the task'
