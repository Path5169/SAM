import pytest
from agent_system.orchestrator import AgentOrchestrator, AgentSpec, SubAgentRunner
from agent_system.registry import ToolRegistry


@pytest.mark.asyncio
async def test_subagent_can_delegate_with_depth_control():
    registry = ToolRegistry()
    calls = []
    def factory(spec, registry):
        async def run(goal):
            if spec.depth == 1:
                return 'parent'
            return 'child'
        return SubAgentRunner(spec, run)
    orch = AgentOrchestrator(registry, factory)
    result = await orch.run([{'role':'researcher','goal':'find facts'}], max_depth=2)
    assert result.results[0].success
    assert result.results[0].output == 'parent'
