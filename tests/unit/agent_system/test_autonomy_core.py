import asyncio

from agent_system.autonomy import AutonomousCore, MissionVerifier, StrategyEngine, MissionStore


class FakeResult:
    def __init__(self, text):
        self.merged_output = text


class FakeManager:
    async def deploy(self, goal, **kwargs):
        role = kwargs.get("role")
        if role == "reviewer":
            return FakeResult("implementation complete and tests passed")
        return FakeResult(f"{role} contribution complete")


def test_mission_persists_and_loads(tmp_path):
    store = MissionStore(tmp_path)
    core = AutonomousCore(FakeManager(), store_root=str(tmp_path))
    m = core.create_mission("build a project", success_criteria=["tests passed"])
    store.save(m)
    loaded = store.load(m.mission_id)
    assert loaded is not None
    assert loaded.objective == m.objective


def test_strategy_is_capability_aware():
    s = StrategyEngine().choose("build and debug a Python application")
    assert s.name == "software_delivery"
    assert "coder" in s.roles
    assert s.parallel is True


def test_verifier_does_not_trust_empty_output():
    r = MissionVerifier().verify(
        type("M", (), {"success_criteria": ["tests passed"]})(), ""
    )
    assert r.passed is False
    assert r.score == 0


def test_autonomous_mission_executes_and_verifies(tmp_path):
    core = AutonomousCore(FakeManager(), store_root=str(tmp_path))
    m = core.create_mission("build a project", success_criteria=["tests passed"])
    result = asyncio.run(core.supervisor.run(m))
    assert result.state == "COMPLETED"
    assert result.evidence
    assert len(result.tasks) >= 2
