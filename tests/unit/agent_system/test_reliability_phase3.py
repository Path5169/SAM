import asyncio
import json

from agent_system.autonomy import AutonomousCore
from agent_system.reliability import CheckpointStore, IndependentVerifier, FailureAnalyzer, RecoveryController


class R:
    def __init__(self, text):
        self.merged_output = text


class Manager:
    async def deploy(self, goal, **kwargs):
        role = kwargs.get("role")
        if role == "reviewer":
            return R("implementation complete; tests passed; verified")
        return R(f"{role} contribution complete")


def test_checkpoint_roundtrip_and_integrity(tmp_path):
    store = CheckpointStore(tmp_path)
    cp = store.create("m1", 2, {"state": "RUNNING", "n": 3})
    latest = store.latest("m1")
    assert latest is not None
    assert latest.checksum == cp.checksum
    assert store.restore(latest, lambda s: s["n"]) == 3


def test_checkpoint_detects_tampering(tmp_path):
    store = CheckpointStore(tmp_path)
    cp = store.create("m1", 1, {"ok": True})
    path = store._path("m1", cp.checkpoint_id)
    data = json.loads(path.read_text())
    data["state"]["ok"] = False
    path.write_text(json.dumps(data))
    assert store.latest("m1") is None


def test_independent_verifier_requires_complete_task_graph():
    class T:
        def __init__(self, status): self.status = status
    class M:
        success_criteria = ["tests passed"]
        tasks = {"a": T("COMPLETED"), "b": T("FAILED")}
    r = IndependentVerifier().verify(M(), "tests passed")
    assert not r.passed
    assert any(c.name == "task_graph_complete" and not c.passed for c in r.checks)


def test_failure_analyzer_and_bounded_recovery():
    d = FailureAnalyzer().diagnose("timeout while running agent")
    assert d.category == "timeout"
    assert RecoveryController().decide(d, 1, 3).retry
    assert not RecoveryController().decide(d, 3, 3).retry


def test_phase3_mission_creates_checkpoint_and_completes(tmp_path):
    core = AutonomousCore(Manager(), store_root=str(tmp_path / "missions"))
    mission = core.create_mission("build a project", success_criteria=["tests passed"])
    result = asyncio.run(core.supervisor.run(mission))
    assert result.state == "COMPLETED"
    assert core.supervisor.checkpoint_store.latest(result.mission_id) is not None
    assert result.evidence
