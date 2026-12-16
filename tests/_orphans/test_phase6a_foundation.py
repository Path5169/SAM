"""Verification tests for Phase 6A: Secret Redaction, Project-Scoped Policy, and LLM Reasoning."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from autonomy.task_engine.models import TaskRecord
from autonomy.task_engine.sqlite_store import SQLiteTaskStore
from cognition.coordinator.coordinator import CognitiveCoordinator
from cognition.schemas import EpistemicStatus
from cognition.subsystems.reasoning import ReasoningSubsystem
from intelligence.gateway.schemas import InferenceResult, InferenceStatus
from memory.manager import MemoryManager
from security.permission_engine import (
    AutonomyMode,
    DataTrustLevel,
    PermissionEngine,
    PolicyDecisionOutcome,
    ProjectPermissionProfile,
)
from security.redaction import redact_structure, redact_text


def test_secret_redaction_preserves_diagnostics_and_strips_secrets() -> None:
    sample = (
        "Error connecting to postgres://admin:SuperSecret99@db.local:5432/sam\n"
        "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjMifQ.signature123\n"
        "OPENAI_API_KEY=sk-proj-1234567890abcdefghij123456\n"
        "GITHUB_TOKEN=ghp_1234567890abcdefghijklmnopqrstuvwxyz\n"
        "password=my_secret_pass\n"
    )
    res = redact_text(sample)
    assert res.redaction_count >= 5
    assert "SuperSecret99" not in res.text
    assert "sk-proj-1234567890" not in res.text
    assert "ghp_1234567890" not in res.text
    assert "my_secret_pass" not in res.text
    assert "[REDACTED_" in res.text
    assert "Error connecting to" in res.text


def test_memory_and_task_store_redact_before_persistence(tmp_path: Path) -> None:
    mem_db = tmp_path / "mem.db"
    mm = MemoryManager(db_path=mem_db)
    try:
        mm.remember_turn("user", "My key is sk-ant-abcdefghijklmnopqrstuvwx1234")
        turns = mm.get_working_context().conversation_turns
        assert len(turns) == 1
        assert "sk-ant-" not in turns[0]["content"]
        assert "[REDACTED_API_KEY]" in turns[0]["content"]
    finally:
        mm.close()

    task_db = tmp_path / "tasks.db"
    store = SQLiteTaskStore(db_path=task_db)
    task = TaskRecord(
        objective="Check DB postgres://user:topsecret@localhost/app",
        error="Failed with api_key=verysecretvalue123",
    )
    store.save_task(task)
    loaded = store.get_task(task.task_id)
    assert loaded is not None
    assert "topsecret" not in loaded.objective
    assert "verysecretvalue123" not in (loaded.error or "")


@dataclass
class _FakeToolSpec:
    name: str
    risk_tier: str = "reversible"


def test_policy_engine_project_scoping_and_untrusted_isolation(tmp_path: Path) -> None:
    proj_a = tmp_path / "proj_a"
    proj_b = tmp_path / "proj_b"
    proj_a.mkdir()
    proj_b.mkdir()

    from agent_system.workspace_policy import WorkspacePolicy
    ws_policy = WorkspacePolicy(allowed_roots=(tmp_path,))
    engine = PermissionEngine(workspace_policy=ws_policy, autonomy_mode=AutonomyMode.AUTO)
    engine.register_project_profile(ProjectPermissionProfile(
        project_id="proj_a",
        root_paths=(proj_a,),
        autonomy_mode=AutonomyMode.AUTO,
    ))

    write_spec = _FakeToolSpec(name="hand.write_file", risk_tier="reversible")
    read_spec = _FakeToolSpec(name="hand.read_file", risk_tier="read_only")

    # Allowed inside proj_a for trusted user
    d1 = engine.evaluate(write_spec, {"path": str(proj_a / "main.py")}, project_id="proj_a", trust_level=DataTrustLevel.USER)
    assert d1.outcome == PolicyDecisionOutcome.ALLOW

    # Blocked/requires approval when targeting proj_b from proj_a scope
    d2 = engine.evaluate(write_spec, {"path": str(proj_b / "other.py")}, project_id="proj_a", trust_level=DataTrustLevel.USER)
    assert d2.outcome == PolicyDecisionOutcome.REQUIRE_APPROVAL

    # Untrusted external content cannot silently run productive/write actions
    d3 = engine.evaluate(write_spec, {"path": str(proj_a / "main.py")}, project_id="proj_a", trust_level=DataTrustLevel.UNTRUSTED_EXTERNAL)
    assert d3.outcome == PolicyDecisionOutcome.REQUIRE_APPROVAL

    # Untrusted content CAN still perform routine read-only inspection
    d4 = engine.evaluate(read_spec, {"path": str(proj_a / "main.py")}, project_id="proj_a", trust_level=DataTrustLevel.UNTRUSTED_EXTERNAL)
    assert d4.outcome == PolicyDecisionOutcome.ALLOW
    assert len(engine.decision_log) == 4


class _FakeGateway:
    def __init__(self, content: str, status: InferenceStatus = InferenceStatus.SUCCESS) -> None:
        self._content = content
        self._status = status
        self.calls: list[Any] = []

    async def generate(self, req: Any) -> InferenceResult:
        self.calls.append(req)
        return InferenceResult(
            status=self._status,
            text=self._content,
            model_id="qwen2.5:7b",
        )


def test_reasoning_uses_gateway_and_falls_back_honestly() -> None:
    payload = """
    {
      "decomposition": ["Inspect auth module", "Check token expiry", "Run auth tests"],
      "hypotheses": [
        {"summary": "Clock skew causes early expiry", "confidence": 0.7, "supporting_evidence": ["UTC mismatch"], "counter_evidence": []},
        {"summary": "Secret key rotated", "confidence": 0.3, "supporting_evidence": [], "counter_evidence": ["Old tokens still fail"]}
      ],
      "uncertainty_score": 0.35,
      "recommended_approach": "inspect_and_test",
      "caveats": ["Verify server timezone"]
    }
    """
    gw = _FakeGateway(payload)
    coord = CognitiveCoordinator(model_gateway=gw)
    plan, decision, _ = asyncio.run(coord.process_user_objective("Debug auth token expiry"))
    assert len(gw.calls) == 2
    assert gw.calls[0].caller == "cognition.reasoning"
    assert gw.calls[1].caller == "cognition.planning"
    assert len(plan.steps) == 3

    # Offline fallback must mark epistemic_status as UNCERTAIN
    offline_rs = ReasoningSubsystem(model_gateway=None)
    offline_res = asyncio.run(offline_rs.analyze("Debug auth token expiry"))
    assert offline_res.epistemic_status == EpistemicStatus.UNCERTAIN
    assert offline_res.uncertainty_score >= 0.7
