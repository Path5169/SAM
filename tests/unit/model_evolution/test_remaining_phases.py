import asyncio

import pytest

from model_evolution.adapters import AdapterManifest
from model_evolution.evaluation import Benchmark, BenchmarkCase, DeterministicEvaluator
from model_evolution.merging import plan_merge
from model_evolution.research import ImprovementResearcher
from model_evolution.registry import EvolutionRegistry
from model_evolution.service import EvolutionService
from runtime.events.router import EventRouter


def _adapter(tmp_path, name):
    artifact = tmp_path / f"{name}.safetensors"; artifact.write_bytes(name.encode())
    return AdapterManifest.create(adapter_id=name, capability="coding", base_model="Qwen/Qwen2.5-7B-Instruct", base_checkpoint_hash="a" * 64, tokenizer_id="Qwen/Qwen2.5-7B-Instruct", dataset_id="d", training_config={}, evaluation_report={"passed": True}, artifact_path=artifact, target_modules=["q_proj"])


def test_merge_planning_never_overwrites_or_promotes(tmp_path):
    plan = plan_merge([_adapter(tmp_path, "one"), _adapter(tmp_path, "two")], method="ties", output_dir=tmp_path / "candidate")
    assert plan.method == "ties" and plan.config["requires_human_promotion"]
    (tmp_path / "occupied").mkdir(); (tmp_path / "occupied" / "x").write_text("x")
    with pytest.raises(ValueError, match="empty"): plan_merge([_adapter(tmp_path, "three"), _adapter(tmp_path, "four")], method="linear", output_dir=tmp_path / "occupied")


def test_research_proposal_and_runtime_event_snapshot(tmp_path):
    benchmark = Benchmark([BenchmarkCase("x", "coding", "x", ("pass",))])
    report = DeterministicEvaluator().run(benchmark, "candidate", lambda *_: "fail")
    assert ImprovementResearcher().propose(report)[0].capability == "coding"
    service = EvolutionService(EvolutionRegistry(tmp_path / "db.sqlite", tmp_path / "store"))
    captured = []
    async def publish():
        router = EventRouter(); router.subscribe_all(lambda event: captured.append(event))
        await service.publish(router, "evolution.experiment.created", {"id": "e1"})
    asyncio.run(publish())
    assert captured[0].payload["event_type"] == "evolution.experiment.created"
    assert service.snapshot()["experiments"] == []
