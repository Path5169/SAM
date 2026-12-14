from __future__ import annotations

import pytest

from model_evolution.registry import EvolutionRegistry, ExperimentState, RegistryError


def _registry(tmp_path):
    return EvolutionRegistry(tmp_path / "evolution.sqlite3", tmp_path / "store")


def _candidate(registry, tmp_path):
    exp = registry.create_experiment("pilot", "Qwen/Qwen2.5-7B-Instruct", actor="researcher")
    registry.transition_experiment(exp, ExperimentState.APPROVED, actor="reviewer")
    registry.transition_experiment(exp, ExperimentState.DATASET_READY, actor="reviewer", dataset_id="dataset-v1")
    registry.transition_experiment(exp, ExperimentState.TRAINING, actor="runner")
    artifact = tmp_path / "adapter.safetensors"
    artifact.write_bytes(b"real candidate bytes")
    model = registry.register_candidate(experiment_id=exp, architecture="qwen2", base_checkpoint_hash="a" * 64,
                                       tokenizer_id="Qwen/Qwen2.5-7B-Instruct", artifact_path=artifact,
                                       dataset_id="dataset-v1", training_config={"seed": 7})
    registry.transition_experiment(exp, ExperimentState.EVALUATING, actor="runner")
    return exp, model, artifact


def test_promotion_requires_validation_and_human_approval(tmp_path):
    registry = _registry(tmp_path)
    exp, model, _ = _candidate(registry, tmp_path)
    with pytest.raises(RegistryError):
        registry.promote(model, actor="operator")
    registry.record_evaluation(model, {"regression_passed": True}, passed=True, actor="evaluator")
    with pytest.raises(RegistryError):
        registry.promote(model, actor="operator")
    registry.approve_promotion(model, approved_by="human", reason="all gates pass")
    registry.promote(model, actor="operator")
    assert registry.get_experiment(exp)["state"] == ExperimentState.PROMOTED.value
    assert any(e["event_type"] == "evolution.model.promoted" for e in registry.audit_trail(model))


def test_candidate_integrity_failure_blocks_evaluation(tmp_path):
    registry = _registry(tmp_path)
    _, model, artifact = _candidate(registry, tmp_path)
    artifact.write_bytes(b"tampered")
    with pytest.raises(RegistryError, match="integrity"):
        registry.record_evaluation(model, {"score": 1}, passed=True, actor="evaluator")


def test_illegal_transition_is_rejected(tmp_path):
    registry = _registry(tmp_path)
    exp = registry.create_experiment("pilot", "Qwen/Qwen2.5-7B-Instruct")
    with pytest.raises(RegistryError, match="Illegal"):
        registry.transition_experiment(exp, ExperimentState.TRAINING, actor="runner")
