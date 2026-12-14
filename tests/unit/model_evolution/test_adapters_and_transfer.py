import pytest

from model_evolution.adapters import AdapterCompatibilityError, AdapterManifest, assert_compatible
from model_evolution.datasets import DatasetExample
from model_evolution.knowledge_transfer import build_preferences, build_sft


def _manifest(tmp_path, name, base_hash="a" * 64):
    artifact = tmp_path / f"{name}.safetensors"; artifact.write_bytes(name.encode())
    return AdapterManifest.create(adapter_id=name, capability="coding", base_model="Qwen/Qwen2.5-7B-Instruct", base_checkpoint_hash=base_hash, tokenizer_id="Qwen/Qwen2.5-7B-Instruct", dataset_id="d1", training_config={}, evaluation_report={"passed": True}, artifact_path=artifact, target_modules=["q_proj"])


def test_adapter_compatibility_is_explicit_and_integrity_checked(tmp_path):
    left, right = _manifest(tmp_path, "left"), _manifest(tmp_path, "right")
    assert_compatible(left, right)
    with pytest.raises(AdapterCompatibilityError): assert_compatible(left, _manifest(tmp_path, "other", "b" * 64))


def test_knowledge_transfer_builds_sft_and_preferences():
    item = DatasetExample("do", "good", "coding", {"source_type": "teacher", "source_id": "t"}, "bad")
    assert build_sft([item], system_prompt="SAM")[0].messages[-1]["content"] == "good"
    assert build_preferences([item])[0].rejected == "bad"
    with pytest.raises(ValueError): build_preferences([DatasetExample("x", "same", "x", {"source_type": "x", "source_id": "x"}, "same")])
