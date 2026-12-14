import json
import pytest

from model_evolution.training import HardwareStatus, QLoRAConfig, QLoRATrainingJob, TrainingPreflightError


def _config(tmp_path, **changes):
    raw = {"base_model": "Qwen/Qwen2.5-7B-Instruct", "quantization": {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_use_double_quant": True}, "training": {"max_steps": 8, "per_device_train_batch_size": 1, "gradient_checkpointing": True}}
    raw.update(changes)
    path = tmp_path / "pilot.json"; path.write_text(json.dumps(raw))
    return path


def test_qlora_config_enforces_foundation_and_6gb_profile(tmp_path):
    assert QLoRAConfig.load(_config(tmp_path)).max_steps == 8
    with pytest.raises(TrainingPreflightError): QLoRAConfig.load(_config(tmp_path, base_model="other"))


def test_job_requires_headroom_and_explicit_confirmation(tmp_path):
    cfg = QLoRAConfig.load(_config(tmp_path))
    low = QLoRATrainingJob(cfg, probe=lambda: HardwareStatus(True, "GPU", 4000, 6144))
    with pytest.raises(TrainingPreflightError, match="Insufficient"): low.preflight()
    ready = QLoRATrainingJob(cfg, probe=lambda: HardwareStatus(True, "GPU", 6000, 6144))
    with pytest.raises(TrainingPreflightError, match="explicitly confirm"): ready.start(confirmed=False)


def test_latest_checkpoint(tmp_path):
    (tmp_path / "checkpoint-2").mkdir(); (tmp_path / "checkpoint-11").mkdir()
    assert QLoRATrainingJob.latest_checkpoint(tmp_path).name == "checkpoint-11"
