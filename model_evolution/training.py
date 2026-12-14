"""Controlled local QLoRA/SFT launch boundary.

This module validates and launches the repository's proven training script; it
does not reimplement Transformers/PEFT or load weights in the SAM process.
"""
from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


class TrainingPreflightError(RuntimeError):
    pass


@dataclass(frozen=True)
class QLoRAConfig:
    base_model: str
    config_path: Path
    max_steps: int
    estimated_vram_mb: int = 5800
    min_free_vram_mb: int = 5900

    @classmethod
    def load(cls, path: Path | str, *, max_steps: int | None = None) -> "QLoRAConfig":
        config_path = Path(path)
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        train = raw.get("training", {})
        config = cls(
            base_model=raw.get("base_model", ""), config_path=config_path,
            max_steps=max_steps if max_steps is not None else int(train.get("max_steps", 0)),
        )
        config.validate(raw)
        return config

    def validate(self, raw: dict) -> None:
        if self.base_model != "Qwen/Qwen2.5-7B-Instruct":
            raise TrainingPreflightError("Only Qwen/Qwen2.5-7B-Instruct is an approved training foundation.")
        quant = raw.get("quantization", {})
        train = raw.get("training", {})
        if not quant.get("load_in_4bit") or quant.get("bnb_4bit_quant_type") != "nf4" or not quant.get("bnb_4bit_use_double_quant"):
            raise TrainingPreflightError("The approved 6 GB profile requires 4-bit NF4 with double quantization.")
        if train.get("per_device_train_batch_size") != 1 or not train.get("gradient_checkpointing"):
            raise TrainingPreflightError("The approved 6 GB profile requires microbatch=1 and gradient checkpointing.")
        if not 1 <= self.max_steps <= 200:
            raise TrainingPreflightError("Pilot training must use 1–200 steps; larger runs require a new approved configuration.")


@dataclass(frozen=True)
class HardwareStatus:
    cuda_available: bool
    gpu_name: str | None
    free_vram_mb: int | None
    total_vram_mb: int | None
    details: str = ""


def inspect_hardware() -> HardwareStatus:
    """Read nvidia-smi without importing torch or allocating VRAM."""
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.free,memory.total", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.STDOUT, timeout=5,
        ).strip().splitlines()[0]
        name, free, total = [part.strip() for part in output.split(",")]
        return HardwareStatus(True, name, int(float(free)), int(float(total)))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
        return HardwareStatus(False, None, None, None, f"nvidia-smi unavailable: {exc}")


class QLoRATrainingJob:
    """One cancellable subprocess, intentionally not a second SAM scheduler."""
    def __init__(self, config: QLoRAConfig, *, python: str | None = None,
                 probe: Callable[[], HardwareStatus] = inspect_hardware) -> None:
        self.config, self.python, self.probe = config, python or sys.executable, probe
        self.process: subprocess.Popen[str] | None = None

    def preflight(self) -> HardwareStatus:
        status = self.probe()
        if not status.cuda_available:
            raise TrainingPreflightError(status.details or "CUDA GPU is unavailable.")
        if status.free_vram_mb is None or status.free_vram_mb < self.config.min_free_vram_mb:
            raise TrainingPreflightError(
                f"Insufficient free VRAM: {status.free_vram_mb or 0} MB; need {self.config.min_free_vram_mb} MB before starting a pilot."
            )
        return status

    def command(self, *, resume: bool = False) -> list[str]:
        script = Path(__file__).resolve().parents[1] / "experiments" / "language_model_finetuning" / "scripts" / "train_qlora.py"
        cmd = [self.python, str(script), "--config", str(self.config.config_path), "--max_steps", str(self.config.max_steps)]
        if resume:
            cmd.append("--resume")
        return cmd

    def start(self, *, confirmed: bool, resume: bool = False) -> subprocess.Popen[str]:
        if not confirmed:
            raise TrainingPreflightError("A human must explicitly confirm a training launch.")
        if self.process and self.process.poll() is None:
            raise TrainingPreflightError("This training job is already running.")
        self.preflight()
        self.process = subprocess.Popen(self.command(resume=resume), text=True)
        return self.process

    def cancel(self) -> bool:
        if not self.process or self.process.poll() is not None:
            return False
        self.process.terminate()
        return True

    @staticmethod
    def latest_checkpoint(directory: Path | str) -> Path | None:
        checkpoints = list(Path(directory).glob("checkpoint-*"))
        def step(path: Path) -> int:
            try: return int(path.name.rsplit("-", 1)[1])
            except ValueError: return -1
        return max(checkpoints, key=step, default=None)
