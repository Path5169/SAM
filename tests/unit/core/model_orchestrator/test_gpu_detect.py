from __future__ import annotations

from model_orchestrator import gpu_detect
from model_orchestrator.models import GPUVendor


def test_no_gpu_detected_returns_empty_list(monkeypatch):
    monkeypatch.setattr(gpu_detect.shutil, "which", lambda _name: None)
    monkeypatch.setattr(gpu_detect.platform, "system", lambda: "Linux")
    monkeypatch.setattr(gpu_detect.platform, "machine", lambda: "x86_64")

    gpus = gpu_detect.detect_gpus()
    assert gpus == []


def test_nvidia_detected_and_parsed(monkeypatch):
    monkeypatch.setattr(gpu_detect.shutil, "which",
                         lambda name: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None)

    csv_line = "NVIDIA GeForce RTX 4070, 12288, 3200, 9088, 15, 55\n"

    def fake_run(cmd, timeout_s=3.0):
        assert cmd[0] == "nvidia-smi"
        return csv_line

    monkeypatch.setattr(gpu_detect, "_run", fake_run)

    gpus = gpu_detect.detect_gpus()
    assert len(gpus) == 1
    gpu = gpus[0]
    assert gpu.vendor == GPUVendor.NVIDIA
    assert gpu.name == "NVIDIA GeForce RTX 4070"
    assert gpu.vram_total_mb == 12288.0
    assert gpu.vram_free_mb == 9088.0
    assert gpu.is_unified_memory is False


def test_nvidia_present_but_unparseable_output_falls_through(monkeypatch):
    monkeypatch.setattr(gpu_detect.shutil, "which",
                         lambda name: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None)
    monkeypatch.setattr(gpu_detect, "_run", lambda cmd, timeout_s=3.0: "garbage, not, csv\n")
    monkeypatch.setattr(gpu_detect.platform, "system", lambda: "Linux")

    gpus = gpu_detect.detect_gpus()
    assert gpus == []


def test_apple_silicon_detected_when_no_nvidia_or_amd(monkeypatch):
    monkeypatch.setattr(gpu_detect.shutil, "which", lambda _name: None)
    monkeypatch.setattr(gpu_detect.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(gpu_detect.platform, "machine", lambda: "arm64")

    gpus = gpu_detect.detect_gpus(total_ram_mb=16384.0)
    assert len(gpus) == 1
    gpu = gpus[0]
    assert gpu.vendor == GPUVendor.APPLE
    assert gpu.is_unified_memory is True
    assert gpu.vram_total_mb == 16384.0
    # no discrete-VRAM claim on unified memory
    assert gpu.vram_free_mb is None


def test_intel_mac_is_not_misdetected_as_apple_silicon(monkeypatch):
    monkeypatch.setattr(gpu_detect.shutil, "which", lambda _name: None)
    monkeypatch.setattr(gpu_detect.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(gpu_detect.platform, "machine", lambda: "x86_64")

    gpus = gpu_detect.detect_gpus()
    assert gpus == []


def test_nvidia_takes_priority_over_apple_silicon_path(monkeypatch):
    # Defensive: NVIDIA branch found something, Apple Silicon detection
    # must not even be consulted.
    monkeypatch.setattr(gpu_detect.shutil, "which",
                         lambda name: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None)
    monkeypatch.setattr(gpu_detect, "_run",
                         lambda cmd, timeout_s=3.0: "Fake GPU, 8000, 1000, 7000, 5, 40\n")

    def _boom():
        raise AssertionError("apple silicon detection should not run when NVIDIA GPU found")

    monkeypatch.setattr(gpu_detect, "_detect_apple_silicon", _boom)

    gpus = gpu_detect.detect_gpus()
    assert len(gpus) == 1
    assert gpus[0].vendor == GPUVendor.NVIDIA


def test_detector_exception_degrades_to_empty_not_raise(monkeypatch):
    def _boom():
        raise RuntimeError("simulated detector crash")

    monkeypatch.setattr(gpu_detect, "_detect_nvidia", _boom)
    monkeypatch.setattr(gpu_detect, "_detect_amd", lambda: [])
    monkeypatch.setattr(gpu_detect.platform, "system", lambda: "Linux")

    gpus = gpu_detect.detect_gpus()
    assert gpus == []
