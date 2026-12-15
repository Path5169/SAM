"""Hardware, thermal, power, and local Ollama runtime telemetry collector."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any

import psutil


@dataclass
class SystemTelemetrySnapshot:
    timestamp: float = field(default_factory=time.time)
    cpu_percent: float = 0.0
    ram_total_mb: int = 0
    ram_used_mb: int = 0
    ram_percent: float = 0.0
    battery_percent: float | None = None
    power_plugged: bool | None = None
    gpu_available: bool = False
    gpu_name: str = "GPU unavailable"
    gpu_util_percent: int = 0
    gpu_temp_c: int | None = None
    vram_used_mb: int = 0
    vram_total_mb: int = 0
    vram_free_mb: int = 0
    ollama_available: bool = False
    ollama_models: list[str] = field(default_factory=list)
    ollama_loaded_models: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_ollama_health(base_url: str | None = None, timeout: float = 2.0) -> tuple[bool, list[str], list[str]]:
    """Check local Ollama HTTP API (/api/tags and /api/ps). Never raises."""
    raw = (base_url or os.environ.get("SAM_LLM_BASE_URL") or "http://127.0.0.1:11434").strip()
    root = raw.removesuffix("/v1").rstrip("/")
    tags: list[str] = []
    loaded: list[str] = []
    try:
        with urllib.request.urlopen(f"{root}/api/tags", timeout=timeout) as resp:
            data = json.load(resp)
            tags = [str(m.get("name")) for m in data.get("models", []) if isinstance(m, dict) and m.get("name")]
    except Exception:
        return False, [], []

    try:
        with urllib.request.urlopen(f"{root}/api/ps", timeout=timeout) as resp:
            data = json.load(resp)
            loaded = [str(m.get("name")) for m in data.get("models", []) if isinstance(m, dict) and m.get("name")]
    except Exception:
        pass
    return True, tags, loaded


def collect_hardware_telemetry(*, include_ollama: bool = True) -> SystemTelemetrySnapshot:
    """Collect CPU, RAM, battery/AC, NVIDIA GPU (VRAM + temp), and Ollama status."""
    snap = SystemTelemetrySnapshot()
    try:
        snap.cpu_percent = round(float(psutil.cpu_percent(interval=None)), 1)
        vm = psutil.virtual_memory()
        snap.ram_total_mb = int(vm.total // (1024 * 1024))
        snap.ram_used_mb = int(vm.used // (1024 * 1024))
        snap.ram_percent = round(float(vm.percent), 1)
    except Exception:
        pass

    try:
        bat = psutil.sensors_battery()
        if bat is not None:
            snap.battery_percent = round(float(bat.percent), 1)
            snap.power_plugged = bool(bat.power_plugged)
    except Exception:
        pass

    if shutil.which("nvidia-smi"):
        try:
            res = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu,name",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3.0,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if res.returncode == 0 and res.stdout.strip():
                parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
                if len(parts) >= 5:
                    snap.vram_used_mb = int(float(parts[0]))
                    snap.vram_total_mb = int(float(parts[1]))
                    snap.vram_free_mb = max(0, snap.vram_total_mb - snap.vram_used_mb)
                    snap.gpu_util_percent = int(float(parts[2])) if parts[2].replace(".", "", 1).isdigit() else 0
                    snap.gpu_temp_c = int(float(parts[3])) if parts[3].replace(".", "", 1).isdigit() else None
                    snap.gpu_name = parts[4]
                    snap.gpu_available = True
        except Exception:
            pass

    if include_ollama:
        ok, tags, loaded = check_ollama_health()
        snap.ollama_available = ok
        snap.ollama_models = tags
        snap.ollama_loaded_models = loaded
        if not ok:
            snap.warnings.append("ollama_unreachable")

    if snap.ram_percent >= 92.0:
        snap.warnings.append(f"high_ram:{snap.ram_percent}%")
    if snap.gpu_temp_c is not None and snap.gpu_temp_c >= 88:
        snap.warnings.append(f"high_gpu_temp:{snap.gpu_temp_c}C")
    if snap.battery_percent is not None and snap.power_plugged is False and snap.battery_percent <= 15.0:
        snap.warnings.append(f"low_battery:{snap.battery_percent}%")

    return snap
