"""scripts/profile_deepseek_memory.py

Profile DeepSeek Coder V2 memory distribution:
Distinguishes model file size, system RAM usage, GPU-resident memory (VRAM),
and actual GPU offloading percentage using Ollama /api/ps and nvidia-smi.
"""
from __future__ import annotations

import json
import subprocess
import time
import urllib.request
import psutil

def main():
    import sys
    sys.stdout.reconfigure(line_buffering=True)
    print("=== PROFILING DEEPSEEK CODER V2 MEMORY ===")

    # 1. Baseline nvidia-smi
    smi_before = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total,memory.free,name", "--format=csv,noheader,nounits"],
        capture_output=True, text=True
    ).stdout.strip().split(",")
    vram_used_before = int(smi_before[0].strip())
    vram_total = int(smi_before[1].strip())
    gpu_name = smi_before[3].strip() if len(smi_before) > 3 else "NVIDIA GPU"
    ram_before = psutil.virtual_memory().used / (1024 * 1024)

    print(f"Hardware: {gpu_name} (Total VRAM: {vram_total} MB)")
    print(f"Baseline VRAM Used: {vram_used_before} MB")
    print(f"Baseline System RAM Used: {ram_before:.1f} MB")

    # 2. Trigger load of deepseek-coder-v2:latest
    print("\nSending inference request to Ollama for deepseek-coder-v2:latest...")
    payload = {
        "model": "deepseek-coder-v2:latest",
        "messages": [{"role": "user", "content": "print('hello')"}],
        "stream": False,
        "keep_alive": 300
    }
    req = urllib.request.Request(
        "http://localhost:11434/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        resp_data = json.loads(resp.read().decode("utf-8"))
    duration = time.perf_counter() - t0
    print(f"Inference completed in {duration:.2f}s")

    # 3. Query Ollama /api/ps while model is loaded
    ps_req = urllib.request.Request("http://localhost:11434/api/ps")
    with urllib.request.urlopen(ps_req, timeout=10) as resp:
        ps_data = json.loads(resp.read().decode("utf-8"))

    smi_after = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True
    ).stdout.strip().split(",")
    vram_used_after = int(smi_after[0].strip())
    ram_after = psutil.virtual_memory().used / (1024 * 1024)

    print("\n=== OLLAMA /api/ps RUNTIME METRICS ===")
    models = ps_data.get("models", [])
    model_info = {}
    if models:
        m = next((mod for mod in models if "deepseek" in mod.get("name", "")), models[0])
        size_bytes = m.get("size", 0)
        size_vram_bytes = m.get("size_vram", 0)
        size_mb = size_bytes / (1024 * 1024)
        size_vram_mb = size_vram_bytes / (1024 * 1024)
        size_ram_mb = size_mb - size_vram_mb
        offload_pct = (size_vram_bytes / size_bytes * 100) if size_bytes > 0 else 0

        model_info = {
            "name": m.get("name"),
            "total_size_mb": round(size_mb, 1),
            "vram_size_mb": round(size_vram_mb, 1),
            "ram_size_mb": round(size_ram_mb, 1),
            "gpu_offload_percentage": round(offload_pct, 1),
            "context_length": m.get("details", {}).get("context_length"),
            "parameter_size": m.get("details", {}).get("parameter_size"),
            "quantization": m.get("details", {}).get("quantization_level"),
        }
        print(f"Model: {model_info['name']}")
        print(f"Parameter Size: {model_info['parameter_size']}, Quantization: {model_info['quantization']}")
        print(f"Total Model Memory footprint: {model_info['total_size_mb']} MB")
        print(f"  - In GPU VRAM: {model_info['vram_size_mb']} MB ({model_info['gpu_offload_percentage']}%)")
        print(f"  - In System RAM: {model_info['ram_size_mb']} MB ({100 - model_info['gpu_offload_percentage']:.1f}%)")
    else:
        print("No active model found in /api/ps")

    print("\n=== LIVE HARDWARE TELEMETRY ===")
    print(f"Live NVIDIA VRAM used: {vram_used_after} MB (delta: +{vram_used_after - vram_used_before} MB)")
    print(f"Live System RAM used: {ram_after:.1f} MB (delta: +{ram_after - ram_before:.1f} MB)")

    # 4. Unload model
    unload_payload = {
        "model": "deepseek-coder-v2:latest",
        "messages": [],
        "stream": False,
        "keep_alive": 0
    }
    unload_req = urllib.request.Request(
        "http://localhost:11434/api/chat",
        data=json.dumps(unload_payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(unload_req, timeout=10) as resp:
        resp.read()
    print("\nModel unloaded via keep_alive: 0")

    result = {
        "model": "deepseek-coder-v2:latest",
        "file_size_on_disk_gb": 8.9,
        "ollama_runtime": model_info,
        "hardware_telemetry": {
            "vram_total_mb": vram_total,
            "vram_baseline_mb": vram_used_before,
            "vram_loaded_mb": vram_used_after,
            "vram_delta_mb": vram_used_after - vram_used_before,
            "system_ram_baseline_mb": round(ram_before, 1),
            "system_ram_loaded_mb": round(ram_after, 1),
            "system_ram_delta_mb": round(ram_after - ram_before, 1),
        }
    }
    with open("reports/deepseek_memory_profile.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print("Profile saved to reports/deepseek_memory_profile.json")

if __name__ == "__main__":
    main()
