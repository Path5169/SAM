"""
Model Switching Verification Script
Tests bi-directional switching between SD 1.5 (+ LoRA) and FLUX.1 [schnell]
Validates VRAM reclamation, absence of CUDA OOM, and memory leak prevention.
"""

import os
import sys
import time
import json
import gc
from pathlib import Path
import torch

# Add repository root to pythonpath
REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.image_generation.inference.generate import SAMImageGenerator
from experiments.image_generation.inference.flux_generator import SAMFluxEngine

OUTPUT_DIR = REPO_ROOT / "experiments" / "image_generation" / "outputs" / "switching_test"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_FILE = REPO_ROOT / "experiments" / "image_generation" / "reports" / "MODEL_SWITCHING_TESTS.json"
REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)


def get_vram_stats():
    if not torch.cuda.is_available():
        return {"allocated_mb": 0.0, "reserved_mb": 0.0, "max_allocated_mb": 0.0}
    return {
        "allocated_mb": round(torch.cuda.memory_allocated() / (1024**2), 2),
        "reserved_mb": round(torch.cuda.memory_reserved() / (1024**2), 2),
        "max_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
    }


def main():
    print("=" * 70)
    print(" SAM IMAGE INTELLIGENCE: ARCHITECTURE SWITCHING VERIFICATION")
    print(" Hardware: RTX 4050 Laptop GPU (6GB VRAM) | 24GB System RAM")
    print("=" * 70)

    results = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hardware": {
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
            "total_vram_mb": round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 1) if torch.cuda.is_available() else 0,
        },
        "stages": [],
        "verdict": "PENDING"
    }

    # Initial baseline
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base_vram = get_vram_stats()
    print(f"\n[Baseline] Initial VRAM Allocated: {base_vram['allocated_mb']} MB | Reserved: {base_vram['reserved_mb']} MB")
    results["baseline_vram"] = base_vram

    # STAGE 1: Load SD 1.5 + LoRA and Generate
    print("\n--- STAGE 1: SD 1.5 + LoRA Generation (512x512, 10 steps) ---")
    t0 = time.perf_counter()
    sd_gen = SAMImageGenerator()
    sd_gen.load_pipeline()
    pilot_adapter = REPO_ROOT / "experiments" / "image_generation" / "adapters" / "SAM-Image-LoRA-Pilot-001"
    if pilot_adapter.exists():
        sd_gen.load_lora_adapter(str(pilot_adapter))

    sd_img, sd_meta = sd_gen.generate(
        prompt="a glowing obsidian obelisk in an ancient sandstorm, cinematic lighting, 8k",
        num_inference_steps=10,
        width=512,
        height=512,
        seed=42,
        adapter_enabled=True,
        adapter_scale=0.8,
        output_path=str(OUTPUT_DIR / "stage1_sd15.png"),
    )
    s1_time = time.perf_counter() - t0
    s1_vram = get_vram_stats()
    print(f"[Stage 1 Done] Time: {s1_time:.2f}s | Peak VRAM: {s1_vram['max_allocated_mb']} MB")
    results["stages"].append({
        "stage": "1_sd15_lora_generation",
        "model": "Stable Diffusion 1.5 + LoRA Pilot",
        "duration_sec": round(s1_time, 2),
        "vram_stats": s1_vram,
        "success": True,
    })

    # STAGE 2: Unload SD 1.5 and Verify Memory Reclaim
    print("\n--- STAGE 2: Unloading SD 1.5 ---")
    sd_gen.unload_pipeline()
    del sd_gen
    gc.collect()
    torch.cuda.empty_cache()
    s2_vram = get_vram_stats()
    print(f"[Stage 2 Done] Post-Unload VRAM Allocated: {s2_vram['allocated_mb']} MB | Reserved: {s2_vram['reserved_mb']} MB")
    results["stages"].append({
        "stage": "2_unload_sd15",
        "vram_stats": s2_vram,
        "vram_reclaimed_mb": round(s1_vram["allocated_mb"] - s2_vram["allocated_mb"], 2),
        "success": s2_vram["allocated_mb"] < 100.0,
    })

    # STAGE 3: Load FLUX.1 [schnell] and Generate
    print("\n--- STAGE 3: FLUX.1 [schnell] Generation (768x768, 4 steps) ---")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    flux_engine = SAMFluxEngine(use_prompt_director=False)
    flux_img, flux_meta = flux_engine.generate(
        prompt="a glowing obsidian obelisk in an ancient sandstorm, cinematic lighting, 8k",
        steps=4,
        guidance_scale=0.0,
        width=768,
        height=768,
        seed=42,
        expand_prompt=False,
    )
    flux_img.save(str(OUTPUT_DIR / "stage3_flux.png"))
    s3_time = time.perf_counter() - t0
    s3_vram = get_vram_stats()
    print(f"[Stage 3 Done] Time: {s3_time:.2f}s | Peak VRAM: {s3_vram['max_allocated_mb']} MB")
    results["stages"].append({
        "stage": "3_flux_schnell_generation",
        "model": "FLUX.1 [schnell] (12B Flow Transformer)",
        "duration_sec": round(s3_time, 2),
        "vram_stats": s3_vram,
        "success": True,
    })

    # STAGE 4: Unload FLUX.1 [schnell] and Verify Memory Reclaim
    print("\n--- STAGE 4: Unloading FLUX.1 [schnell] ---")
    flux_engine.unload_pipeline()
    del flux_engine
    gc.collect()
    torch.cuda.empty_cache()
    s4_vram = get_vram_stats()
    print(f"[Stage 4 Done] Post-Unload VRAM Allocated: {s4_vram['allocated_mb']} MB | Reserved: {s4_vram['reserved_mb']} MB")
    results["stages"].append({
        "stage": "4_unload_flux",
        "vram_stats": s4_vram,
        "vram_reclaimed_mb": round(s3_vram["allocated_mb"] - s4_vram["allocated_mb"], 2),
        "success": s4_vram["allocated_mb"] < 100.0,
    })

    # STAGE 5: Reload SD 1.5 and Generate to Prove Zero CUDA Degradation
    print("\n--- STAGE 5: Reloading SD 1.5 and Generating (Proof of Clean Context) ---")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    sd_gen_reload = SAMImageGenerator()
    sd_gen_reload.load_pipeline()
    sd_img2, sd_meta2 = sd_gen_reload.generate(
        prompt="a futuristic hovercraft gliding over neon-lit wet asphalt, cyberpunk, 8k",
        num_inference_steps=10,
        width=512,
        height=512,
        seed=99,
        adapter_enabled=False,
        output_path=str(OUTPUT_DIR / "stage5_sd15_reloaded.png"),
    )
    s5_time = time.perf_counter() - t0
    s5_vram = get_vram_stats()
    print(f"[Stage 5 Done] Time: {s5_time:.2f}s | Peak VRAM: {s5_vram['max_allocated_mb']} MB")
    results["stages"].append({
        "stage": "5_sd15_reload_generation",
        "model": "Stable Diffusion 1.5 Reloaded",
        "duration_sec": round(s5_time, 2),
        "vram_stats": s5_vram,
        "success": True,
    })

    # Final cleanup
    sd_gen_reload.unload_pipeline()
    del sd_gen_reload
    gc.collect()
    torch.cuda.empty_cache()
    final_vram = get_vram_stats()
    print(f"\n[Final State] VRAM Allocated: {final_vram['allocated_mb']} MB | Reserved: {final_vram['reserved_mb']} MB")
    results["final_vram"] = final_vram

    all_stages_ok = all(st.get("success", False) for st in results["stages"])
    results["verdict"] = "VERIFIED" if all_stages_ok else "FAILED"
    print(f"\n>>> ARCHITECTURE SWITCHING VERDICT: {results['verdict']} <<<")

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[+] Saved report to: {REPORT_FILE.resolve()}")


if __name__ == "__main__":
    main()
