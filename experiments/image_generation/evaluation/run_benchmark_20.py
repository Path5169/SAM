"""
SAM Image Intelligence — 20-Prompt Benchmark Runner

Runs controlled side-by-side comparisons across 10 visual domains:
Base Stable Diffusion 1.5 vs. SAM LoRA Adapter (Pilot-001)
Measures inference speed, peak VRAM, RAM, and records all artifacts.
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.image_generation.inference.generate import SAMImageGenerator, unload_ollama_if_running
from experiments.image_generation.evaluation.benchmark_prompts import BENCHMARK_PROMPTS


def run_benchmark(
    adapter_path: str = "experiments/image_generation/adapters/SAM-Image-LoRA-Pilot-001",
    base_model_id: str = "runwayml/stable-diffusion-v1-5",
    output_dir: str = "experiments/image_generation/outputs/benchmark",
    max_prompts: int = 20,
    adapter_scale: float = 0.8,
):
    out_p = Path(output_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(" SAM IMAGE INTELLIGENCE — 20-PROMPT CONTROLLED BENCHMARK")
    print(f" Output Directory: {out_p.resolve()}")
    print(f" Adapter:          {adapter_path}")
    print(f" Adapter Scale:    {adapter_scale}")
    print(f" Max Prompts:      {max_prompts}")
    print("=" * 70)

    unload_ollama_if_running()

    # Initialize generator
    generator = SAMImageGenerator(base_model_id=base_model_id)
    generator.load_pipeline()
    generator.load_lora_adapter(adapter_path)

    prompts_to_run = BENCHMARK_PROMPTS[:max_prompts]
    results = []
    total_start = time.time()

    for idx, item in enumerate(prompts_to_run, 1):
        item_id = item["id"]
        category = item["category"]
        prompt = item["prompt"]
        neg_prompt = item["negative_prompt"]
        seed = item["seed"]
        steps = item["steps"]
        cfg = item["cfg"]
        w = item["width"]
        h = item["height"]
        scale = item.get("adapter_scale", adapter_scale)

        print(f"\n[{idx}/{len(prompts_to_run)}] Running Benchmark #{item_id} [{category}]")
        print(f"    Prompt: '{prompt[:75]}...'")
        print(f"    Seed: {seed} | Steps: {steps} | CFG: {cfg} | Scale: {scale}")

        item_start = time.time()
        base_img, adapter_img, grid_img, base_meta, adapter_meta = generator.generate_comparison(
            prompt=prompt,
            negative_prompt=neg_prompt,
            num_inference_steps=steps,
            guidance_scale=cfg,
            width=w,
            height=h,
            seed=seed,
            adapter_scale=scale,
            output_dir=str(out_p),
            filename_prefix=item_id,
        )
        item_time = time.time() - item_start

        entry = {
            "id": item_id,
            "category": category,
            "prompt": prompt,
            "negative_prompt": neg_prompt,
            "seed": seed,
            "steps": steps,
            "cfg": cfg,
            "width": w,
            "height": h,
            "adapter_scale": scale,
            "base_time_s": base_meta["generation_time_seconds"],
            "adapter_time_s": adapter_meta["generation_time_seconds"],
            "base_peak_vram_mb": base_meta["peak_vram_mb"],
            "adapter_peak_vram_mb": adapter_meta["peak_vram_mb"],
            "total_benchmark_time_s": round(item_time, 2),
            "files": {
                "base_image": f"{item_id}_base.png",
                "adapter_image": f"{item_id}_adapter.png",
                "comparison_grid": f"{item_id}_side_by_side.png",
                "comparison_json": f"{item_id}_comparison.json",
            }
        }
        results.append(entry)
        print(f"[✓] Benchmark #{item_id} completed in {item_time:.2f}s (Base: {base_meta['generation_time_seconds']}s, LoRA: {adapter_meta['generation_time_seconds']}s)")

    total_duration = time.time() - total_start

    # Compute aggregate stats
    avg_base_time = sum(r["base_time_s"] for r in results) / len(results) if results else 0
    avg_adapter_time = sum(r["adapter_time_s"] for r in results) / len(results) if results else 0
    max_peak_vram = max(max(r["base_peak_vram_mb"], r["adapter_peak_vram_mb"]) for r in results) if results else 0

    summary = {
        "benchmark_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_prompts": len(results),
        "total_duration_seconds": round(total_duration, 2),
        "avg_base_time_seconds": round(avg_base_time, 2),
        "avg_adapter_time_seconds": round(avg_adapter_time, 2),
        "max_peak_vram_mb": round(max_peak_vram, 1),
        "base_model": base_model_id,
        "adapter_model": adapter_path,
        "results": results,
    }

    summary_file = out_p / "benchmark_summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print(" BENCHMARK COMPLETE!")
    print(f" Total Prompts Run:    {len(results)}")
    print(f" Total Elapsed Time:   {total_duration:.2f}s ({total_duration/60:.2f} min)")
    print(f" Avg Base Gen Time:    {avg_base_time:.2f}s")
    print(f" Avg LoRA Gen Time:    {avg_adapter_time:.2f}s")
    print(f" Max Peak VRAM:        {max_peak_vram:.1f} MB")
    print(f" Summary saved to:     {summary_file.resolve()}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Run 20-Prompt Benchmark Suite")
    parser.add_argument("--adapter", default="experiments/image_generation/adapters/SAM-Image-LoRA-Pilot-001", help="Adapter directory")
    parser.add_argument("--output_dir", default="experiments/image_generation/outputs/benchmark", help="Output directory")
    parser.add_argument("--max_prompts", type=int, default=20, help="Max prompts to run (1-20)")
    parser.add_argument("--scale", type=float, default=0.8, help="Adapter scale")
    args = parser.parse_args()

    run_benchmark(
        adapter_path=args.adapter,
        output_dir=args.output_dir,
        max_prompts=args.max_prompts,
        adapter_scale=args.scale,
    )


if __name__ == "__main__":
    main()
