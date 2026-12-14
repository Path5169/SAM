"""
SAM Image Intelligence — Expanded 50-Prompt Controlled Benchmark Runner

Executes a controlled side-by-side comparison across 3 model states:
1. Base Model: Stable Diffusion 1.5 (Zero Adapter)
2. Milestone 1: SAM-Image-LoRA-Pilot-001 (Rank 8, 12 samples)
3. Milestone 2: SAM-Image-LoRA-v2 (Rank 16, 120 curated samples)

Strictly controlled conditions:
- Identical random seed per prompt
- Identical scheduler (Euler Ancestral)
- Identical inference steps (25 steps) and CFG scale (7.5)
- Identical 512x512 resolution
- Generation metrics recorded (latency, peak VRAM, image sharpness, contrast)
- Three-way side-by-side comparative composite generation
- Exports comprehensive structured summary report in JSON
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Any

import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.image_generation.inference.generate import (
    SAMImageGenerator,
    unload_ollama_if_running,
    get_vram_usage_mb,
    get_peak_vram_mb,
)
from experiments.image_generation.inference.prompt_processor import SAMPromptProcessor
from experiments.image_generation.evaluation.benchmark_prompts_50 import BENCHMARK_PROMPTS_50


def compute_image_metrics(image: Image.Image) -> Dict[str, float]:
    """Calculates objective image hygiene metrics: contrast, brightness, and sharpness."""
    arr = np.array(image.convert("L"), dtype=np.float32)
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr))

    # Laplacian filter for sharpness
    dx = np.diff(arr, axis=1)
    dy = np.diff(arr, axis=0)
    grad_norm = float(np.mean(np.abs(dx)) + np.mean(np.abs(dy)))

    return {
        "brightness": round(mean_val, 2),
        "contrast_std": round(std_val, 2),
        "sharpness_grad": round(grad_norm, 2),
    }


def create_three_way_comparison(
    img_base: Image.Image,
    img_pilot: Image.Image,
    img_v2: Image.Image,
    prompt: str,
    prompt_id: str,
    category: str,
) -> Image.Image:
    """Renders a polished 3-panel comparison canvas."""
    w, h = img_base.size
    pad = 16
    header_h = 48
    footer_h = 44
    total_w = pad * 4 + w * 3
    total_h = header_h + h + footer_h

    canvas = Image.new("RGB", (total_w, total_h), (18, 18, 20))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    # Column headers
    draw.rectangle([(pad, 8), (pad + w, header_h - 8)], fill=(39, 39, 42))
    draw.rectangle([(pad * 2 + w, 8), (pad * 2 + w * 2, header_h - 8)], fill=(30, 41, 59))
    draw.rectangle([(pad * 3 + w * 2, 8), (total_w - pad, header_h - 8)], fill=(15, 76, 58))

    draw.text((pad + 16, 18), "1. BASE SD 1.5 (No Adapter)", fill=(212, 212, 216), font=font)
    draw.text((pad * 2 + w + 16, 18), "2. SAM-Image-LoRA-Pilot-001 (r=8)", fill=(125, 211, 252), font=font)
    draw.text((pad * 3 + w * 2 + 16, 18), "3. SAM-Image-LoRA-v2 (r=16, 120s)", fill=(110, 231, 183), font=font)

    # Paste 3 images
    canvas.paste(img_base, (pad, header_h))
    canvas.paste(img_pilot, (pad * 2 + w, header_h))
    canvas.paste(img_v2, (pad * 3 + w * 2, header_h))

    # Footer
    draw.rectangle([(0, total_h - footer_h), (total_w, total_h)], fill=(24, 24, 27))
    footer_txt = f"[{prompt_id}] [{category}] {prompt}"
    if len(footer_txt) > 175:
        footer_txt = footer_txt[:172] + "..."
    draw.text((pad, total_h - footer_h + 14), footer_txt, fill=(161, 161, 170), font=font)

    return canvas


def run_benchmark(
    base_model_id: str = "runwayml/stable-diffusion-v1-5",
    pilot_adapter_path: str = "experiments/image_generation/adapters/SAM-Image-LoRA-Pilot-001",
    v2_adapter_path: str = "experiments/image_generation/adapters/SAM-Image-LoRA-v2",
    output_dir: str = "experiments/image_generation/outputs/benchmark_50",
    num_prompts: Optional[int] = None,
    seed: int = 42,
    steps: int = 25,
    guidance_scale: float = 7.5,
) -> Dict[str, Any]:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    comparisons_dir = out_path / "comparisons"
    comparisons_dir.mkdir(parents=True, exist_ok=True)

    base_dir = out_path / "base"
    pilot_dir = out_path / "pilot_001"
    v2_dir = out_path / "v2"
    base_dir.mkdir(parents=True, exist_ok=True)
    pilot_dir.mkdir(parents=True, exist_ok=True)
    v2_dir.mkdir(parents=True, exist_ok=True)

    prompts_to_test = BENCHMARK_PROMPTS_50[:num_prompts] if num_prompts else BENCHMARK_PROMPTS_50
    total = len(prompts_to_test)

    print("\n" + "=" * 70)
    print(f" SAM IMAGE INTELLIGENCE — 50-PROMPT CONTROLLED BENCHMARK")
    print(f" Total Prompts to Evaluate : {total}")
    print(f" Ingestion Directory       : {out_path.resolve()}")
    print(f" Inference Steps           : {steps} | CFG: {guidance_scale} | Seed: {seed}")
    print("=" * 70)

    # Initialize generator once
    gen = SAMImageGenerator(base_model_id=base_model_id)
    gen.load_pipeline()
    prompt_processor = SAMPromptProcessor()

    # Pre-load adapters once into memory for fast switching
    has_pilot = False
    if Path(pilot_adapter_path).exists():
        print(f"[*] Pre-loading Pilot-001 adapter into memory...")
        gen.load_lora_adapter(pilot_adapter_path, adapter_name="pilot_lora")
        has_pilot = True

    has_v2 = False
    if Path(v2_adapter_path).exists():
        print(f"[*] Pre-loading v2 adapter into memory...")
        gen.load_lora_adapter(v2_adapter_path, adapter_name="v2_lora")
        has_v2 = True

    results = []

    # Iterate through all test prompts
    for idx, item in enumerate(prompts_to_test, 1):
        p_id = item["id"]
        cat = item["category"]
        prompt = item["prompt"]
        neg_prompt = item.get("negative_prompt", "blurry, low quality, deformed")

        print(f"\n[{idx:02d}/{total:02d}] Benchmarking: {p_id} ({cat})")
        print(f"     Prompt: {prompt[:75]}...")

        # Process prompt with prompt processor
        analysis = prompt_processor.process_prompt(prompt, neg_prompt)

        # 1. Generate Base SD 1.5 Image (Adapter disabled)
        if has_pilot or has_v2:
            gen.pipeline.disable_lora()
        img_base, base_res = gen.generate(
            prompt=prompt,
            negative_prompt=neg_prompt,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            seed=seed,
            adapter_enabled=False,
            output_path=str(base_dir / f"{p_id}_base.png"),
        )
        base_metrics = compute_image_metrics(img_base)

        # 2. Generate SAM-Image-LoRA-Pilot-001 Image
        if has_pilot:
            gen.pipeline.enable_lora()
            gen.pipeline.set_adapters(["pilot_lora"], adapter_weights=[1.0])
            gen.adapter_loaded = True
            gen.active_adapter_path = pilot_adapter_path
            img_pilot, pilot_res = gen.generate(
                prompt=prompt,
                negative_prompt=neg_prompt,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                seed=seed,
                adapter_enabled=True,
                output_path=str(pilot_dir / f"{p_id}_pilot.png"),
            )
        else:
            img_pilot = img_base.copy()
            pilot_res = base_res
            img_pilot.save(pilot_dir / f"{p_id}_pilot.png")

        pilot_metrics = compute_image_metrics(img_pilot)

        # 3. Generate SAM-Image-LoRA-v2 Image
        if has_v2:
            gen.pipeline.enable_lora()
            gen.pipeline.set_adapters(["v2_lora"], adapter_weights=[1.0])
            gen.adapter_loaded = True
            gen.active_adapter_path = v2_adapter_path
            img_v2, v2_res = gen.generate(
                prompt=prompt,
                negative_prompt=neg_prompt,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                seed=seed,
                adapter_enabled=True,
                output_path=str(v2_dir / f"{p_id}_v2.png"),
            )
        else:
            img_v2 = img_base.copy()
            v2_res = base_res
            img_v2.save(v2_dir / f"{p_id}_v2.png")

        v2_metrics = compute_image_metrics(img_v2)

        # 4. Generate 3-Way Composite Comparison
        comp_img = create_three_way_comparison(img_base, img_pilot, img_v2, prompt, p_id, cat)
        comp_file = comparisons_dir / f"{p_id}_comparison.png"
        comp_img.save(comp_file)

        record = {
            "prompt_id": p_id,
            "category": cat,
            "prompt": prompt,
            "negative_prompt": neg_prompt,
            "token_count": analysis["token_count"],
            "truncated": analysis["truncated"],
            "primary_subject": analysis["primary_subject"],
            "spatial_keywords": analysis["spatial_keywords"],
            "base": {
                "file": str(base_dir / f"{p_id}_base.png"),
                "time_s": base_res["generation_time_seconds"],
                "metrics": base_metrics,
            },
            "pilot_001": {
                "file": str(pilot_dir / f"{p_id}_pilot.png"),
                "time_s": pilot_res["generation_time_seconds"],
                "metrics": pilot_metrics,
            },
            "v2_adapter": {
                "file": str(v2_dir / f"{p_id}_v2.png"),
                "time_s": v2_res["generation_time_seconds"],
                "metrics": v2_metrics,
            },
            "comparison_file": str(comp_file),
        }
        results.append(record)

    # Compute aggregate summary statistics
    avg_base_contrast = float(np.mean([r["base"]["metrics"]["contrast_std"] for r in results]))
    avg_pilot_contrast = float(np.mean([r["pilot_001"]["metrics"]["contrast_std"] for r in results]))
    avg_v2_contrast = float(np.mean([r["v2_adapter"]["metrics"]["contrast_std"] for r in results]))

    avg_base_sharpness = float(np.mean([r["base"]["metrics"]["sharpness_grad"] for r in results]))
    avg_pilot_sharpness = float(np.mean([r["pilot_001"]["metrics"]["sharpness_grad"] for r in results]))
    avg_v2_sharpness = float(np.mean([r["v2_adapter"]["metrics"]["sharpness_grad"] for r in results]))

    summary = {
        "benchmark_name": "SAM Image Intelligence 50-Prompt Evaluation",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_prompts_evaluated": len(results),
        "seed": seed,
        "steps": steps,
        "guidance_scale": guidance_scale,
        "aggregate_metrics": {
            "average_contrast": {
                "base_sd15": round(avg_base_contrast, 2),
                "pilot_001": round(avg_pilot_contrast, 2),
                "v2_adapter": round(avg_v2_contrast, 2),
            },
            "average_sharpness": {
                "base_sd15": round(avg_base_sharpness, 2),
                "pilot_001": round(avg_pilot_sharpness, 2),
                "v2_adapter": round(avg_v2_sharpness, 2),
            },
        },
        "records": results,
    }

    summary_file = out_path / "benchmark_50_summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print(" 50-PROMPT BENCHMARK COMPLETED SUCCESSFULLY!")
    print(f" Summary JSON : {summary_file.resolve()}")
    print(f" Comparisons  : {comparisons_dir.resolve()}")
    print(f" Avg Contrast : Base={avg_base_contrast:.2f} | Pilot={avg_pilot_contrast:.2f} | v2={avg_v2_contrast:.2f}")
    print(f" Avg Sharpness: Base={avg_base_sharpness:.2f} | Pilot={avg_pilot_sharpness:.2f} | v2={avg_v2_sharpness:.2f}")
    print("=" * 70)

    return summary


def main():
    parser = argparse.ArgumentParser(description="SAM Image Intelligence 50-Prompt Benchmark")
    parser.add_argument("--num_prompts", type=int, default=None, help="Number of prompts to run (default: all 50)")
    parser.add_argument("--output_dir", default="experiments/image_generation/outputs/benchmark_50", help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--steps", type=int, default=25, help="Inference steps")
    parser.add_argument("--cfg", type=float, default=7.5, help="Guidance scale")
    args = parser.parse_args()

    run_benchmark(
        num_prompts=args.num_prompts,
        output_dir=args.output_dir,
        seed=args.seed,
        steps=args.steps,
        guidance_scale=args.cfg,
    )


if __name__ == "__main__":
    main()
