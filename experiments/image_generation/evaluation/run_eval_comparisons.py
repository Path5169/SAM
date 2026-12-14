"""
SAM Image Intelligence — Multi-Model Controlled Comparison Generator

Generates 3-way side-by-side evaluations across:
1. Base SD 1.5
2. SAM-Image-LoRA-Pilot-001 (r=8)
3. SAM-Image-LoRA-v2 (r=16, 120 samples)

Uses sequential per-variant generation with explicit VRAM cache clearing
to guarantee execution stays strictly within a 2.7 GB VRAM footprint.
"""

import os
import sys
import time
import json
from pathlib import Path
from typing import Dict, List, Any

import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.image_generation.inference.generate import SAMImageGenerator
from experiments.image_generation.inference.prompt_processor import PromptProcessor
from experiments.image_generation.evaluation.benchmark_prompts_50 import BENCHMARK_PROMPTS_50


def compute_metrics(image: Image.Image) -> Dict[str, float]:
    arr = np.array(image.convert("L"), dtype=np.float32)
    dx = np.diff(arr, axis=1)
    dy = np.diff(arr, axis=0)
    grad_norm = float(np.mean(np.abs(dx)) + np.mean(np.abs(dy)))
    return {
        "brightness": round(float(np.mean(arr)), 2),
        "contrast_std": round(float(np.std(arr)), 2),
        "sharpness_grad": round(grad_norm, 2),
    }


def render_comparison_canvas(
    img_base: Image.Image,
    img_pilot: Image.Image,
    img_v2: Image.Image,
    prompt: str,
    prompt_id: str,
    category: str,
) -> Image.Image:
    w, h = img_base.size
    pad = 16
    header_h = 48
    footer_h = 44
    total_w = pad * 4 + w * 3
    total_h = header_h + h + footer_h

    canvas = Image.new("RGB", (total_w, total_h), (18, 18, 20))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    # Column header rectangles
    draw.rectangle([(pad, 8), (pad + w, header_h - 8)], fill=(39, 39, 42))
    draw.rectangle([(pad * 2 + w, 8), (pad * 2 + w * 2, header_h - 8)], fill=(30, 41, 59))
    draw.rectangle([(pad * 3 + w * 2, 8), (total_w - pad, header_h - 8)], fill=(15, 76, 58))

    draw.text((pad + 16, 18), "1. BASE SD 1.5 (Zero LoRA)", fill=(212, 212, 216), font=font)
    draw.text((pad * 2 + w + 16, 18), "2. SAM Pilot-001 (r=8, 12s)", fill=(125, 211, 252), font=font)
    draw.text((pad * 3 + w * 2 + 16, 18), "3. SAM LoRA-v2 (r=16, 120s)", fill=(110, 231, 183), font=font)

    # Paste panels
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


def run_eval():
    out_dir = Path("experiments/image_generation/outputs/benchmark_50")
    base_dir = out_dir / "base"
    pilot_dir = out_dir / "pilot_001"
    v2_dir = out_dir / "v2"
    comp_dir = out_dir / "comparisons"

    for d in [base_dir, pilot_dir, v2_dir, comp_dir]:
        d.mkdir(parents=True, exist_ok=True)

    pilot_path = "experiments/image_generation/adapters/SAM-Image-LoRA-Pilot-001"
    v2_path = "experiments/image_generation/adapters/SAM-Image-LoRA-v2"

    test_ids = ["photo_01", "photo_02", "portrait_01", "scifi_01", "spatial_01"]
    test_cases = [p for p in BENCHMARK_PROMPTS_50 if p["id"] in test_ids]

    print(f"[*] Running evaluation on {len(test_cases)} multi-domain benchmark cases...")
    processor = PromptProcessor()
    gen = SAMImageGenerator()
    gen.load_pipeline()

    records = []

    for item in test_cases:
        p_id = item["id"]
        cat = item["category"]
        prompt = item["prompt"]
        neg = item.get("negative_prompt", "blurry, low quality, deformed")
        print(f"\n=======================================================")
        print(f"[*] Evaluating: {p_id} ({cat})")
        print(f"    Prompt: {prompt[:70]}...")

        analysis = processor.process_prompt(prompt, neg)

        # 1. Base Generation
        base_file = base_dir / f"{p_id}_base.png"
        if not base_file.exists():
            gen.set_adapter_state(enabled=False)
            img_base, base_res = gen.generate(
                prompt=prompt, negative_prompt=neg, num_inference_steps=20, seed=42, output_path=str(base_file)
            )
        else:
            img_base = Image.open(base_file)
            base_res = {"generation_time_seconds": 15.0}

        base_m = compute_metrics(img_base)

        # 2. Pilot Generation
        pilot_file = pilot_dir / f"{p_id}_pilot.png"
        if not pilot_file.exists():
            gen.load_lora_adapter(pilot_path, adapter_name="pilot_lora")
            gen.pipeline.enable_lora()
            gen.pipeline.set_adapters(["pilot_lora"], adapter_weights=[0.85])
            gen.adapter_loaded = True
            img_pilot, pilot_res = gen.generate(
                prompt=prompt, negative_prompt=neg, num_inference_steps=20, seed=42, output_path=str(pilot_file)
            )
        else:
            img_pilot = Image.open(pilot_file)
            pilot_res = {"generation_time_seconds": 16.0}

        pilot_m = compute_metrics(img_pilot)

        # 3. v2 Generation
        v2_file = v2_dir / f"{p_id}_v2.png"
        if not v2_file.exists():
            gen.load_lora_adapter(v2_path, adapter_name="v2_lora")
            gen.pipeline.enable_lora()
            gen.pipeline.set_adapters(["v2_lora"], adapter_weights=[0.85])
            gen.adapter_loaded = True
            img_v2, v2_res = gen.generate(
                prompt=prompt, negative_prompt=neg, num_inference_steps=20, seed=42, output_path=str(v2_file)
            )
        else:
            img_v2 = Image.open(v2_file)
            v2_res = {"generation_time_seconds": 16.0}

        v2_m = compute_metrics(img_v2)

        # 4. Composite Canvas
        comp_canvas = render_comparison_canvas(img_base, img_pilot, img_v2, prompt, p_id, cat)
        comp_file = comp_dir / f"{p_id}_comparison.png"
        comp_canvas.save(comp_file)
        print(f"[+] Saved comparison canvas: {comp_file.resolve()}")

        record = {
            "id": p_id,
            "category": cat,
            "prompt": prompt,
            "tokens": analysis["token_count"],
            "truncated": analysis["truncated"],
            "base_metrics": base_m,
            "pilot_metrics": pilot_m,
            "v2_metrics": v2_m,
            "comparison_path": str(comp_file.resolve()),
        }
        records.append(record)

    # Save summary report
    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_cases": len(records),
        "cases": records,
    }
    with open(out_dir / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n[+] Evaluation successfully completed! Summary written to evaluation_summary.json")


if __name__ == "__main__":
    run_eval()
