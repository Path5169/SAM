"""
SAM Image Intelligence — Evaluation Benchmark Suite

Systematic comparative evaluation of Base Foundation Model vs Fine-Tuned LoRA Adapter.
Covers 10 standardized domains:
1. Simple Objects
2. Complex Scenes
3. Landscapes
4. Architecture
5. Lighting & Atmospherics
6. Materials & Textures
7. Illustrations / Concept Art
8. Game Assets
9. Spatial Composition
10. Text / Typography Boundaries

Generates side-by-side comparison grids and structured performance reports.
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional
import torch
from PIL import Image, ImageDraw, ImageFont

# Add repo root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.image_generation.inference.generate import SAMImageGenerator


EVALUATION_PROMPTS = [
    {
        "category": "1. Simple Objects",
        "id": "eval_01_object",
        "prompt": "a high precision titanium wrench with polished metallic chrome surface on a white background, studio product photography",
    },
    {
        "category": "2. Complex Scenes",
        "id": "eval_02_complex_scene",
        "prompt": "a bustling cyberpunk street market in rain at night with neon signs, street vendors, crowds, and steaming ramen stalls, 8k",
    },
    {
        "category": "3. Landscapes",
        "id": "eval_03_landscape",
        "prompt": "dramatic mountain range during sunset with jagged snow peaks, a calm alpine lake reflecting orange sky, wide angle",
    },
    {
        "category": "4. Architecture",
        "id": "eval_04_architecture",
        "prompt": "brutalist concrete scientific research facility in an arid desert with massive solar arrays and geometric buttresses, architectural render",
    },
    {
        "category": "5. Lighting",
        "id": "eval_05_lighting",
        "prompt": "dark chamber illuminated only by a single beam of golden volumetric sun ray slicing through dust motes, dramatic chiaroscuro",
    },
    {
        "category": "6. Materials",
        "id": "eval_06_materials",
        "prompt": "macro close-up of rough volcanic obsidian rock embedded with glowing quartz crystals, subsurface scattering, 8k texture",
    },
    {
        "category": "7. Illustration",
        "id": "eval_07_illustration",
        "prompt": "stylized fantasy digital painting of an ancient guardian golem overgrown with moss and flowers, storybook art style",
    },
    {
        "category": "8. Game Assets (In-Domain)",
        "id": "eval_08_game_asset",
        "prompt": "a glowing cyan holographic spherical core suspended in dark space with glowing concentric rings, cybernetic interface, high contrast, 8k",
    },
    {
        "category": "9. Composition",
        "id": "eval_09_composition",
        "prompt": "rule of thirds composition of a lone astronaut standing on the edge of a deep Martian canyon looking toward a twin moon horizon",
    },
    {
        "category": "10. Text Limitation Check",
        "id": "eval_10_text_boundary",
        "prompt": "a vintage neon sign on a brick wall reading 'SAM LABS', glowing red letters, night photography",
    },
]


def create_comparison_grid(img_base: Image.Image, img_lora: Image.Image, label_base="Base", label_lora="LoRA"):
    w, h = img_base.size
    grid = Image.new("RGB", (w * 2 + 10, h + 30), color=(20, 20, 25))
    grid.paste(img_base, (0, 30))
    grid.paste(img_lora, (w + 10, 30))

    draw = ImageDraw.Draw(grid)
    draw.text((10, 8), label_base, fill=(200, 200, 200))
    draw.text((w + 20, 8), label_lora, fill=(50, 220, 255))
    return grid


class SAMEvaluator:
    def __init__(self, base_model: str, adapter_path: Optional[str] = None, output_dir: str = "experiments/image_generation/outputs/eval"):
        self.base_model = base_model
        self.adapter_path = adapter_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.generator = SAMImageGenerator(base_model_id=base_model)

    def run_suite(self, num_prompts: int = 5, steps: int = 25, seed: int = 42) -> Dict:
        prompts = EVALUATION_PROMPTS[:num_prompts]
        print(f"\n[*] Starting SAM Image Evaluation Suite ({len(prompts)} prompts, {steps} steps, seed {seed})...")
        
        self.generator.load_pipeline()

        results = {
            "timestamp": time.time(),
            "base_model": self.base_model,
            "adapter_path": self.adapter_path,
            "seed": seed,
            "steps": steps,
            "evaluations": [],
        }

        # 1. Run Base Model
        base_outputs = {}
        print("\n--- PHASE 1: Base Model Generation ---")
        for item in prompts:
            out_path = self.output_dir / f"{item['id']}_base.png"
            img, telemetry = self.generator.generate(
                prompt=item["prompt"],
                num_inference_steps=steps,
                seed=seed,
                output_path=str(out_path),
            )
            base_outputs[item["id"]] = {"image": img, "telemetry": telemetry}

        # 2. Run LoRA Model (if provided)
        lora_outputs = {}
        if self.adapter_path and Path(self.adapter_path).exists():
            print("\n--- PHASE 2: LoRA Fine-Tuned Model Generation ---")
            self.generator.load_lora_adapter(self.adapter_path)
            for item in prompts:
                out_path = self.output_dir / f"{item['id']}_lora.png"
                img, telemetry = self.generator.generate(
                    prompt=item["prompt"],
                    num_inference_steps=steps,
                    seed=seed,
                    output_path=str(out_path),
                )
                lora_outputs[item["id"]] = {"image": img, "telemetry": telemetry}

                # Create comparison grid
                grid = create_comparison_grid(
                    base_outputs[item["id"]]["image"],
                    img,
                    label_base=f"Base: {self.base_model.split('/')[-1]}",
                    label_lora=f"SAM-Image-LoRA ({Path(self.adapter_path).name})"
                )
                grid_path = self.output_dir / f"{item['id']}_comparison.png"
                grid.save(grid_path)
                print(f"[+] Saved comparison grid: {grid_path.resolve()}")

        # Aggregate Results
        for item in prompts:
            eval_record = {
                "id": item["id"],
                "category": item["category"],
                "prompt": item["prompt"],
                "base_telemetry": base_outputs[item["id"]]["telemetry"],
                "lora_telemetry": lora_outputs[item["id"]]["telemetry"] if item["id"] in lora_outputs else None,
            }
            results["evaluations"].append(eval_record)

        # Write Report
        report_file = self.output_dir / "evaluation_report.json"
        with open(report_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

        print(f"\n[+] Evaluation Suite Completed! Report saved to {report_file.resolve()}")
        return results


def main():
    parser = argparse.ArgumentParser(description="SAM Image Intelligence Evaluation Suite")
    parser.add_argument("--base_model", default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--output_dir", default="experiments/image_generation/outputs/eval")
    parser.add_argument("--prompts", type=int, default=5, help="Number of benchmark prompts to evaluate")
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    evaluator = SAMEvaluator(
        base_model=args.base_model,
        adapter_path=args.adapter,
        output_dir=args.output_dir,
    )
    evaluator.run_suite(num_prompts=args.prompts, steps=args.steps, seed=args.seed)


if __name__ == "__main__":
    main()
