"""
SAM Image Intelligence — Local Inference Engine

Executes text-to-image generation locally on the RTX 4050 Laptop GPU.
Supports base model inference, dynamic LoRA adapter injection, and side-by-side comparisons.
Measures and records live VRAM and RAM telemetry.
"""

import os
import sys
import time
import json
import argparse
import subprocess
from pathlib import Path
from typing import Optional, Tuple, Dict, List, Any
import psutil
import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler, EulerAncestralDiscreteScheduler
from PIL import Image, ImageDraw, ImageFont


def get_vram_usage_mb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / (1024 * 1024)
    return 0.0


def get_peak_vram_mb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024 * 1024)
    return 0.0


def get_system_ram_usage_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def unload_ollama_if_running():
    """Stops resident Ollama models to prevent VRAM contention on 6GB GPU."""
    # 1. Try checking CLI running models
    try:
        res = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=3)
        lines = res.stdout.strip().split("\n")
        if len(lines) > 1:
            for line in lines[1:]:
                parts = line.split()
                if parts:
                    model_name = parts[0]
                    print(f"[*] Stopping resident Ollama model: {model_name}")
                    subprocess.run(["ollama", "stop", model_name], capture_output=True, timeout=5)
    except Exception:
        pass

    # 2. HTTP fallback for standard port
    try:
        import urllib.request
        for model in ["deepseek-coder-v2:latest", "deepseek-coder-v2", "qwen2.5:7b"]:
            req = urllib.request.Request(
                "http://127.0.0.1:11434/api/generate",
                data=json.dumps({"model": model, "keep_alive": 0}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                urllib.request.urlopen(req, timeout=0.5)
            except Exception:
                pass
    except Exception:
        pass


def create_comparison_grid(
    base_img: Image.Image,
    adapter_img: Image.Image,
    base_label: str = "Base: Stable Diffusion 1.5",
    adapter_label: str = "SAM LoRA Adapter",
    prompt: str = "",
) -> Image.Image:
    """Creates a polished side-by-side comparison image with headers."""
    w, h = base_img.size
    pad = 16
    header_h = 56
    footer_h = 36 if prompt else 10
    total_w = w * 2 + pad * 3
    total_h = h + header_h + footer_h

    # Dark background #18181b (zinc-900)
    canvas = Image.new("RGB", (total_w, total_h), color=(24, 24, 27))
    draw = ImageDraw.Draw(canvas)

    # Use default font
    font = ImageFont.load_default()

    # Draw header cards
    draw.rectangle([(pad, 8), (pad + w, header_h - 8)], fill=(39, 39, 42))
    draw.rectangle([(pad * 2 + w, 8), (total_w - pad, header_h - 8)], fill=(30, 41, 59))

    # Text headers
    draw.text((pad + 12, 18), base_label, fill=(212, 212, 216), font=font)
    draw.text((pad * 2 + w + 12, 18), adapter_label, fill=(125, 211, 252), font=font)

    # Paste images
    canvas.paste(base_img, (pad, header_h))
    canvas.paste(adapter_img, (pad * 2 + w, header_h))

    # Footer prompt
    if prompt:
        short_prompt = prompt if len(prompt) < 120 else prompt[:117] + "..."
        draw.text((pad, total_h - footer_h + 8), f"Prompt: {short_prompt}", fill=(161, 161, 170), font=font)

    return canvas


class SAMImageGenerator:
    def __init__(
        self,
        base_model_id: str = "runwayml/stable-diffusion-v1-5",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        torch_dtype: torch.dtype = torch.float16,
        scheduler_type: str = "euler_a",
    ):
        self.base_model_id = base_model_id
        self.device = device
        self.torch_dtype = torch_dtype if device == "cuda" else torch.float32
        self.scheduler_type = scheduler_type
        self.pipeline: Optional[StableDiffusionPipeline] = None
        self.active_adapter_path: Optional[str] = None
        self.adapter_loaded: bool = False
        self.adapter_name: str = "sam_lora"
        self.current_adapter_scale: float = 1.0

    def load_pipeline(self):
        print(f"[*] Initializing SAM Image Generator on {self.device.upper()}...")
        print(f"[*] Loading foundation checkpoint: {self.base_model_id}")
        unload_ollama_if_running()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        start_time = time.time()
        
        # Load pipeline in FP16 for minimal VRAM footprint
        self.pipeline = StableDiffusionPipeline.from_pretrained(
            self.base_model_id,
            torch_dtype=self.torch_dtype,
            safety_checker=None,
            requires_safety_checker=False,
        )

        # Select optimized scheduler
        if self.scheduler_type == "dpm++":
            self.pipeline.scheduler = DPMSolverMultistepScheduler.from_config(
                self.pipeline.scheduler.config, use_karras_sigmas=True
            )
        elif self.scheduler_type == "euler_a":
            self.pipeline.scheduler = EulerAncestralDiscreteScheduler.from_config(
                self.pipeline.scheduler.config
            )

        self.pipeline.to(self.device)

        # Enable memory-efficient attention
        if self.device == "cuda":
            self.pipeline.enable_attention_slicing(slice_size="auto")

        load_time = time.time() - start_time
        print(f"[+] Pipeline successfully loaded in {load_time:.2f}s")
        print(f"    Resident VRAM: {get_vram_usage_mb():.1f} MB | System RAM: {get_system_ram_usage_mb():.1f} MB")

    def unload_pipeline(self):
        """Completely unloads pipeline from GPU memory and cleans cache."""
        if self.pipeline is not None:
            del self.pipeline
            self.pipeline = None
            self.adapter_loaded = False
            self.active_adapter_path = None
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        print("[+] Pipeline completely purged from memory.")

    def load_lora_adapter(self, adapter_path: str, adapter_name: str = "sam_lora"):
        if not self.pipeline:
            self.load_pipeline()

        adapter_p = Path(adapter_path)
        if not adapter_p.exists():
            raise FileNotFoundError(f"Adapter path not found: {adapter_path}")

        # If adapter is already attached to UNet, switch to it without re-reading from disk
        if hasattr(self.pipeline, "unet") and hasattr(self.pipeline.unet, "peft_config"):
            if adapter_name in self.pipeline.unet.peft_config:
                print(f"[*] Adapter '{adapter_name}' already attached. Activating.")
                self.adapter_name = adapter_name
                self.active_adapter_path = str(adapter_p)
                self.adapter_loaded = True
                self.current_adapter_scale = 1.0
                return

        print(f"[*] Attaching LoRA adapter from: {adapter_p.resolve()}")
        sf_file = adapter_p if adapter_p.is_file() else (adapter_p / "adapter_model.safetensors")
        if sf_file.exists():
            from safetensors.torch import load_file
            raw_weights = load_file(str(sf_file))
            unet_weights = {}
            for k, v in raw_weights.items():
                if k.startswith("base_model.model."):
                    clean_k = k.replace("base_model.model.", "unet.")
                elif not k.startswith("unet.") and not k.startswith("text_encoder."):
                    clean_k = f"unet.{k}"
                else:
                    clean_k = k
                unet_weights[clean_k] = v
            self.pipeline.load_lora_weights(unet_weights, adapter_name=adapter_name)
        else:
            self.pipeline.load_lora_weights(str(adapter_p), adapter_name=adapter_name)

        self.adapter_name = adapter_name
        self.active_adapter_path = str(adapter_p)
        self.adapter_loaded = True
        self.current_adapter_scale = 1.0
        print(f"[+] LoRA adapter successfully attached as '{adapter_name}'.")

    def set_adapter_state(self, enabled: bool, scale: float = 1.0):
        """Enables/disables adapter and adjusts scale dynamically without reloading weights."""
        if not self.pipeline or not self.adapter_loaded:
            return

        scale = float(scale)
        if enabled and scale > 0.0:
            self.pipeline.enable_lora()
            self.pipeline.set_adapters([self.adapter_name], adapter_weights=[scale])
            self.current_adapter_scale = scale
        else:
            self.pipeline.disable_lora()
            self.current_adapter_scale = 0.0

    def unload_lora_adapter(self):
        if self.pipeline and self.adapter_loaded:
            print("[*] Unloading active LoRA adapter...")
            self.pipeline.unload_lora_weights()
            self.active_adapter_path = None
            self.adapter_loaded = False
            self.current_adapter_scale = 0.0
            print("[+] LoRA adapter unloaded.")

    def generate(
        self,
        prompt: str,
        negative_prompt: str = "blurry, low quality, distorted, deformed, watermark",
        num_inference_steps: int = 30,
        guidance_scale: float = 7.5,
        width: int = 512,
        height: int = 512,
        seed: Optional[int] = None,
        adapter_enabled: bool = True,
        adapter_scale: float = 1.0,
        output_path: Optional[str] = None,
    ) -> Tuple[Image.Image, Dict]:
        if not self.pipeline:
            self.load_pipeline()

        # Configure adapter active state
        self.set_adapter_state(enabled=adapter_enabled, scale=adapter_scale)

        generator = None
        if seed is not None and int(seed) >= 0:
            seed = int(seed)
            generator = torch.Generator(device=self.device).manual_seed(seed)
        else:
            seed = int(torch.randint(0, 2**32 - 1, (1,)).item())
            generator = torch.Generator(device=self.device).manual_seed(seed)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        eff_scale = adapter_scale if (adapter_enabled and self.adapter_loaded) else 0.0
        print(f"[*] Generating image...")
        print(f"    Prompt: '{prompt}'")
        print(f"    Steps: {num_inference_steps} | CFG: {guidance_scale} | Seed: {seed} | Resolution: {width}x{height}")
        print(f"    LoRA Enabled: {adapter_enabled and self.adapter_loaded} (scale={eff_scale:.2f})")

        start_time = time.time()
        try:
            with torch.inference_mode():
                result = self.pipeline(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    width=width,
                    height=height,
                    generator=generator,
                )
            image = result.images[0]
        except torch.cuda.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            raise RuntimeError(
                f"GPU VRAM exhausted during generation at {width}x{height}. "
                "Ensure Ollama models are stopped and reduce resolution or steps."
            ) from e

        elapsed_time = time.time() - start_time
        peak_vram = get_peak_vram_mb()
        current_vram = get_vram_usage_mb()
        system_ram = get_system_ram_usage_mb()

        telemetry = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "seed": seed,
            "steps": num_inference_steps,
            "guidance_scale": guidance_scale,
            "width": width,
            "height": height,
            "adapter_enabled": adapter_enabled and self.adapter_loaded,
            "adapter_scale": eff_scale,
            "generation_time_seconds": round(elapsed_time, 2),
            "peak_vram_mb": round(peak_vram, 1),
            "resident_vram_mb": round(current_vram, 1),
            "system_ram_mb": round(system_ram, 1),
            "device": self.device,
            "base_model": self.base_model_id,
            "adapter": self.active_adapter_path if (adapter_enabled and self.adapter_loaded) else None,
        }

        print(f"[+] Generation completed in {elapsed_time:.2f}s!")
        print(f"    Peak VRAM: {peak_vram:.1f} MB | System RAM: {system_ram:.1f} MB")

        if output_path:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            image.save(out_p)
            meta_p = out_p.with_suffix(".json")
            with open(meta_p, "w", encoding="utf-8") as f:
                json.dump(telemetry, f, indent=2)
            print(f"[+] Saved output: {out_p.resolve()}")
            print(f"[+] Saved metadata: {meta_p.resolve()}")

        return image, telemetry

    def generate_comparison(
        self,
        prompt: str,
        negative_prompt: str = "blurry, low quality, distorted, deformed, watermark",
        num_inference_steps: int = 30,
        guidance_scale: float = 7.5,
        width: int = 512,
        height: int = 512,
        seed: Optional[int] = None,
        adapter_scale: float = 0.8,
        output_dir: Optional[str] = None,
        filename_prefix: str = "comparison",
    ) -> Tuple[Image.Image, Image.Image, Image.Image, Dict, Dict]:
        """Runs controlled comparison: Base vs LoRA Adapter under identical seed and settings."""
        if seed is None or int(seed) < 0:
            seed = int(torch.randint(0, 2**32 - 1, (1,)).item())
        else:
            seed = int(seed)

        # 1. Generate Base Image (adapter disabled)
        print(f"[*] Running Controlled Comparison (Seed: {seed}) — [1/2] Base Model...")
        base_img, base_meta = self.generate(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            width=width,
            height=height,
            seed=seed,
            adapter_enabled=False,
            adapter_scale=0.0,
        )

        # 2. Generate Adapter Image (adapter enabled with scale)
        print(f"[*] Running Controlled Comparison (Seed: {seed}) — [2/2] SAM LoRA Adapter (scale={adapter_scale:.2f})...")
        adapter_img, adapter_meta = self.generate(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            width=width,
            height=height,
            seed=seed,
            adapter_enabled=True,
            adapter_scale=adapter_scale,
        )

        # 3. Create Side-by-Side Composite
        grid_img = create_comparison_grid(
            base_img=base_img,
            adapter_img=adapter_img,
            base_label="Base: Stable Diffusion 1.5",
            adapter_label=f"SAM LoRA Adapter (strength {adapter_scale:.2f})",
            prompt=prompt,
        )

        if output_dir:
            out_p = Path(output_dir)
            out_p.mkdir(parents=True, exist_ok=True)
            
            base_file = out_p / f"{filename_prefix}_base.png"
            adapter_file = out_p / f"{filename_prefix}_adapter.png"
            grid_file = out_p / f"{filename_prefix}_side_by_side.png"
            comp_meta_file = out_p / f"{filename_prefix}_comparison.json"

            base_img.save(base_file)
            with open(base_file.with_suffix(".json"), "w", encoding="utf-8") as f:
                json.dump(base_meta, f, indent=2)

            adapter_img.save(adapter_file)
            with open(adapter_file.with_suffix(".json"), "w", encoding="utf-8") as f:
                json.dump(adapter_meta, f, indent=2)

            grid_img.save(grid_file)

            comparison_summary = {
                "prefix": filename_prefix,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "seed": seed,
                "steps": num_inference_steps,
                "guidance_scale": guidance_scale,
                "width": width,
                "height": height,
                "adapter_scale": adapter_scale,
                "base_image": str(base_file.resolve()),
                "adapter_image": str(adapter_file.resolve()),
                "comparison_grid": str(grid_file.resolve()),
                "base_telemetry": base_meta,
                "adapter_telemetry": adapter_meta,
            }
            with open(comp_meta_file, "w", encoding="utf-8") as f:
                json.dump(comparison_summary, f, indent=2)

            print(f"[+] Comparison artifacts saved to: {out_p.resolve()}")

        return base_img, adapter_img, grid_img, base_meta, adapter_meta

    @staticmethod
    def get_gallery_images(output_dir: str = "experiments/image_generation/outputs", limit: int = 50) -> List[Dict[str, Any]]:
        """Scans output directory for recent generated images and their metadata."""
        dir_p = Path(output_dir)
        if not dir_p.exists():
            return []

        entries = []
        for png_file in dir_p.rglob("*.png"):
            # Exclude side-by-side grids from single gallery if desired, or include them
            meta_file = png_file.with_suffix(".json")
            meta = {}
            if meta_file.exists():
                try:
                    with open(meta_file, "r", encoding="utf-8") as f:
                        meta = json.load(f)
                except Exception:
                    pass

            mtime = png_file.stat().st_mtime
            entries.append({
                "path": str(png_file.resolve()),
                "filename": png_file.name,
                "mtime": mtime,
                "prompt": meta.get("prompt", png_file.stem),
                "seed": meta.get("seed", "-"),
                "steps": meta.get("steps", "-"),
                "cfg": meta.get("guidance_scale", "-"),
                "adapter_scale": meta.get("adapter_scale", "-"),
                "time_sec": meta.get("generation_time_seconds", "-"),
                "peak_vram_mb": meta.get("peak_vram_mb", "-"),
                "timestamp": meta.get("timestamp", time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(mtime))),
            })

        entries.sort(key=lambda x: x["mtime"], reverse=True)
        return entries[:limit]


def main():
    parser = argparse.ArgumentParser(description="SAM Local Image Generation")
    parser.add_argument("--prompt", required=True, help="Text prompt for image generation")
    parser.add_argument("--negative_prompt", default="blurry, distorted, low quality, artifacts", help="Negative prompt")
    parser.add_argument("--steps", type=int, default=30, help="Inference steps")
    parser.add_argument("--cfg", type=float, default=7.5, help="Guidance scale")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--width", type=int, default=512, help="Image width")
    parser.add_argument("--height", type=int, default=512, help="Image height")
    parser.add_argument("--adapter", default=None, help="Optional LoRA adapter directory or safetensors path")
    parser.add_argument("--adapter_scale", type=float, default=1.0, help="Adapter strength (0.0 to 1.0)")
    parser.add_argument("--no_adapter", action="store_true", help="Disable adapter even if specified")
    parser.add_argument("--compare", action="store_true", help="Generate side-by-side comparison with base model")
    parser.add_argument("--output", default="experiments/image_generation/outputs/sample.png", help="Output file path")
    parser.add_argument("--base_model", default="runwayml/stable-diffusion-v1-5", help="Base model ID")

    args = parser.parse_args()

    generator = SAMImageGenerator(base_model_id=args.base_model)
    generator.load_pipeline()

    if args.adapter:
        generator.load_lora_adapter(args.adapter)

    if args.compare:
        out_dir = Path(args.output).parent / "comparisons"
        generator.generate_comparison(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            num_inference_steps=args.steps,
            guidance_scale=args.cfg,
            width=args.width,
            height=args.height,
            seed=args.seed,
            adapter_scale=args.adapter_scale,
            output_dir=str(out_dir),
            filename_prefix="cli_comparison",
        )
    else:
        generator.generate(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            num_inference_steps=args.steps,
            guidance_scale=args.cfg,
            width=args.width,
            height=args.height,
            seed=args.seed,
            adapter_enabled=(not args.no_adapter and args.adapter is not None),
            adapter_scale=args.adapter_scale,
            output_path=args.output,
        )


if __name__ == "__main__":
    main()
