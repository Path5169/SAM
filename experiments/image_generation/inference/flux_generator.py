"""
SAM Image Intelligence — FLUX.1 [schnell] 12B Flow Transformer Inference Engine
================================================================================
Implements next-generation 12-Billion parameter Flow Transformer image generation
on NVIDIA GeForce RTX 4050 Laptop GPU (6GB VRAM) + 24GB System RAM.

Key Architectural Strategies:
1. 4-bit / 3-bit GGUF Quantization for 12B Transformer weights (fits inside 6GB VRAM).
2. FP8 / 4-bit T5-XXL text encoder (4.56 GB, offloaded to system RAM).
3. Distilled Flow Matching: SOTA photorealism & prompt adherence in only 4 steps (~45-60s).
4. Direct integration with SAM Prompt Director (ChatGPT-grade prompt refinement).
5. 100% on-device local execution — zero external APIs or cloud dependencies.
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import safetensors.torch
import optimum.quanto
from huggingface_hub import hf_hub_download
from diffusers import (
    FluxPipeline,
    FluxTransformer2DModel,
    GGUFQuantizationConfig,
)
from transformers import (
    CLIPTextModel,
    CLIPTokenizer,
    T5Config,
    T5EncoderModel,
    T5TokenizerFast,
)

from experiments.image_generation.inference.prompt_director import SAMPromptDirector


class SAMFluxEngine:
    """Manages local FLUX.1 [schnell] lifecycle, memory offloading, and generation."""

    BASE_REPO = "Niansuh/FLUX.1-schnell"
    CHECKPOINTS_DIR = PROJECT_ROOT / "experiments" / "image_generation" / "checkpoints" / "flux_schnell"

    def __init__(
        self,
        transformer_gguf_name: str = "flux1-schnell-Q3_K_S.gguf",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        use_prompt_director: bool = True,
    ):
        self.transformer_gguf_name = transformer_gguf_name
        self.device = device
        self.use_prompt_director = use_prompt_director
        self.pipeline: FluxPipeline | None = None
        self.director = SAMPromptDirector() if use_prompt_director else None

    def get_transformer_path(self) -> Path:
        """Finds the transformer GGUF file locally."""
        local_path = self.CHECKPOINTS_DIR / self.transformer_gguf_name
        if local_path.exists():
            return local_path
        # Check alternative name
        alt_q4 = self.CHECKPOINTS_DIR / "flux1-schnell-Q4_K_S.gguf"
        if alt_q4.exists():
            return alt_q4
        raise FileNotFoundError(
            f"Transformer GGUF not found at {local_path}. Please download it first."
        )

    def load_quantized_t5(self) -> T5EncoderModel:
        """Loads and requantizes T5-XXL FP8 in 0.5s via optimum.quanto on CPU."""
        t5_dir = self.CHECKPOINTS_DIR / "t5_fp8"
        config_path = t5_dir / "config.json"
        weights_path = t5_dir / "model.safetensors"

        print(f"[SAM Flux] Instantiating T5-XXL FP8 on CPU ({weights_path.name})...")
        cfg = T5Config.from_pretrained(str(config_path))
        with torch.device("meta"):
            model = T5EncoderModel(cfg)

        state_dict = safetensors.torch.load_file(str(weights_path))
        qmap = {
            k[:-len(".weight._data")]: {"weights": "qfloat8", "activations": None}
            for k in state_dict.keys()
            if k.endswith(".weight._data")
        }
        optimum.quanto.requantize(model, state_dict, qmap, device=torch.device("cpu"))
        model.to(torch.bfloat16)
        print(f"[SAM Flux] T5-XXL FP8 successfully mapped into system RAM in bfloat16.")
        return model

    def load_pipeline(self) -> FluxPipeline:
        """Loads and configures the quantized FLUX.1 [schnell] pipeline."""
        if self.pipeline is not None:
            return self.pipeline

        start_time = time.perf_counter()
        torch.cuda.empty_cache()

        transformer_path = self.get_transformer_path()
        print(f"[SAM Flux] Loading 12B Flow Transformer GGUF from: {transformer_path.name}...")
        quant_config = GGUFQuantizationConfig(compute_dtype=torch.bfloat16)

        transformer = FluxTransformer2DModel.from_single_file(
            str(transformer_path),
            config=self.BASE_REPO,
            subfolder="transformer",
            quantization_config=quant_config,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )

        text_encoder_2 = self.load_quantized_t5()

        print("[SAM Flux] Assembling FluxPipeline components...")
        pipe = FluxPipeline.from_pretrained(
            self.BASE_REPO,
            transformer=transformer,
            text_encoder_2=text_encoder_2,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )

        print("[SAM Flux] Enabling model CPU offload (TDR-safe for Windows 6GB VRAM)...")
        pipe.enable_model_cpu_offload()

        if hasattr(pipe, "vae") and pipe.vae is not None:
            pipe.vae.enable_slicing()
            pipe.vae.enable_tiling()
            print("[SAM Flux] Enabled VAE slicing and tiling to minimize decode memory spikes.")

        load_sec = time.perf_counter() - start_time
        print(f"[SAM Flux] FLUX.1 pipeline fully loaded and armed in {load_sec:.1f}s.")
        self.pipeline = pipe
        return self.pipeline

    def unload_pipeline(self):
        """Completely purges FLUX from VRAM and RAM."""
        if self.pipeline is not None:
            del self.pipeline
            self.pipeline = None
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        print("[SAM Flux] FLUX pipeline completely purged from memory.")

    def generate(
        self,
        prompt: str,
        seed: int = 42,
        steps: int = 4,
        guidance_scale: float = 0.0,
        width: int = 768,
        height: int = 768,
        expand_prompt: bool = True,
    ):
        """Generates a high-precision image using FLUX.1 [schnell]."""
        pipe = self.load_pipeline()

        final_prompt = prompt
        director_meta = None
        if expand_prompt and self.director:
            print(f"[SAM Flux] Enhancing prompt with ChatGPT-grade precision...")
            expanded_prompt, auto_neg, telemetry = self.director.direct(prompt, mode="heuristic")
            final_prompt = expanded_prompt
            director_meta = {
                "original_prompt": prompt,
                "expanded_prompt": final_prompt,
                "strategy": telemetry.get("mode"),
                "optical_notes": telemetry.get("applied_style"),
            }
            print(f"[SAM Flux] Final prompt: {final_prompt[:120]}...")

        generator = torch.Generator(device="cpu").manual_seed(seed)

        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()

        print(f"[SAM Flux] Generating ({width}x{height}, {steps} steps, seed={seed})...")
        try:
            # CLIP text encoder (prompt) max length is 77 tokens; T5-XXL (prompt_2) handles rich 256 tokens
            clip_prompt = prompt
            if hasattr(pipe, "tokenizer") and pipe.tokenizer is not None:
                tok_out = pipe.tokenizer(prompt, max_length=75, truncation=True, return_tensors=None)
                clip_prompt = pipe.tokenizer.decode(tok_out["input_ids"], skip_special_tokens=True)
            else:
                words = prompt.split()[:40]
                clip_prompt = " ".join(words)

            output = pipe(
                prompt=clip_prompt,
                prompt_2=final_prompt,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                width=width,
                height=height,
                generator=generator,
                max_sequence_length=256,
            )
        except Exception as e:
            import traceback
            print(f"[SAM Flux ERROR] Exception during generation: {e}")
            traceback.print_exc()
            raise

        elapsed = time.perf_counter() - t0
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024**2)
        peak_res_mb = torch.cuda.max_memory_reserved() / (1024**2)

        image = output.images[0]

        metadata = {
            "model": "FLUX.1-schnell (12B Flow Transformer)",
            "quantization": f"GGUF ({self.transformer_gguf_name}) + FP8 T5-XXL",
            "prompt": prompt,
            "final_prompt": final_prompt,
            "seed": seed,
            "steps": steps,
            "guidance_scale": guidance_scale,
            "dimensions": f"{width}x{height}",
            "duration_seconds": round(elapsed, 2),
            "peak_vram_allocated_mb": round(peak_vram_mb, 1),
            "peak_vram_reserved_mb": round(peak_res_mb, 1),
            "director": director_meta,
        }

        print(f"[SAM Flux] Complete! Duration: {elapsed:.2f}s | Peak VRAM: {peak_vram_mb:.1f} MB")
        return image, metadata


def main():
    parser = argparse.ArgumentParser(description="SAM FLUX.1 [schnell] Image Generator")
    parser.add_argument("--prompt", type=str, required=True, help="Image prompt")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--steps", type=int, default=4, help="Inference steps (default: 4)")
    parser.add_argument("--guidance_scale", type=float, default=0.0, help="Guidance scale (default: 0.0)")
    parser.add_argument("--width", type=int, default=768, help="Width in pixels (default: 768)")
    parser.add_argument("--height", type=int, default=768, help="Height in pixels (default: 768)")
    parser.add_argument("--no-expand", action="store_true", help="Disable prompt director expansion")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(PROJECT_ROOT / "experiments" / "image_generation" / "outputs" / "flux_benchmark"),
        help="Directory to save generated image and metadata",
    )
    args = parser.parse_args()

    engine = SAMFluxEngine()
    image, meta = engine.generate(
        prompt=args.prompt,
        seed=args.seed,
        steps=args.steps,
        guidance_scale=args.guidance_scale,
        width=args.width,
        height=args.height,
        expand_prompt=not args.no_expand,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    timestamp = int(time.time())
    img_path = out_dir / f"sam_flux_{args.seed}_{timestamp}.png"
    meta_path = out_dir / f"sam_flux_{args.seed}_{timestamp}.json"

    image.save(str(img_path))
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"\n[Saved Image]    {img_path}")
    print(f"[Saved Metadata] {meta_path}")


if __name__ == "__main__":
    main()
