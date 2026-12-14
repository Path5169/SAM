"""services/image_generation/service.py

Unified Image Generation Service for SAM.
Integrates FLUX.1 [schnell] (12B Flow Transformer) and Stable Diffusion 1.5 (+ LoRA)
into a single, robust, production-grade service under central GPU resource orchestration.

Includes:
- Dual-engine abstraction ('flux_schnell' and 'sd15_lora')
- Central GPU lease acquisition and mutual exclusivity via GPUResourceManager
- Photorealism & 'De-AI' prompt conditioning (eliminating synthetic/plastic CGI looks)
- Output verification (disk existence + PIL file integrity validation)
- Structured metadata logging
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union
from PIL import Image

# Ensure repository root is in sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.model_orchestrator.gpu_resource_manager import (
    gpu_resource_manager,
    InsufficientVRAMError,
    ModelBusyError,
)

_log = logging.getLogger("sam.services.image_generation")

DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "generated_images"

# Buzzwords that trigger synthetic, plastic, or "CGI AI art" weights in diffusion models
_AI_BUZZWORDS = re.compile(
    r"\b(concept\s+art|trending\s+on\s+artstation|octane\s+render|unreal\s+engine|"
    r"8k(\s+resolution)?|hyperrealistic|highly\s+detailed|smooth\s+render|cinematic\s+lighting|"
    r"atmospheric\s+volumetrics|digital\s+illustration|cgsociety|vray)\b",
    re.IGNORECASE,
)


class PhotorealismEngine:
    """Transforms synthetic/buzzword prompts into authentic photographic descriptions.

    Addresses the 'too much AI generated' look by:
    1. Stripping synthetic buzzwords (concept art, 8k, octane render, etc.).
    2. Injecting domain-specific optical cues (35mm lens, authentic surface textures,
       natural ambient light, subtle film grain, real skin microtexture).
    3. Strictly preventing domain mismatch (e.g. never adding portrait lighting to architecture).
    """

    @classmethod
    def strip_buzzwords(cls, prompt: str) -> str:
        cleaned = _AI_BUZZWORDS.sub("", prompt)
        # Clean up repeated commas or spaces
        cleaned = re.sub(r",\s*,+", ",", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip().strip(",")
        return cleaned

    @classmethod
    def enhance_for_realism(cls, prompt: str, category: str = "auto") -> Tuple[str, str]:
        """Returns (photorealistic_prompt, negative_prompt)."""
        clean_prompt = cls.strip_buzzwords(prompt)

        lower = clean_prompt.lower()
        # Domain detection
        if category == "auto":
            if any(w in lower for w in ("portrait", "person", "man", "woman", "face", "elderly", "girl", "boy")):
                category = "portrait"
            elif any(w in lower for w in ("building", "house", "laboratory", "interior", "room", "facade", "street")):
                category = "architecture"
            elif any(w in lower for w in ("mountain", "forest", "ocean", "desert", "sky", "landscape", "river")):
                category = "landscape"
            elif any(w in lower for w in ("macro", "insect", "flower", "eye", "gear", "texture", "droplet")):
                category = "macro"
            else:
                category = "general"

        if category == "portrait":
            prefix = "candid 35mm portrait photograph of"
            suffix = "natural skin microtexture, visible pores and subtle imperfections, soft directional natural window light, shot on Kodak Portra 400, f/2.0, unposed authentic expression, slight natural film grain"
            neg = "plastic skin, airbrushed, mannequin, oversaturated, 3d render, cartoon, digital illustration, smooth CGI"
        elif category == "architecture":
            prefix = "authentic architectural photograph of"
            suffix = "real physical construction materials, concrete and brushed aluminum textures, natural dust motes, realistic ambient daylight, true linear perspective, 24mm tilt-shift lens, documentary photography"
            neg = "cgi, 3d game render, octane render, glowing neon overload, surreal plastic, concept art"
        elif category == "landscape":
            prefix = "high-resolution documentary landscape photograph of"
            suffix = "natural weather conditions, authentic atmospheric haze, true geographical foliage, unedited natural color science, shot on medium format camera, realistic depth of field"
            neg = "fantasy painting, saturated oversaturated colors, digital matte painting, cgi"
        elif category == "macro":
            prefix = "macro photograph of"
            suffix = "true physical specular highlights, organic surface irregularities, tactile material depth, 100mm f/2.8 macro lens, shallow natural depth of field"
            neg = "3d render, vector art, smooth plastic, cartoon"
        else:
            prefix = "photograph of"
            suffix = "authentic real-world materials, subtle environmental wear and realistic lighting, natural dynamic range, unedited documentary style"
            neg = "3d render, cartoon, digital art, plastic texture, synthetic look, airbrushed"

        # Combine cleanly
        enhanced = f"{prefix} {clean_prompt}, {suffix}"
        return enhanced, neg


class ImageGenerationService:
    """Unified Service that coordinates model inference, GPU leasing, and verification."""

    _instance: Optional[ImageGenerationService] = None

    def __init__(self) -> None:
        self._flux_engine = None
        self._sd_generator = None
        self._setup_unloader_hooks()

    @classmethod
    def get_instance(cls) -> ImageGenerationService:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _setup_unloader_hooks(self) -> None:
        """Hooks the service unloader callbacks into GPUResourceManager."""
        gpu_resource_manager.register_unloader("flux_schnell", self._unload_flux)
        gpu_resource_manager.register_unloader("sd15_lora", self._unload_sd15)

    def _unload_flux(self) -> None:
        if self._flux_engine is not None:
            _log.info("[ImageService] Purging FLUX.1 [schnell] from memory...")
            try:
                self._flux_engine.unload_pipeline()
            except Exception as e:
                _log.warning("[ImageService] Error unloading FLUX: %s", e)
            self._flux_engine = None

    def _unload_sd15(self) -> None:
        if self._sd_generator is not None:
            _log.info("[ImageService] Purging SD 1.5 from memory...")
            try:
                self._sd_generator.unload_pipeline()
            except Exception as e:
                _log.warning("[ImageService] Error unloading SD 1.5: %s", e)
            self._sd_generator = None

    def get_flux_engine(self):
        """Loads and returns the FLUX engine, marking residency in GPUResourceManager."""
        if self._flux_engine is None:
            from experiments.image_generation.inference.flux_generator import SAMFluxEngine
            self._flux_engine = SAMFluxEngine(use_prompt_director=False)
            gpu_resource_manager.mark_resident(
                model_id="flux_schnell",
                estimated_vram_mb=5575.0,
                details={"architecture": "MMDiT 12B GGUF Q3_K_S + T5 FP8"},
            )
        return self._flux_engine

    def get_sd_generator(self):
        """Loads and returns the SD 1.5 generator, marking residency in GPUResourceManager."""
        if self._sd_generator is None:
            from experiments.image_generation.inference.generate import SAMImageGenerator
            self._sd_generator = SAMImageGenerator()
            gpu_resource_manager.mark_resident(
                model_id="sd15_lora",
                estimated_vram_mb=2680.0,
                details={"architecture": "Stable Diffusion 1.5 FP16"},
            )
        return self._sd_generator

    def generate(
        self,
        prompt: str,
        engine: str = "flux_schnell",
        width: Optional[int] = None,
        height: Optional[int] = None,
        steps: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        seed: Optional[int] = None,
        photorealism_mode: bool = True,
        category: str = "auto",
        adapter_name: Optional[str] = None,
        adapter_scale: float = 0.85,
        output_dir: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """
        Unified synchronous generation entry point.
        Acquires an exclusive GPU lease from GPUResourceManager, runs inference,
        verifies output integrity, and logs telemetry.
        """
        if not prompt or not prompt.strip():
            raise ValueError("Prompt must be a non-empty string.")

        engine_norm = engine.strip().lower()
        if engine_norm not in ("flux_schnell", "flux", "sd15_lora", "sd15", "sd"):
            raise ValueError(f"Unknown engine '{engine}'. Supported: 'flux_schnell', 'sd15_lora'.")

        is_flux = "flux" in engine_norm

        # Default parameter resolution based on architecture
        if is_flux:
            eff_engine = "flux_schnell"
            eff_width = width or 768
            eff_height = height or 768
            eff_steps = steps or 4
            eff_cfg = 0.0 if guidance_scale is None else float(guidance_scale)
            required_vram = 5575.0
        else:
            eff_engine = "sd15_lora"
            eff_width = width or 512
            eff_height = height or 512
            eff_steps = steps or 25
            eff_cfg = 7.5 if guidance_scale is None else float(guidance_scale)
            required_vram = 2680.0

        # Photorealism & De-AI Enhancement
        active_prompt = prompt.strip()
        negative_prompt = "blurry, low quality, distorted, deformed, watermark"
        if photorealism_mode:
            enhanced_prompt, auto_neg = PhotorealismEngine.enhance_for_realism(active_prompt, category=category)
            active_prompt = enhanced_prompt
            negative_prompt = auto_neg
            _log.info("[ImageService] Photorealism mode applied: %s", active_prompt[:100])

        # Resolve output directory
        target_dir = Path(output_dir) if output_dir else DEFAULT_OUTPUT_DIR
        target_dir.mkdir(parents=True, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        output_path = target_dir / f"sam_img_{eff_engine}_{timestamp}.png"
        meta_path = output_path.with_suffix(".json")

        # Delegate to isolated image_generation venv if diffusers/torch are not in this Python
        if not self._has_inprocess_diffusers():
            venv_py = REPO_ROOT / "experiments" / "image_generation" / ".venv" / "Scripts" / "python.exe"
            if not venv_py.exists():
                raise RuntimeError(
                    "Image generation requires 'diffusers' and 'torch' (missing in current Python "
                    f"and no venv found at {venv_py})."
                )
            return self._generate_via_venv(
                venv_py=venv_py,
                prompt=prompt,
                engine=eff_engine,
                width=eff_width,
                height=eff_height,
                steps=eff_steps,
                guidance_scale=eff_cfg,
                seed=seed,
                photorealism_mode=photorealism_mode,
                category=category,
                adapter_name=adapter_name,
                adapter_scale=adapter_scale,
                output_dir=str(target_dir),
            )

        # Acquire GPU Lease from central coordinator
        _log.info("[ImageService] Requesting GPU lease for '%s' (~%.1f MB)...", eff_engine, required_vram)
        with gpu_resource_manager.lease(eff_engine, required_vram_mb=required_vram) as lease:
            t0 = time.perf_counter()

            if is_flux:
                flux_model = self.get_flux_engine()
                raw_img, meta = flux_model.generate(
                    prompt=active_prompt,
                    seed=seed if seed is not None else 42,
                    steps=eff_steps,
                    guidance_scale=eff_cfg,
                    width=eff_width,
                    height=eff_height,
                    expand_prompt=False,  # Handled above
                )
            else:
                sd_model = self.get_sd_generator()
                # Attach adapter if specified
                if adapter_name:
                    adapter_path = REPO_ROOT / "experiments" / "image_generation" / "adapters" / adapter_name
                    if adapter_path.exists():
                        sd_model.load_lora_adapter(str(adapter_path))
                raw_img, meta = sd_model.generate(
                    prompt=active_prompt,
                    negative_prompt=negative_prompt,
                    num_inference_steps=eff_steps,
                    guidance_scale=eff_cfg,
                    width=eff_width,
                    height=eff_height,
                    seed=seed,
                    adapter_enabled=bool(adapter_name),
                    adapter_scale=adapter_scale,
                )

            duration = time.perf_counter() - t0

            # 1. Save Image
            raw_img.save(str(output_path))

            # 2. Verify Output File Exists & Can Be Opened
            if not output_path.exists() or output_path.stat().st_size == 0:
                raise RuntimeError(f"Generated image failed verification: file missing or empty at {output_path}")

            with Image.open(str(output_path)) as img_check:
                img_check.verify()
                verified_w, verified_h = img_check.size
                verified_fmt = img_check.format

            # 3. Save JSON Metadata
            payload = {
                "service": "SAM Image Intelligence",
                "engine": eff_engine,
                "original_prompt": prompt,
                "final_prompt": active_prompt,
                "negative_prompt": negative_prompt,
                "photorealism_mode": photorealism_mode,
                "dimensions": [verified_w, verified_h],
                "format": verified_fmt,
                "steps": eff_steps,
                "guidance_scale": eff_cfg,
                "seed": seed,
                "duration_seconds": round(duration, 2),
                "lease_id": lease.lease_id,
                "output_image": str(output_path.resolve()),
                "timestamp": timestamp,
            }
            meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

            _log.info(
                "[ImageService] Successfully generated %dx%d image via %s in %.2fs at %s",
                verified_w, verified_h, eff_engine, duration, output_path.name
            )

            return {
                "status": "success",
                "image_path": str(output_path.resolve()),
                "metadata_path": str(meta_path.resolve()),
                "engine": eff_engine,
                "dimensions": [verified_w, verified_h],
                "duration_seconds": round(duration, 2),
                "seed": seed,
                "final_prompt": active_prompt,
            }

    @staticmethod
    def _has_inprocess_diffusers() -> bool:
        import importlib.util
        return (
            importlib.util.find_spec("diffusers") is not None
            and importlib.util.find_spec("torch") is not None
        )

    @staticmethod
    def _evict_ollama_before_gpu() -> None:
        import os
        import urllib.request
        base = os.environ.get("SAM_LLM_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        for model in ("qwen2.5:7b", "qwen2.5:3b-instruct", "deepseek-coder-v2:latest"):
            try:
                payload = json.dumps({"model": model, "keep_alive": 0}).encode("utf-8")
                req = urllib.request.Request(
                    f"{base}/api/generate",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=1.5):
                    pass
            except Exception:
                pass

    def _generate_via_venv(self, *, venv_py: Path, **params: Any) -> Dict[str, Any]:
        """Run ImageGenerationService.generate inside experiments/image_generation/.venv."""
        import subprocess
        self._evict_ollama_before_gpu()
        worker_cmd = [str(venv_py), str(Path(__file__).resolve()), "--worker"]
        _log.info("[ImageService] Delegating %s generation to image_generation venv", params.get("engine"))
        proc = subprocess.run(
            worker_cmd,
            input=json.dumps(params),
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
            timeout=600,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Image worker failed (code {proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
            )
        # Parse last JSON line from stdout
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        if not lines:
            raise RuntimeError("Image worker produced no output.")
        result = json.loads(lines[-1])
        img_path = Path(result["image_path"])
        if not img_path.exists() or img_path.stat().st_size == 0:
            raise RuntimeError(f"Generated image missing or empty at {img_path}")
        with Image.open(str(img_path)) as img_check:
            img_check.verify()
        return result

    async def async_generate(self, **kwargs) -> Dict[str, Any]:
        """Asynchronous execution wrapper running the generation in a worker thread."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, lambda: self.generate(**kwargs))


# Singleton access
image_generation_service = ImageGenerationService.get_instance()


if __name__ == "__main__":
    if "--worker" in sys.argv:
        raw_in = sys.stdin.read()
        payload = json.loads(raw_in) if raw_in.strip() else {}
        res = image_generation_service.generate(**payload)
        print(json.dumps(res))
