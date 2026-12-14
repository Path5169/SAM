"""
SAM Image Intelligence — Local Playground Web Application (v2)

A comprehensive, local-only web interface for evaluating SAM's image-generation capabilities.
Runs strictly on 127.0.0.1:7860. No external network connections, telemetry, or cloud APIs.

Features:
- Dynamic Adapter Selection: Base SD 1.5, Pilot-001 (r=8), and v2 Adapter (r=16, 120 samples)
- Dynamic Adapter Enable/Disable toggle and Strength slider (0.0 to 1.0)
- Prompt Intelligence & Token Budgeting: CLIP token counter and truncation warnings (>75 tokens)
- Controlled Comparison Mode: Side-by-side evaluation with identical seeds
- Integrated Human Evaluation & Feedback System: 5-point qualitative scoring & preferences
- Live Gallery & History viewer with metadata inspector
- Real-time Hardware & VRAM telemetry monitor with Ollama memory management
"""

import os
import sys
import time
import json
import traceback
from pathlib import Path
from typing import Optional, Tuple, Dict, List, Any
from PIL import Image

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import gradio as gr
import torch
import psutil

from experiments.image_generation.inference.generate import (
    SAMImageGenerator,
    unload_ollama_if_running,
    get_vram_usage_mb,
    get_peak_vram_mb,
    get_system_ram_usage_mb,
)
from experiments.image_generation.inference.prompt_processor import SAMPromptProcessor
from experiments.image_generation.inference.prompt_director import SAMPromptDirector
from experiments.image_generation.inference.hires_pipeline import SAMHiResPipeline
from experiments.image_generation.inference.flux_generator import SAMFluxEngine
from experiments.image_generation.evaluation.feedback_collector import SAMFeedbackCollector


# Configuration defaults
DEFAULT_MODEL = "runwayml/stable-diffusion-v1-5"
ADAPTERS_DIR = Path("experiments/image_generation/adapters")
OUTPUT_DIR = Path("experiments/image_generation/outputs/playground")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Global instances
GENERATOR: Optional[SAMImageGenerator] = None
HIRES_PIPELINE: Optional[SAMHiResPipeline] = None
FLUX_ENGINE: Optional[SAMFluxEngine] = None
PROMPT_PROCESSOR = SAMPromptProcessor()
PROMPT_DIRECTOR = SAMPromptDirector()
FEEDBACK_COLLECTOR = SAMFeedbackCollector()


def get_or_load_flux_engine() -> SAMFluxEngine:
    global FLUX_ENGINE, GENERATOR, HIRES_PIPELINE
    if FLUX_ENGINE is None:
        if GENERATOR is not None:
            print("[*] Playground: Unloading SD 1.5 to allocate memory for FLUX...")
            try:
                GENERATOR.unload_pipeline()
            except Exception:
                pass
            GENERATOR = None
            HIRES_PIPELINE = None
            torch.cuda.empty_cache()
        FLUX_ENGINE = SAMFluxEngine()
    return FLUX_ENGINE


def get_or_load_hires_pipeline() -> SAMHiResPipeline:
    global HIRES_PIPELINE
    if HIRES_PIPELINE is None:
        gen = get_or_load_generator()
        HIRES_PIPELINE = SAMHiResPipeline(base_generator=gen)
    return HIRES_PIPELINE


def expand_prompt_action(prompt: str, mode_choice: str, style_name: str) -> Tuple[str, str, str]:
    if not prompt or not prompt.strip():
        return prompt, "", "⚠️ Please enter a prompt first."

    mode_key = "llm" if "LLM" in mode_choice else "heuristic"
    style_map = {
        "Auto-Detect": None,
        "Photorealistic": "photorealistic",
        "Cinematic Film Still": "cinematic",
        "Studio Portrait": "portrait",
        "Sci-Fi / Cyberpunk": "scifi_cyberpunk",
        "Macro Detail": "macro",
        "Architectural": "architectural",
    }
    style_key = style_map.get(style_name)

    try:
        exp_prompt, neg_prompt, telemetry = PROMPT_DIRECTOR.direct(
            prompt.strip(), mode=mode_key, style=style_key
        )
        tokens = PROMPT_PROCESSOR.analyze_tokens(exp_prompt)
        badge = f"✨ **Prompt Director ({telemetry['mode'].upper()})**: {tokens['total_tokens_with_special']} CLIP Tokens | Domain: `{telemetry.get('detected_domain', 'general')}`"
        return exp_prompt, neg_prompt, badge
    except Exception as e:
        return prompt, "", f"⚠️ Expansion failed: {str(e)}"


def discover_available_adapters() -> Dict[str, Optional[str]]:
    """Discovers available LoRA adapters in the adapters directory."""
    adapters: Dict[str, Optional[str]] = {
        "None (Base Stable Diffusion 1.5)": None
    }
    if ADAPTERS_DIR.exists():
        for item in sorted(ADAPTERS_DIR.iterdir()):
            if item.is_dir() and (item / "adapter_model.safetensors").exists() or (item / "adapter_config.json").exists():
                display_name = item.name
                if "v2" in item.name.lower():
                    display_name = f"SAM-Image-LoRA-v2 (r=16, 120 samples)"
                elif "pilot" in item.name.lower():
                    display_name = f"SAM-Image-LoRA-Pilot-001 (r=8, 12 samples)"
                adapters[display_name] = str(item)
    return adapters


def get_or_load_generator() -> SAMImageGenerator:
    global GENERATOR, FLUX_ENGINE
    if GENERATOR is None:
        if FLUX_ENGINE is not None:
            print("[*] Playground: Unloading FLUX.1 to allocate memory for SD 1.5...")
            try:
                FLUX_ENGINE.unload_pipeline()
            except Exception as e:
                print(f"[!] Warning unloading FLUX: {e}")
            FLUX_ENGINE = None
            torch.cuda.empty_cache()
        print("[*] Playground: Initializing SAM Image Generator...")
        unload_ollama_if_running()
        gen = SAMImageGenerator(base_model_id=DEFAULT_MODEL)
        gen.load_pipeline()
        GENERATOR = gen
    return GENERATOR


def get_hardware_status() -> Dict[str, Any]:
    gpu_name = "N/A"
    vram_alloc = 0.0
    vram_reserved = 0.0
    vram_total = 0.0

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_alloc = torch.cuda.memory_allocated() / (1024 * 1024)
        vram_reserved = torch.cuda.memory_reserved() / (1024 * 1024)
        vram_total = torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)

    ram = psutil.virtual_memory()
    ram_used_gb = (ram.total - ram.available) / (1024**3)
    ram_total_gb = ram.total / (1024**3)

    active_adapter_display = "None"
    if GENERATOR and GENERATOR.adapter_loaded:
        active_adapter_display = GENERATOR.active_adapter_path or GENERATOR.adapter_name

    return {
        "GPU": gpu_name,
        "VRAM Allocated (MB)": round(vram_alloc, 1),
        "VRAM Reserved (MB)": round(vram_reserved, 1),
        "VRAM Total (MB)": round(vram_total, 1),
        "System RAM Used (GB)": f"{ram_used_gb:.1f} / {ram_total_gb:.1f}",
        "Active LoRA": active_adapter_display,
    }


def parse_resolution(res_str: str) -> Tuple[int, int]:
    mapping = {
        "512x512 (Native 1:1)": (512, 512),
        "512x768 (Portrait 2:3)": (512, 768),
        "768x512 (Landscape 3:2)": (768, 512),
        "768x768 (FLUX 1:1 Fast)": (768, 768),
        "1024x1024 (FLUX 1:1 HD Precision)": (1024, 1024),
    }
    return mapping.get(res_str, (512, 512))


def analyze_prompt_live(prompt_text: str, neg_prompt_text: str) -> str:
    """Provides instant token budget and truncation feedback for the UI."""
    if not prompt_text or not prompt_text.strip():
        return "Enter a prompt to inspect token budget."

    analysis = PROMPT_PROCESSOR.process_prompt(prompt_text.strip(), neg_prompt_text.strip())
    tokens = analysis["token_count"]
    truncated = analysis["truncated"]
    subject = analysis.get("primary_subject") or "General"
    spatial = analysis.get("spatial_keywords") or []

    if truncated:
        badge = (
            f"⚠️ **CLIP Token Warning: {tokens}/75 usable tokens (TRUNCATED)**\n\n"
            f"> [!WARNING]\n"
            f"> Instructions beyond token 75 are silently discarded by the CLIP text encoder!\n\n"
            f"**Primary Subject:** `{subject}` | **Spatial Keywords:** `{', '.join(spatial) if spatial else 'None'}`"
        )
    else:
        badge = (
            f"✅ **CLIP Token Budget: {tokens}/75 tokens (Safe)**\n\n"
            f"**Primary Subject:** `{subject}` | **Spatial Anchors:** `{', '.join(spatial) if spatial else 'None'}`"
        )
    return badge


def generate_single_image(
    prompt: str,
    negative_prompt: str,
    model_arch: str,
    selected_adapter_name: str,
    enable_adapter: bool,
    adapter_scale: float,
    enable_preprocessing: bool,
    enable_director: bool,
    director_mode: str,
    director_style: str,
    enable_hires: bool,
    hires_denoise: float,
    resolution_str: str,
    steps: int,
    cfg: float,
    seed_input: int,
    random_seed: bool,
    progress=gr.Progress(track_tqdm=True),
):
    if not prompt or not prompt.strip():
        raise gr.Error("Please enter a prompt before generating.")

    width, height = parse_resolution(resolution_str)
    seed = -1 if random_seed else int(seed_input)

    timestamp_str = time.strftime("%Y%m%d_%H%M%S")
    output_filename = f"gen_{timestamp_str}.png"
    output_path = OUTPUT_DIR / output_filename

    active_prompt = prompt.strip()
    active_negative = negative_prompt.strip() if negative_prompt else "blurry, low quality, distorted, deformed, watermark"
    director_info = None

    # 1. Prompt Director Expansion (DALL-E 3 Mode)
    if enable_director:
        mode_key = "llm" if "LLM" in director_mode else "heuristic"
        style_map = {
            "Auto-Detect": None,
            "Photorealistic": "photorealistic",
            "Cinematic Film Still": "cinematic",
            "Studio Portrait": "portrait",
            "Sci-Fi / Cyberpunk": "scifi_cyberpunk",
            "Macro Detail": "macro",
            "Architectural": "architectural",
        }
        active_prompt, auto_neg, director_info = PROMPT_DIRECTOR.direct(
            active_prompt, mode=mode_key, style=style_map.get(director_style)
        )
        if not negative_prompt or not negative_prompt.strip():
            active_negative = auto_neg

    # 2. Token Budgeting
    analysis_info = None
    if enable_preprocessing and "FLUX" not in model_arch:
        analysis_info = PROMPT_PROCESSOR.process_prompt(active_prompt, active_negative)

    try:
        # A. Next-Gen Flow Transformer Architecture (FLUX.1 [schnell] 12B)
        if "FLUX" in model_arch:
            flux_engine = get_or_load_flux_engine()
            flux_w, flux_h = width, height
            if flux_w < 768 and flux_h < 768:
                flux_w, flux_h = 768, 768
            flux_steps = int(steps)
            if flux_steps > 12:
                flux_steps = 4
            flux_cfg = float(cfg)
            if flux_cfg > 2.0:
                flux_cfg = 0.0

            img, flux_meta = flux_engine.generate(
                prompt=active_prompt,
                seed=seed,
                steps=flux_steps,
                guidance_scale=flux_cfg,
                width=flux_w,
                height=flux_h,
                expand_prompt=False,  # Already directed above if enabled
            )
            img.save(str(output_path))
            flux_meta["saved_file"] = str(output_path.resolve())
            if director_info:
                flux_meta["prompt_director"] = director_info
            meta_path = output_path.with_suffix(".json")
            meta_path.write_text(json.dumps(flux_meta, indent=2), encoding="utf-8")

            status_msg = (
                f"✓ FLUX.1 [schnell] (12B Flow Transformer) generated in {flux_meta['duration_seconds']}s | "
                f"Peak VRAM: {flux_meta['peak_vram_allocated_mb']} MB | Seed: {flux_meta['seed']}"
            )
            return img, flux_meta, status_msg, str(output_path.resolve())

        # B. Two-Stage Hi-Res Fix Generation (1024x1024) OR Standard Generation
        if enable_hires:
            hires_pipe = get_or_load_hires_pipeline()
            hires_scale = 2.0 if width == 512 and height == 512 else 1.5
            adapter_target = selected_adapter_name if enable_adapter else None
            final_img, s1_img, hires_meta = hires_pipe.generate_precision(
                prompt=active_prompt,
                negative_prompt=active_negative,
                use_prompt_director=False,  # Handled above
                enable_hires=True,
                hires_scale=hires_scale,
                denoising_strength=float(hires_denoise),
                base_steps=int(steps),
                hires_steps=max(12, int(steps * 0.6)),
                guidance_scale=float(cfg),
                seed=seed,
                adapter_name=adapter_target,
                adapter_scale=float(adapter_scale),
                output_dir=str(OUTPUT_DIR),
            )
            img = final_img
            out_w, out_h = img.size
            telemetry = {
                "prompt": active_prompt,
                "negative_prompt": active_negative,
                "seed": hires_meta["seed"],
                "steps": f"{steps} (base) + {hires_meta['hires_steps']} (hi-res)",
                "cfg": cfg,
                "resolution": f"{out_w}x{out_h} (Hi-Res 1024x1024)",
                "adapter": selected_adapter_name if enable_adapter else "Disabled (Base SD 1.5)",
                "adapter_strength": adapter_scale if enable_adapter else 0.0,
                "stage1_time_seconds": hires_meta["stage1_time_sec"],
                "stage2_time_seconds": hires_meta["stage2_time_sec"],
                "total_time_seconds": hires_meta["total_time_sec"],
                "peak_vram_mb": hires_meta["peak_vram_mb"],
                "saved_file": hires_meta["output_path"],
            }
            if director_info:
                telemetry["prompt_director"] = director_info
            status_msg = (
                f"✓ 1024x1024 Hi-Res Output in {hires_meta['total_time_sec']}s "
                f"(Stage 1: {hires_meta['stage1_time_sec']}s | Stage 2: {hires_meta['stage2_time_sec']}s) | "
                f"Peak VRAM: {hires_meta['peak_vram_mb']} MB"
            )
            return img, telemetry, status_msg, str(hires_meta["output_path"])
        else:
            # Standard generation
            gen = get_or_load_generator()
            adapters_map = discover_available_adapters()
            target_adapter_path = adapters_map.get(selected_adapter_name)

            if target_adapter_path and enable_adapter and float(adapter_scale) > 0.0:
                if gen.active_adapter_path != target_adapter_path:
                    gen.unload_lora_adapter()
                    gen.load_lora_adapter(target_adapter_path, adapter_name="user_lora")
                gen.set_adapter_state(enabled=True, scale=float(adapter_scale))
            else:
                gen.set_adapter_state(enabled=False)

            res = gen.generate(
                prompt=active_prompt,
                negative_prompt=active_negative,
                num_inference_steps=int(steps),
                guidance_scale=float(cfg),
                width=width,
                height=height,
                seed=seed,
                save_output=True,
                output_path=str(output_path),
            )
            img = res["image"]
            telemetry = {
                "prompt": active_prompt,
                "negative_prompt": active_negative,
                "seed": res["seed"],
                "steps": res["steps"],
                "cfg": res["guidance_scale"],
                "resolution": f"{width}x{height}",
                "adapter": selected_adapter_name if enable_adapter else "Disabled (Base SD 1.5)",
                "adapter_strength": adapter_scale if enable_adapter else 0.0,
                "generation_time_seconds": res["generation_time_seconds"],
                "peak_vram_mb": res["peak_vram_mb"],
                "saved_file": str(output_path.resolve()),
            }
            if director_info:
                telemetry["prompt_director"] = director_info
            if analysis_info:
                telemetry["clip_tokens"] = analysis_info["token_count"]
                telemetry["truncated"] = analysis_info["truncated"]

            status_msg = f"✓ Generated in {res['generation_time_seconds']}s | Peak VRAM: {res['peak_vram_mb']} MB | Seed: {res['seed']}"
            return img, telemetry, status_msg, str(output_path.resolve())
    except Exception as e:
        traceback.print_exc()
        raise gr.Error(f"Generation error: {str(e)}")


def generate_comparison_mode(
    prompt: str,
    negative_prompt: str,
    compare_adapter_name: str,
    adapter_scale: float,
    resolution_str: str,
    steps: int,
    cfg: float,
    seed_input: int,
    random_seed: bool,
    progress=gr.Progress(track_tqdm=True),
):
    if not prompt or not prompt.strip():
        raise gr.Error("Please enter a prompt before generating.")

    width, height = parse_resolution(resolution_str)
    seed = -1 if random_seed else int(seed_input)

    timestamp_str = time.strftime("%Y%m%d_%H%M%S")
    prefix = f"comp_{timestamp_str}"
    comp_dir = OUTPUT_DIR / "comparisons"

    try:
        # Check if comparing against FLUX.1 [schnell]
        if "FLUX" in compare_adapter_name:
            gen = get_or_load_generator()
            gen.set_adapter_state(enabled=False)
            base_res = gen.generate(
                prompt=prompt.strip(),
                negative_prompt=negative_prompt.strip(),
                num_inference_steps=int(steps),
                guidance_scale=float(cfg),
                width=512,
                height=512,
                seed=seed,
                save_output=False,
            )
            base_img = base_res["image"]
            base_time = base_res["generation_time_seconds"]
            base_vram = base_res["peak_vram_mb"]

            # Unload SD 1.5 to guarantee clean VRAM for FLUX
            try:
                gen.unload_pipeline()
            except Exception:
                pass
            global GENERATOR
            GENERATOR = None
            torch.cuda.empty_cache()

            flux_engine = get_or_load_flux_engine()
            flux_img, flux_meta = flux_engine.generate(
                prompt=prompt.strip(),
                seed=seed,
                steps=4,
                guidance_scale=0.0,
                width=768,
                height=768,
                expand_prompt=True,
            )
            flux_time = flux_meta["duration_seconds"]
            flux_vram = flux_meta["peak_vram_allocated_mb"]

            # Composite side-by-side (768x768 each)
            base_resized = base_img.resize((768, 768), Image.Resampling.LANCZOS)
            grid_img = Image.new("RGB", (1536, 768))
            grid_img.paste(base_resized, (0, 0))
            grid_img.paste(flux_img, (768, 0))

            comp_dir.mkdir(parents=True, exist_ok=True)
            comp_path = comp_dir / f"{prefix}_sd_vs_flux.png"
            grid_img.save(str(comp_path))

            comparison_telemetry = {
                "prompt": prompt,
                "seed": seed,
                "resolution": "512x512 (SD) vs 768x768 (FLUX)",
                "base_model": "Stable Diffusion 1.5 (860M UNet)",
                "compared_model": "FLUX.1 [schnell] (12B Flow Transformer)",
                "base_time_seconds": base_time,
                "flux_time_seconds": flux_time,
                "base_peak_vram_mb": base_vram,
                "flux_peak_vram_mb": flux_vram,
                "saved_comparison": str(comp_path.resolve()),
            }

            status_msg = (
                f"✓ Architecture Comparison Complete | SD 1.5: {base_time}s | "
                f"FLUX.1 [schnell]: {flux_time}s | Seed: {seed}"
            )
            return grid_img, base_img, flux_img, comparison_telemetry, status_msg, str(comp_path.resolve())

        gen = get_or_load_generator()
        adapters_map = discover_available_adapters()
        target_adapter_path = adapters_map.get(compare_adapter_name)

        if not target_adapter_path or not Path(target_adapter_path).exists():
            raise gr.Error(f"Selected adapter not found: {compare_adapter_name}")

        if gen.active_adapter_path != target_adapter_path:
            gen.unload_lora_adapter()
            gen.load_lora_adapter(target_adapter_path, adapter_name="comp_lora")

        base_res, adapter_res, grid_img = gen.generate_comparison(
            prompt=prompt.strip(),
            negative_prompt=negative_prompt.strip(),
            num_inference_steps=int(steps),
            guidance_scale=float(cfg),
            width=width,
            height=height,
            seed=seed,
            adapter_scale=float(adapter_scale),
            output_dir=str(comp_dir),
            filename_prefix=prefix,
        )

        comparison_telemetry = {
            "prompt": prompt,
            "seed": base_res["seed"],
            "resolution": f"{width}x{height}",
            "steps": steps,
            "cfg": cfg,
            "compared_adapter": compare_adapter_name,
            "adapter_strength": adapter_scale,
            "base_time_seconds": base_res["generation_time_seconds"],
            "adapter_time_seconds": adapter_res["generation_time_seconds"],
            "base_peak_vram_mb": base_res["peak_vram_mb"],
            "adapter_peak_vram_mb": adapter_res["peak_vram_mb"],
            "saved_comparison": str((comp_dir / f"{prefix}_side_by_side.png").resolve()),
        }

        status_msg = (
            f"✓ Comparison Complete | Base: {base_res['generation_time_seconds']}s | "
            f"Adapter: {adapter_res['generation_time_seconds']}s | Seed: {base_res['seed']}"
        )
        return grid_img, base_res["image"], adapter_res["image"], comparison_telemetry, status_msg, str((comp_dir / f"{prefix}_side_by_side.png").resolve())
    except Exception as e:
        traceback.print_exc()
        raise gr.Error(f"Comparison error: {str(e)}")


def submit_human_feedback(
    prompt: str,
    model_variant: str,
    image_path: str,
    adherence: int,
    composition: int,
    realism: int,
    detail: int,
    lighting: int,
    overall: int,
    preferred_variant: str,
    comments: str,
) -> Tuple[str, str]:
    if not prompt or not prompt.strip():
        return "⚠️ Error: Please generate an image first before submitting feedback.", ""

    record = FEEDBACK_COLLECTOR.record_rating(
        prompt=prompt.strip(),
        model_variant=model_variant,
        image_path=image_path,
        adherence_score=adherence,
        composition_score=composition,
        realism_score=realism,
        detail_score=detail,
        lighting_score=lighting,
        overall_score=overall,
        preference_choice=preferred_variant,
        notes=comments,
    )

    summary = FEEDBACK_COLLECTOR.get_summary()
    status = f"✅ Rating successfully saved! Composite Score: {record['composite_mean']}/5.0 (Total Reviews: {summary['total_reviews']})"
    summary_markdown = format_summary_markdown(summary)
    return status, summary_markdown


def format_summary_markdown(summary: Dict[str, Any]) -> str:
    total = summary.get("total_reviews", 0)
    if total == 0:
        return "*No human evaluations recorded yet.*"

    md = f"### 📈 Evaluation Summary ({total} Human Reviews Logged)\n\n"
    md += "| Model Variant | Reviews | Adherence | Composition | Realism | Detail | Lighting | Overall |\n"
    md += "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n"
    for var, scores in summary.get("variants", {}).items():
        md += (
            f"| **{var}** | {scores['sample_count']} | {scores['adherence']:.2f} | "
            f"{scores['composition']:.2f} | {scores['realism']:.2f} | {scores['detail']:.2f} | "
            f"{scores['lighting']:.2f} | **{scores['overall']:.2f}** |\n"
        )
    return md


def load_gallery():
    """Retrieves list of past images and formatted captions for the gallery."""
    entries = SAMImageGenerator.get_gallery_images("experiments/image_generation/outputs", limit=40)
    gallery_items = []
    for e in entries:
        caption = f"Seed {e['seed']} | {e['prompt'][:60]}... ({e['time_sec']}s)"
        gallery_items.append((e["path"], caption))
    return gallery_items


def build_app() -> Tuple[gr.Blocks, str]:
    custom_css = """
    .gradio-container { max-width: 1350px !important; margin: 0 auto !important; }
    .header-box { background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%); padding: 22px; border-radius: 12px; margin-bottom: 20px; border: 1px solid #334155; }
    .header-title { font-size: 26px; font-weight: 700; color: #f8fafc; margin-bottom: 6px; }
    .header-subtitle { font-size: 14px; color: #94a3b8; }
    .status-badge { background-color: #0369a1; color: #e0f2fe; padding: 5px 12px; border-radius: 6px; font-weight: 600; font-size: 12px; }
    .card-panel { background: #18181b; padding: 14px; border-radius: 8px; border: 1px solid #27272a; margin-top: 10px; }
    """

    with gr.Blocks(title="SAM Image Intelligence Playground") as app:
        gr.HTML("""
        <div class="header-box">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div>
                    <div class="header-title">🎨 SAM Image Intelligence — Local Playground & Evaluation Suite</div>
                    <div class="header-subtitle">Foundation: Stable Diffusion 1.5 | Multi-Adapter Support (Pilot-001 & v2) | RTX 4050 6GB Laptop GPU</div>
                </div>
                <div>
                    <span class="status-badge">100% LOCAL & PRIVATE</span>
                </div>
            </div>
        </div>
        """)

        adapters_map = discover_available_adapters()
        adapter_choices = list(adapters_map.keys())
        default_choice = adapter_choices[1] if len(adapter_choices) > 1 else adapter_choices[0]

        with gr.Tabs() as tabs:
            # -------------------------------------------------------------
            # TAB 1: INTERACTIVE PLAYGROUND
            # -------------------------------------------------------------
            with gr.Tab("✨ Interactive Playground"):
                with gr.Row():
                    # Left column: Controls
                    with gr.Column(scale=5):
                        single_model_arch = gr.Radio(
                            choices=[
                                "Stable Diffusion 1.5 + LoRA (Fast ~8s, 512px / Hi-Res)",
                                "FLUX.1 [schnell] (12B Flow Transformer, SOTA Precision ~60s, 768-1024px)",
                            ],
                            value="Stable Diffusion 1.5 + LoRA (Fast ~8s, 512px / Hi-Res)",
                            label="⚡ Model Architecture Engine",
                        )

                        single_prompt = gr.Textbox(
                            label="Prompt",
                            placeholder="Describe the image you want to generate in detail...",
                            lines=3,
                            value="cinematic concept art of a futuristic autonomous laboratory, sleek holographic interfaces, glowing amber and cyan lighting, atmospheric volumetrics, 8k resolution, highly detailed",
                        )
                        single_token_badge = gr.Markdown("Tokens: Ready.")
                        single_neg_prompt = gr.Textbox(
                            label="Negative Prompt",
                            placeholder="Elements to avoid...",
                            lines=2,
                            value="blurry, low quality, distorted, deformed, mutated, text, watermark, bad anatomy",
                        )

                        single_prompt.change(
                            fn=analyze_prompt_live,
                            inputs=[single_prompt, single_neg_prompt],
                            outputs=[single_token_badge],
                        )

                        # ✨ SAM Prompt Director (ChatGPT / DALL-E 3 Mode)
                        with gr.Accordion("✨ SAM Prompt Director (ChatGPT / DALL-E 3 Mode)", open=True):
                            gr.Markdown(
                                "Automatically upgrades simple prompts into hyper-detailed, photorealistic, "
                                "optically-grounded instructions specifying lens, lighting, composition, and micro-textures."
                            )
                            with gr.Row():
                                single_enable_director = gr.Checkbox(
                                    label="✨ Enable Prompt Director",
                                    value=True,
                                    scale=1,
                                )
                                single_director_mode = gr.Radio(
                                    choices=["Heuristic (Instant <5ms)", "Local LLM (Deep Creative)"],
                                    value="Heuristic (Instant <5ms)",
                                    label="Director Engine",
                                    scale=2,
                                )
                            with gr.Row():
                                single_director_style = gr.Dropdown(
                                    choices=[
                                        "Auto-Detect",
                                        "Photorealistic",
                                        "Cinematic Film Still",
                                        "Studio Portrait",
                                        "Sci-Fi / Cyberpunk",
                                        "Macro Detail",
                                        "Architectural",
                                    ],
                                    value="Auto-Detect",
                                    label="Cinematic Style",
                                    scale=2,
                                )
                                single_expand_btn = gr.Button("🪄 Expand Prompt Now", variant="secondary", scale=1)
                            single_director_status = gr.Markdown("")

                            single_expand_btn.click(
                                fn=expand_prompt_action,
                                inputs=[single_prompt, single_director_mode, single_director_style],
                                outputs=[single_prompt, single_neg_prompt, single_director_status],
                            )

                        with gr.Group():
                            single_adapter_select = gr.Dropdown(
                                label="Select Model / Adapter",
                                choices=adapter_choices,
                                value=default_choice,
                            )
                            with gr.Row():
                                single_enable_adapter = gr.Checkbox(
                                    label="Enable LoRA Adapter",
                                    value=True,
                                    scale=1,
                                )
                                single_adapter_scale = gr.Slider(
                                    label="Adapter Strength",
                                    minimum=0.0,
                                    maximum=1.0,
                                    step=0.05,
                                    value=0.85,
                                    scale=2,
                                )

                        single_enable_preproc = gr.Checkbox(
                            label="🛡️ Enable Prompt Preprocessing & Token Budgeting",
                            value=True,
                        )

                        with gr.Accordion("⚙️ Generation Parameters", open=True):
                            single_res = gr.Dropdown(
                                label="Resolution",
                                choices=[
                                    "512x512 (Native 1:1)",
                                    "512x768 (Portrait 2:3)",
                                    "768x512 (Landscape 3:2)",
                                    "768x768 (FLUX 1:1 Fast)",
                                    "1024x1024 (FLUX 1:1 HD Precision)",
                                ],
                                value="512x512 (Native 1:1)",
                            )
                            with gr.Row():
                                single_enable_hires = gr.Checkbox(
                                    label="🔍 Hi-Res Fix (1024x1024 Precision Latent Upscale)",
                                    value=False,
                                    scale=2,
                                )
                                single_hires_denoise = gr.Slider(
                                    label="Hi-Res Denoise Strength",
                                    minimum=0.25,
                                    maximum=0.60,
                                    step=0.05,
                                    value=0.40,
                                    scale=2,
                                )
                            with gr.Row():
                                single_steps = gr.Slider(
                                    label="Inference Steps",
                                    minimum=1,
                                    maximum=50,
                                    step=1,
                                    value=25,
                                )
                                single_cfg = gr.Slider(
                                    label="Guidance Scale (CFG)",
                                    minimum=0.0,
                                    maximum=15.0,
                                    step=0.5,
                                    value=7.5,
                                )
                            with gr.Row():
                                single_seed = gr.Number(
                                    label="Seed",
                                    value=42,
                                    precision=0,
                                    scale=2,
                                )
                                single_rand_seed = gr.Checkbox(
                                    label="🎲 Random Seed",
                                    value=False,
                                    scale=1,
                                )

                        def on_model_arch_change(arch: str):
                            if "FLUX" in arch:
                                return (
                                    gr.update(value="768x768 (FLUX 1:1 Fast)"),
                                    gr.update(value=4, label="FLUX DiT Steps (Optimal: 4)"),
                                    gr.update(value=0.0, label="FLUX Guidance Scale (Optimal: 0.0)"),
                                    gr.update(interactive=False),
                                    gr.update(interactive=False),
                                    gr.update(interactive=False),
                                    gr.update(interactive=False),
                                )
                            else:
                                return (
                                    gr.update(value="512x512 (Native 1:1)"),
                                    gr.update(value=25, label="Inference Steps"),
                                    gr.update(value=7.5, label="Guidance Scale (CFG)"),
                                    gr.update(interactive=True),
                                    gr.update(interactive=True),
                                    gr.update(interactive=True),
                                    gr.update(interactive=True),
                                )

                        single_model_arch.change(
                            fn=on_model_arch_change,
                            inputs=[single_model_arch],
                            outputs=[
                                single_res,
                                single_steps,
                                single_cfg,
                                single_adapter_select,
                                single_enable_adapter,
                                single_adapter_scale,
                                single_enable_hires,
                            ],
                        )

                        single_gen_btn = gr.Button("🚀 Generate Image", variant="primary", size="lg")
                        single_status = gr.Markdown("Ready to generate.")
                        single_last_filepath = gr.Textbox(visible=False)

                    # Right column: Output & Telemetry
                    with gr.Column(scale=6):
                        single_output_img = gr.Image(label="Generated Output", type="pil", interactive=False)
                        with gr.Accordion("📊 Generation Telemetry & Metadata", open=True):
                            single_telemetry_json = gr.JSON(label="Telemetry")

                        # Qualitative Human Feedback Accordion
                        with gr.Accordion("⭐ Rate this Generation (Human Feedback)", open=False):
                            gr.Markdown("Provide structured feedback to improve SAM's image precision:")
                            with gr.Row():
                                fb_adherence = gr.Slider(1, 5, value=4, step=1, label="Prompt Adherence")
                                fb_composition = gr.Slider(1, 5, value=4, step=1, label="Composition")
                                fb_realism = gr.Slider(1, 5, value=4, step=1, label="Photorealism")
                            with gr.Row():
                                fb_detail = gr.Slider(1, 5, value=4, step=1, label="Fine Detail")
                                fb_lighting = gr.Slider(1, 5, value=4, step=1, label="Lighting & Texture")
                                fb_overall = gr.Slider(1, 5, value=4, step=1, label="Overall Aesthetic")
                            fb_comments = gr.Textbox(label="Reviewer Notes / Anomalies Observed", placeholder="e.g. Clean lighting on metal, slight distortion on background text...", lines=2)
                            fb_submit_btn = gr.Button("💾 Submit Human Rating", variant="secondary")
                            fb_status_msg = gr.Markdown("")

                # Wire single generation event
                single_gen_btn.click(
                    fn=generate_single_image,
                    inputs=[
                        single_prompt,
                        single_neg_prompt,
                        single_model_arch,
                        single_adapter_select,
                        single_enable_adapter,
                        single_adapter_scale,
                        single_enable_preproc,
                        single_enable_director,
                        single_director_mode,
                        single_director_style,
                        single_enable_hires,
                        single_hires_denoise,
                        single_res,
                        single_steps,
                        single_cfg,
                        single_seed,
                        single_rand_seed,
                    ],
                    outputs=[single_output_img, single_telemetry_json, single_status, single_last_filepath],
                )

                # Wire feedback submission
                fb_submit_btn.click(
                    fn=submit_human_feedback,
                    inputs=[
                        single_prompt,
                        single_adapter_select,
                        single_last_filepath,
                        fb_adherence,
                        fb_composition,
                        fb_realism,
                        fb_detail,
                        fb_lighting,
                        fb_overall,
                        single_adapter_select,
                        fb_comments,
                    ],
                    outputs=[fb_status_msg, single_status],
                )

            # -------------------------------------------------------------
            # TAB 2: CONTROLLED COMPARISON
            # -------------------------------------------------------------
            with gr.Tab("⚖️ Controlled Comparison"):
                gr.Markdown(
                    "**Controlled side-by-side comparison**: Generates one Base SD 1.5 image and one LoRA Adapter image "
                    "under identical seeds and parameters, displaying both together."
                )
                with gr.Row():
                    with gr.Column(scale=5):
                        comp_prompt = gr.Textbox(
                            label="Prompt",
                            placeholder="Prompt to evaluate across both models...",
                            lines=3,
                            value="close-up portrait photograph of an elderly Mediterranean fisherman with deep weathered laugh lines, gray beard, wearing a woolen cable-knit sweater, warm directional sunset lighting, shallow depth of field, natural skin texture",
                        )
                        comp_token_badge = gr.Markdown("Tokens: Ready.")
                        comp_neg_prompt = gr.Textbox(
                            label="Negative Prompt",
                            lines=2,
                            value="blurry, distorted, deformed eyes, extra limbs, bad anatomy, cartoon, watermark",
                        )
                        comp_prompt.change(
                            fn=analyze_prompt_live,
                            inputs=[comp_prompt, comp_neg_prompt],
                            outputs=[comp_token_badge],
                        )

                        comp_adapter_select = gr.Dropdown(
                            label="Compare Base SD 1.5 against:",
                            choices=[c for c in adapter_choices if "None" not in c] + ["FLUX.1 [schnell] (12B Flow Transformer)"],
                            value="FLUX.1 [schnell] (12B Flow Transformer)",
                        )
                        comp_adapter_scale = gr.Slider(
                            label="Adapter Strength",
                            minimum=0.0,
                            maximum=1.0,
                            step=0.05,
                            value=0.85,
                        )
                        with gr.Accordion("⚙️ Parameters", open=True):
                            comp_res = gr.Dropdown(
                                label="Resolution",
                                choices=[
                                    "512x512 (Native 1:1)",
                                    "512x768 (Portrait 2:3)",
                                    "768x512 (Landscape 3:2)",
                                    "768x768 (FLUX 1:1 Fast)",
                                    "1024x1024 (FLUX 1:1 HD Precision)",
                                ],
                                value="768x768 (FLUX 1:1 Fast)",
                            )
                            with gr.Row():
                                comp_steps = gr.Slider(label="Inference Steps", minimum=15, maximum=50, step=1, value=25)
                                comp_cfg = gr.Slider(label="Guidance Scale (CFG)", minimum=1.0, maximum=15.0, step=0.5, value=7.5)
                            with gr.Row():
                                comp_seed = gr.Number(label="Seed", value=2011, precision=0, scale=2)
                                comp_rand_seed = gr.Checkbox(label="🎲 Random Seed", value=False, scale=1)

                        comp_gen_btn = gr.Button("⚡ Run Side-by-Side Comparison", variant="primary", size="lg")
                        comp_status = gr.Markdown("Ready for comparison.")
                        comp_last_filepath = gr.Textbox(visible=False)

                    with gr.Column(scale=6):
                        comp_grid_img = gr.Image(label="Side-by-Side Composite", type="pil", interactive=False)
                        with gr.Row():
                            comp_base_img = gr.Image(label="1. Base SD 1.5", type="pil", interactive=False)
                            comp_adapter_img = gr.Image(label="2. Selected SAM Adapter", type="pil", interactive=False)
                        with gr.Accordion("📊 Comparison Telemetry", open=False):
                            comp_telemetry_json = gr.JSON(label="Comparison Details")

                        with gr.Accordion("⭐ Comparison Preference & Rating", open=False):
                            comp_preferred = gr.Radio(
                                label="Which variant produced the superior result?",
                                choices=["Base SD 1.5", "SAM LoRA Adapter", "Tie / Inconclusive"],
                                value="SAM LoRA Adapter",
                            )
                            comp_rating_score = gr.Slider(1, 5, value=4, step=1, label="Adapter Margin of Improvement (1=Worse, 3=Equal, 5=Substantially Superior)")
                            comp_fb_notes = gr.Textbox(label="Comparison Remarks", placeholder="e.g. LoRA improved facial wrinkles and avoided plastic skin...", lines=2)
                            comp_fb_btn = gr.Button("💾 Record Comparison Evaluation", variant="secondary")
                            comp_fb_status = gr.Markdown("")

                comp_gen_btn.click(
                    fn=generate_comparison_mode,
                    inputs=[
                        comp_prompt,
                        comp_neg_prompt,
                        comp_adapter_select,
                        comp_adapter_scale,
                        comp_res,
                        comp_steps,
                        comp_cfg,
                        comp_seed,
                        comp_rand_seed,
                    ],
                    outputs=[comp_grid_img, comp_base_img, comp_adapter_img, comp_telemetry_json, comp_status, comp_last_filepath],
                )

                def record_comp_rating(prompt, adapter_choice, filepath, pref, rating, notes):
                    FEEDBACK_COLLECTOR.record_rating(
                        prompt=prompt,
                        model_variant=adapter_choice,
                        image_path=filepath,
                        adherence_score=rating,
                        composition_score=rating,
                        realism_score=rating,
                        detail_score=rating,
                        lighting_score=rating,
                        overall_score=rating,
                        preference_choice=pref,
                        notes=notes,
                    )
                    return f"✅ Recorded comparison evaluation. Preferred: {pref}"

                comp_fb_btn.click(
                    fn=record_comp_rating,
                    inputs=[comp_prompt, comp_adapter_select, comp_last_filepath, comp_preferred, comp_rating_score, comp_fb_notes],
                    outputs=[comp_fb_status],
                )

            # -------------------------------------------------------------
            # TAB 3: HUMAN FEEDBACK & BENCHMARK ANALYTICS
            # -------------------------------------------------------------
            with gr.Tab("⭐ Evaluation Analytics"):
                gr.Markdown("### Aggregate Human Evaluation Ledger")
                summary_data = FEEDBACK_COLLECTOR.get_summary()
                analytics_md = gr.Markdown(format_summary_markdown(summary_data))
                refresh_analytics_btn = gr.Button("🔄 Refresh Analytics Ledger", variant="secondary")

                def update_analytics():
                    return format_summary_markdown(FEEDBACK_COLLECTOR.get_summary())

                refresh_analytics_btn.click(fn=update_analytics, outputs=[analytics_md])

            # -------------------------------------------------------------
            # TAB 4: GALLERY & RECENT GENERATIONS
            # -------------------------------------------------------------
            with gr.Tab("🖼️ History & Gallery"):
                with gr.Row():
                    gallery_refresh_btn = gr.Button("🔄 Refresh Outputs", variant="secondary")
                gallery_view = gr.Gallery(
                    label="Recent Generations",
                    show_label=False,
                    columns=4,
                    height="auto",
                    object_fit="contain",
                )
                gallery_refresh_btn.click(fn=load_gallery, outputs=[gallery_view])
                app.load(fn=load_gallery, outputs=[gallery_view])

            # -------------------------------------------------------------
            # TAB 5: HARDWARE & SYSTEM TELEMETRY
            # -------------------------------------------------------------
            with gr.Tab("💻 Hardware & GPU Monitor"):
                gr.Markdown("### Real-Time Local Hardware Telemetry")
                with gr.Row():
                    hw_status_json = gr.JSON(label="System Status", value=get_hardware_status())
                with gr.Row():
                    hw_refresh_btn = gr.Button("🔄 Refresh Hardware Telemetry", variant="secondary")
                    hw_unload_ollama_btn = gr.Button("🛑 Stop Ollama Models (Free VRAM)", variant="stop")

                hw_refresh_btn.click(fn=get_hardware_status, outputs=[hw_status_json])

                def unload_and_refresh():
                    unload_ollama_if_running()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    return get_hardware_status()

                hw_unload_ollama_btn.click(fn=unload_and_refresh, outputs=[hw_status_json])

        gr.Markdown(
            "<div style='text-align: center; color: #64748b; font-size: 12px; margin-top: 30px;'>"
            "SAM Image Intelligence Playground | Runs locally on 127.0.0.1:7860 | No External APIs"
            "</div>"
        )

    return app, custom_css


def main():
    print("[*] Starting SAM Image Intelligence Playground (v2)...", flush=True)
    unload_ollama_if_running()
    app, custom_css = build_app()
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        show_error=True,
        css=custom_css,
        prevent_thread_lock=False,
    )
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("[*] Playground shutting down...", flush=True)


if __name__ == "__main__":
    main()
