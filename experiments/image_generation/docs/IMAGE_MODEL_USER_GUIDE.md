# SAM Image Intelligence — Model User Guide

A technical and operational guide for developers and engineers utilizing SAM's locally trained diffusion capabilities.

---

## 1. Architectural Foundation

SAM Image Intelligence is built on a hybrid modular architecture pairing an open-weight foundation diffusion model with lightweight, low-rank cross-attention adapters (LoRA).

```
+-------------------------------------------------------------------+
|                     SAM Text-to-Image Pipeline                    |
+-------------------------------------------------------------------+
                               |
            [Text Prompt]      |      [Negative Prompt]
                  \            |            /
             +----------------------------------+
             |      CLIP ViT-L/14 Text Encoder   | (Frozen, FP16)
             +----------------------------------+
                               |
                        [Text Embeddings]
                               |
                               v
             +----------------------------------+
             |       UNet2DConditionModel       | (SD 1.5, FP16)
             |                                  |
             |   +--------------------------+   |
             |   |  LoRA Adapter Injection  |   | <-- SAM-Image-LoRA-Pilot-001
             |   |  - to_q, to_k, to_v      |   |     (Rank 8, Alpha 16)
             |   |  - to_out.0              |   |     (1.59M trainable params)
             |   +--------------------------+   |
             +----------------------------------+
                               |
                        [Latent Vectors]
                               |
                               v
             +----------------------------------+
             |        AutoencoderKL (VAE)       | (Decoder, FP16)
             +----------------------------------+
                               |
                               v
                    [512x512 RGB Image Output]
```

### Component Breakdown
| Layer | Specification | Function |
|---|---|---|
| **Foundation Checkpoint** | `runwayml/stable-diffusion-v1-5` | Provides broad latent visual prior and general semantic knowledge. |
| **Precision** | PyTorch `float16` | Reduces VRAM by 50% while preserving visual fidelity on NVIDIA Ampere/Ada Tensor Cores. |
| **Scheduler** | Euler Ancestral (`EulerAncestralDiscreteScheduler`) | Fast convergence within 20–30 denoising steps with sharp detail. |
| **Active LoRA Adapter** | `SAM-Image-LoRA-Pilot-001` | Injected into UNet cross-attention projection layers (`to_q`, `to_k`, `to_v`, `to_out.0`). |
| **Adapter Rank & Alpha** | $r=8$, $\alpha=16$ | High parameter efficiency (~6.4 MB total adapter size, 1,594,368 parameters). |

---

## 2. Prompt Engineering Guidelines

SAM's diffusion pipeline uses the CLIP ViT-L/14 text encoder. Follow these structured guidelines for optimal prompt coherence:

### Prompt Formulation Formula
```
[Primary Subject] + [Environment/Setting] + [Lighting & Atmosphere] + [Camera/Perspective/Medium] + [Style/Detail Descriptors]
```

### Effective Prompting Patterns
- **Be descriptive and specific**: Instead of *"a cool car"*, use *"a sleek electric sports car parked on a reflective wet city street at night, neon streetlights casting red and cyan reflections on polished metal, wide angle lens, 8k resolution"*.
- **Specify lighting**: Terms like *"volumetric god rays"*, *"soft morning window light"*, *"dramatic chiaroscuro"*, or *"rim lighting"* dramatically elevate composition contrast.
- **Specify the medium**: Ground the style clearly: *"cinematic 35mm film photography"*, *"architectural digest photo"*, *"matte digital painting"*, or *"macro studio product shot"*.

### Negative Prompting Best Practices
A well-tuned negative prompt prevents the diffusion trajectory from collapsing into generic artifacts:
- **Recommended Default Negative Prompt**:
  ```text
  blurry, low quality, distorted, deformed, bad anatomy, bad hands, extra limbs, mutated fingers, text, watermark, logo, oversaturated, noisy artifacts
  ```
- **Avoid over-negation**: Do not include dozens of contradictory or overly aggressive style tags (e.g. adding *"dark"* to a negative prompt when you want a moody night scene will force unnatural daylight).

---

## 3. Parameter Tuning Guide

| Parameter | Recommended Default | Safe Range | Behavioral Impact |
|---|---|---|---|
| **Steps** | `25` | `18 – 40` | Euler Ancestral achieves near-optimal convergence at 25 steps. Lower steps (<18) may show noisy textures; higher steps (>40) yield diminishing returns. |
| **Guidance Scale (CFG)** | `7.5` | `5.0 – 9.0` | Controls fidelity to prompt vs creativity. Values below 5.0 produce soft, unguided images; values above 10.0 risk color burning and high-contrast edge artifacts. |
| **LoRA Strength** | `0.80` | `0.4 – 1.0` | `0.0` disables adapter entirely. `0.5` offers subtle stylistic refinement. `0.8` is the optimal operating point for Pilot-001. `1.0` applies maximum adaptation. |
| **Resolution** | `512x512` | Native ratios | SD 1.5 was trained at 512x512. Aspect ratio presets `512x768` (portrait) and `768x512` (landscape) function reliably within 6GB VRAM. |

---

## 4. Seed Reproducibility

Every generation can be precisely replicated when using the exact same:
1. Prompt & Negative Prompt
2. Seed number
3. Step count & CFG scale
4. Resolution & Scheduler
5. Model checkpoint & Adapter scale

SAM automatically saves a `.json` sidecar for every image generation containing this full configuration manifest.

---

## 5. Programmatic Python API

To integrate SAM Image Intelligence into custom Python scripts or automation pipelines:

```python
from pathlib import Path
from experiments.image_generation.inference.generate import SAMImageGenerator

# 1. Initialize Generator
generator = SAMImageGenerator(
    base_model_id="runwayml/stable-diffusion-v1-5",
    device="cuda",
    scheduler_type="euler_a"
)
generator.load_pipeline()

# 2. Attach SAM LoRA Adapter
adapter_dir = "experiments/image_generation/adapters/SAM-Image-LoRA-Pilot-001"
generator.load_lora_adapter(adapter_dir, adapter_name="sam_lora")

# 3. Generate Image
image, telemetry = generator.generate(
    prompt="cinematic concept art of an arctic research laboratory at twilight, glowing orange windows, snowstorm, 8k",
    negative_prompt="blurry, distorted, low quality",
    num_inference_steps=25,
    guidance_scale=7.5,
    width=512,
    height=512,
    seed=42,
    adapter_enabled=True,
    adapter_scale=0.8,
    output_path="experiments/image_generation/outputs/sample_arctic.png"
)

print(f"Generated in {telemetry['generation_time_seconds']}s using {telemetry['peak_vram_mb']} MB VRAM.")
```

---

## 6. CLI Execution

For headless batch jobs or quick testing:

```bash
# Standard generation with LoRA adapter
python experiments/image_generation/inference/generate.py \
    --prompt "macro shot of iridescent crystal geode" \
    --adapter "experiments/image_generation/adapters/SAM-Image-LoRA-Pilot-001" \
    --adapter_scale 0.8 \
    --seed 1234 \
    --steps 25 \
    --output "experiments/image_generation/outputs/crystal.png"

# Side-by-side comparison with base model
python experiments/image_generation/inference/generate.py \
    --prompt "minimalist concrete architectural villa" \
    --adapter "experiments/image_generation/adapters/SAM-Image-LoRA-Pilot-001" \
    --adapter_scale 0.8 \
    --seed 42 \
    --compare
```
