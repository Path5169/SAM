# SAM Image Intelligence — Local Playground Guide

This guide documents the local web playground for **SAM Image Intelligence**, providing an intuitive, interactive environment to generate images, evaluate SAM's locally trained LoRA adapters, and perform side-by-side comparisons with foundation models.

---

## 1. Overview & System Guarantees

- **Foundation Model**: Stable Diffusion 1.5 (`runwayml/stable-diffusion-v1-5`, FP16)
- **Active Adapter**: `SAM-Image-LoRA-Pilot-001` (Rank 8, Alpha 16, cross-attention projection LoRA)
- **Target Hardware**: NVIDIA GeForce RTX 4050 Laptop GPU (6,141 MiB GDDR6 VRAM), 24GB System RAM, Windows 11
- **Local Isolation Guarantee**: 
  - Strictly bound to `127.0.0.1:7860`.
  - Zero cloud dependencies, zero external inference APIs, zero telemetry uploading.
  - Dedicated virtual environment at `experiments/image_generation/.venv/`.

---

## 2. Quickstart: Launching the Playground

### Method A: One-Click Windows Batch File (Recommended)
Double-click either:
1. `start_image_playground.bat` in the repository root: `C:\Users\PARTH\Desktop\SAM\start_image_playground.bat`
2. Or `start_playground.bat` inside `experiments\image_generation\start_playground.bat`

This script automatically:
- Identifies and cleanly stops resident Ollama models (such as `deepseek-coder-v2` or `qwen2.5:7b`) to completely free the 6GB VRAM.
- Activates the isolated Python 3.12 virtual environment.
- Launches the Gradio application on `http://127.0.0.1:7860`.

### Method B: Terminal Command
From the root workspace directory in PowerShell or CMD:
```powershell
.\experiments\image_generation\.venv\Scripts\python.exe experiments/image_generation/playground/app.py
```

Once started, open your web browser to:
[http://127.0.0.1:7860](http://127.0.0.1:7860)

---

## 3. Playground Features & Walkthrough

The interface is structured into four primary tabs:

### Tab 1: ✨ Interactive Playground
For rapid exploration, iterative prompting, and creative synthesis.
- **Prompt**: Detailed natural language description of the target visual.
- **Negative Prompt**: Undesirable artifacts or styles to suppress (pre-populated with high-efficacy negative weights).
- **Enable SAM LoRA Adapter**: Toggle between the raw base foundation model and SAM's trained adapter.
- **Adapter Strength (0.0 to 1.0)**: Smoothly blends the adapter weights. Recommended default is `0.80`.
- **Resolution**:
  - `512x512 (Native 1:1)`: Default SD 1.5 aspect ratio, highest generation speed (~15–20s).
  - `512x768 (Portrait 2:3)`: Optimal for human subjects and towering architecture.
  - `768x512 (Landscape 3:2)`: Optimal for wide landscapes, vehicles, and concept art.
- **Inference Steps**: Controls denoising steps (default `25`, recommended range `20–35`).
- **Guidance Scale (CFG)**: Prompt adherence strength (default `7.5`, recommended range `6.0–9.0`).
- **Seed Control**: Set a fixed integer for reproducible results, or check `🎲 Random Seed` for fresh generations.
- **Telemetry Display**: Displays exact execution time in seconds, peak resident GPU VRAM in MB, system RAM, and configuration metadata.

### Tab 2: ⚖️ Controlled Comparison
Side-by-side benchmarking engine designed for scientific model evaluation.
- Generates two images under the exact same seed, steps, resolution, and CFG scale:
  1. **Base Model**: Stable Diffusion 1.5 with LoRA disabled.
  2. **SAM Adapter**: Stable Diffusion 1.5 with `SAM-Image-LoRA-Pilot-001` injected at your chosen scale.
- Produces a side-by-side composite comparison image with header labels and timestamp metadata.
- Automatically saves all three images (`_base.png`, `_adapter.png`, `_side_by_side.png`) and the comparative JSON telemetry.

### Tab 3: 🖼️ History & Gallery
- Scans all local generations stored in `experiments/image_generation/outputs/`.
- Displays thumbnail previews with prompt snippets, generation times, and seeds.
- Includes a `🔄 Refresh Outputs` button to reload images generated in external terminal sessions.

### Tab 4: 💻 Hardware & GPU Monitor
- **Live VRAM Monitor**: Displays allocated VRAM, reserved VRAM, and total device capacity (6,141 MB).
- **RAM Telemetry**: Measures system RAM usage.
- **Stop Ollama Models Button**: One-click action to evict active Ollama LLMs from VRAM and run `torch.cuda.empty_cache()` without leaving the browser.

---

## 4. VRAM Budget & Optimization Guidelines

The RTX 4050 Laptop GPU has 6.0 GB of GDDR6 VRAM. The system is configured for optimal memory safety:

| Component | Resident VRAM | Peak Generation VRAM | Safe Margin |
|---|---|---|---|
| SD 1.5 FP16 + VAE + Text Encoder | ~2.05 GB | ~2.67 GB (at 512x512) | 3.33 GB Free |
| SD 1.5 + LoRA Adapter (Euler A) | ~2.06 GB | ~2.68 GB (at 512x512) | 3.32 GB Free |
| SD 1.5 + LoRA Adapter (Portrait 512x768) | ~2.10 GB | ~3.45 GB | 2.55 GB Free |

> [!IMPORTANT]
> If Ollama is running a 7B or 14B model (e.g., DeepSeek Coder V2 or Qwen 2.5:7B), it consumes ~4.15 GB of VRAM. Running image generation while an Ollama model is resident will trigger an out-of-memory error. Always stop Ollama before running diffusion tasks. The playground startup script and the UI's monitor tab do this automatically.
