# Foundation Model Research & Selection Report

**Document ID:** `SAM-IMG-RES-001`  
**Date:** 2026-11-21  
**Project:** SAM Image Intelligence — Foundation Architecture Selection  
**Hardware Profile:** NVIDIA GeForce RTX 4050 Laptop GPU (6GB VRAM), 24GB System RAM, Windows 11  
**Author:** ML Research Engineer & Diffusion Model Architect

---

## 1. Objective & Scope

The purpose of this research is to evaluate candidate open-weight diffusion architectures for SAM's local image-generation capability. Unlike cloud-backed or multi-GPU environments, our operational environment is constrained by a **6GB VRAM budget** on an RTX 4050 Laptop GPU. The architecture must not only support interactive local inference (generating images in <15 seconds), but must also be genuinely trainable/fine-tunable on this single laptop GPU without memory thrashing, driver paging, or system instability.

---

## 2. In-Depth Candidate Architecture Evaluation

### Candidate A: Stable Diffusion 1.5 (`runwayml/stable-diffusion-v1-5`)
* **Architecture:** Latent Diffusion Model (LDM) with an 860M-parameter 2D UNet, a 123M-parameter CLIP ViT-L/14 text encoder, and an 8x downsampling AutoencoderKL (VAE).
* **Native Latent Resolution:** $64 \times 64$ latent space corresponding to $512 \times 512$ pixel output.
* **Checkpoint Size:** 3.4 GB (safetensors format, FP16 pruned) or 4.27 GB (FP32).
* **License:** CreativeML OpenRAIL-M. Grants commercial and non-commercial local use, modification, and redistribution subject to standard behavioral use restrictions.
* **VRAM Requirements:**
  * *Inference (FP16):* ~2.1 - 2.8 GB VRAM. Easily fits in 6GB with PyTorch 2.x SDPA (Scaled Dot-Product Attention) without CPU offloading.
  * *Full Fine-Tuning:* Requires >12 GB VRAM (Incompatible with 6GB).
  * *LoRA Fine-Tuning (FP16 + Gradient Checkpointing + 8-bit AdamW / AdamW):* **3.6 - 4.5 GB VRAM** at batch size 1, resolution 512x512. Fits securely within the 6GB limit.
* **System RAM Footprint:** 4 - 6 GB during model loading and pipeline execution.
* **Training & Community Support:** Gold standard. Officially maintained in Hugging Face `diffusers`, native support in `peft`, tens of thousands of community LoRAs and validated control mechanisms (ControlNet, IP-Adapter).
* **Inference Speed:** ~4 - 8 seconds for 30 Euler-A / DPM++ steps on RTX 4050.
* **Limitations:** Native resolution is 512x512; text rendering capability is negligible; complex multiple-subject composition requires structured prompt phrasing.

---

### Candidate B: Stable Diffusion XL 1.0 (`stabilityai/stable-diffusion-xl-base-1.0`)
* **Architecture:** 2.6B-parameter UNet, dual text encoders (OpenCLIP ViT-bigG/14 [694M] + CLIP ViT-L/14 [123M]), improved VAE.
* **Native Latent Resolution:** $128 \times 128$ latent space corresponding to $1024 \times 1024$ pixel output.
* **Checkpoint Size:** 6.62 GB (FP16 safetensors) + 3.2 GB refiner (if used).
* **License:** CreativeML OpenRAIL++-M. Permissive for local fine-tuning and inference.
* **VRAM Requirements:**
  * *Inference (FP16):* ~5.8 - 6.2 GB VRAM. At 6GB VRAM, inference strictly requires sequential CPU offloading (`pipe.enable_model_cpu_offload()`), which incurs PCIe transfer latency and increases generation time to 30-60 seconds per image.
  * *LoRA Fine-Tuning:* Standard LoRA training requires ~12 - 16 GB VRAM. Even with extensive optimization (8-bit AdamW, gradient checkpointing, token caching, xFormers/SDPA), peak memory exceeds 7.5 GB, causing immediate CUDA Out-Of-Memory (OOM) on a 6GB card or fallback to Windows Shared GPU Memory (system RAM paging), which decelerates training iterations by 30x.
* **System RAM Footprint:** Requires 16 - 20 GB system RAM during offloaded inference.
* **Training Support:** Fully supported in Diffusers, but requires $\ge 12$ GB VRAM for reliable local training.
* **Conclusion for 6GB:** Excellent image fidelity, but **prohibitive for local training on 6GB VRAM**.

---

### Candidate C: Stable Diffusion 3.5 Medium (`stabilityai/stable-diffusion-3.5-medium`)
* **Architecture:** 2.5B-parameter Multimodal Diffusion Transformer (MMDiT), triple text encoders (CLIP ViT-L, OpenCLIP ViT-bigG, and T5-XXL 4.7B).
* **Native Latent Resolution:** $1024 \times 1024$ pixel output.
* **Checkpoint Size:** ~5.2 GB (base) + 9.6 GB (T5-XXL FP16).
* **License:** Stability AI Community License (free for research and commercial revenue < $1M/yr).
* **VRAM Requirements:**
  * *Inference:* Exceeds 10 GB VRAM unless T5 is quantized (4-bit/8-bit) and aggressively offloaded to system RAM.
  * *Training:* Requires minimum 16 GB VRAM for LoRA fine-tuning.
* **Conclusion for 6GB:** Completely unfeasible for local training on an RTX 4050 6GB.

---

### Candidate D: FLUX.1 [schnell] / [dev] (`black-forest-labs/FLUX.1-schnell`)
* **Architecture:** 12B-parameter Flow Matching Transformer.
* **Checkpoint Size:** 23.8 GB (FP16) or ~11.9 GB (NF4/GGUF quantized).
* **License:** Apache 2.0 (schnell) / Non-commercial (dev).
* **VRAM Requirements:** Inference requires 12-24 GB VRAM; LoRA training requires $\ge 24$ GB VRAM.
* **Conclusion for 6GB:** Hardware mismatched.

---

### Candidate E: Distilled / Fast Baselines (SD 1.5 LCM / SD-Turbo)
* **Architecture:** Latent Consistency Model (LCM) distillation of SD 1.5 or Adversarial Diffusion Distillation (ADD).
* **Advantages:** Generates images in 1 - 4 steps (~1 - 2 seconds).
* **Disadvantages:** Distilled models have restricted latent flexibility and are poorly suited for downstream LoRA adaptation from scratch (loss landscapes are distorted by distillation objectives).
* **Recommendation:** Can be loaded as an inference acceleration adapter or scheduler overlay on top of our SD 1.5 weights, but not recommended as the base training target.

---

## 3. Comprehensive Comparison Matrix

| Evaluation Dimension | Stable Diffusion 1.5 | SDXL 1.0 | SD 3.5 Medium | FLUX.1 [schnell] |
| :--- | :--- | :--- | :--- | :--- |
| **Model Size** | **1.0B params** | 3.1B params | 2.5B MMDiT + T5 | 12B DiT |
| **FP16 Checkpoint** | **3.4 GB** | 6.6 GB | 14.8 GB (with T5) | 23.8 GB |
| **Inference VRAM (Native)** | **2.4 GB (Comfortable)** | 5.8 GB (Borderline) | > 8 GB (OOM) | > 16 GB (OOM) |
| **Inference Time (RTX 4050)** | **~5 - 8 seconds** | ~35 - 55 seconds (offload) | N/A (OOM) | N/A (OOM) |
| **LoRA Training VRAM** | **~3.8 - 4.5 GB (Feasible)** | ~8.0 - 14.0 GB (Fails) | > 14.0 GB (Fails) | > 20.0 GB (Fails) |
| **Driver Paging Risk** | **Zero** | Critical | Certain | Certain |
| **License Compatibility** | OpenRAIL-M (Permissive) | OpenRAIL++-M | Stability Community | Apache 2.0 / NC |
| **Community Tooling Maturity**| Maximum | High | Emerging | Moderate |
| **Verdict on 6GB VRAM** | **PRIMARY SELECTION** | Rejected for Training | Rejected | Rejected |

---

## 4. Definitive Architectural Decision

### Selected Foundation Architecture: **Stable Diffusion 1.5 (`runwayml/stable-diffusion-v1-5`)**

### Rationale:
1. **Mathematical Feasibility:** Under FP16 mixed precision, UNet parameter memory is $\sim 1.72$ GB. With PyTorch 2.x SDPA and gradient checkpointing, activation memory is slashed from 6.8 GB to $\sim 1.1$ GB. Text encoder embeddings can be precomputed or frozen. The entire training backward pass consumes $\approx 3.9$ GB VRAM, operating comfortably inside the RTX 4050's 6,141 MiB ceiling.
2. **Deterministic Stability:** SD 1.5 avoids Windows shared memory spilling. When a model spills into system RAM on Windows 11, the PCIe bus becomes a massive bottleneck, dropping training throughput from ~2.5 it/s to 0.05 it/s and risking system lockups. SD 1.5 remains 100% resident in dedicated GDDR6 VRAM.
3. **Decoupled Knowledge Representation (The LoRA Paradigm):** SAM retains the general generation capability of the base SD 1.5 checkpoint while learning specialized visual concepts (such as SAM system iconography, UI mockups, game assets, and cinematic art styles) through compact, modular LoRA adapters (typically 10 - 80 MB each). This aligns directly with Directive Section 5.

### Checkpoint Distribution & Identifier:
* **Hugging Face Hub ID:** `runwayml/stable-diffusion-v1-5`
* **Local Identity in SAM:** `SAM-Image-Base-v1.5`
* **Precision Format:** FP16 Safetensors (`v1-5-pruned-emaonly.safetensors`)
* **Resolution Standard:** $512 \times 512$ native training and inference resolution.
