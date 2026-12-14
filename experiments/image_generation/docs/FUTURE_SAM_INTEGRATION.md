# SAM Image Intelligence — Future Model Gateway Integration Specification

**Document ID:** `SAM-IMG-INT-001`  
**Date:** 2026-11-21  
**Target Integration Point:** `intelligence/gateway/model_gateway.py` (Phase 1 VRAM Governor)  
**Status:** SPECIFICATION COMPLETE — AWAITING PHASE 2 STABILIZATION

---

## 1. Architecture & Model Gateway Placement

SAM's Model Gateway orchestrates all local neural networks through a strict **Single-VRAM-Tenant Policy**. Because the host hardware is constrained to an NVIDIA RTX 4050 6GB Laptop GPU, the Image Generation Capability (`SAMImageGatewayService`) integrates directly alongside the existing LLM provider (`OllamaProvider`):

```
                   ┌───────────────────────────────────┐
                   │        SAM Model Gateway          │
                   │    (ResourceBudget & Governor)    │
                   └─────────────────┬─────────────────┘
                                     │
                   ┌─────────────────┴─────────────────┐
                   │       Inference Execution Queue   │
                   └─────────────────┬─────────────────┘
                                     │
           ┌─────────────────────────┴─────────────────────────┐
           ▼                                                   ▼
┌─────────────────────────┐                         ┌─────────────────────────┐
│   OllamaProvider (LLM)  │                         │  SAMImageProvider       │
│ - Qwen 2.5 7B           │                         │ - Base: SD 1.5 (2.6 GB) │
│ - DeepSeek-Coder-V2     │                         │ - LoRA: Pilot / v0.1    │
│ - Auto keep_alive=0     │                         │ - Native Diffusion      │
└─────────────────────────┘                         └─────────────────────────┘
```

---

## 2. Model Metadata & Registration Interface

```python
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from enum import Enum

class ImageCapabilityType(Enum):
    TEXT_TO_IMAGE = "text_to_image"
    IMAGE_TO_IMAGE = "image_to_image"
    INPAINTING = "inpainting"

@dataclass
class ImageModelMetadata:
    model_id: str = "sam-image-v0.1"
    base_checkpoint: str = "runwayml/stable-diffusion-v1-5"
    capability: ImageCapabilityType = ImageCapabilityType.TEXT_TO_IMAGE
    required_vram_mb: int = 3200
    resident_vram_mb: int = 2056
    supported_resolutions: List[tuple] = field(default_factory=lambda: [(512, 512), (512, 768), (768, 512)])
    available_adapters: Dict[str, str] = field(default_factory=lambda: {
        "pilot_scifi": "experiments/image_generation/checkpoints/pilot_lora/final_adapter",
        "concept_art": "experiments/image_generation/adapters/concept_art_v1",
    })
    license: str = "CreativeML OpenRAIL-M"
```

---

## 3. Load & Unload Lifecycle (Coexistence Protocol)

To eliminate CUDA OOM errors when switching between LLM reasoning and Image Generation:

1. **Gateway Pre-Allocation Check:**
   When a `GenerateImageRequest` is enqueued, `ModelGateway.request_allocation("image_generation", required_vram_mb=3200)` is invoked.
2. **Eviction of Resident LLM:**
   The Gateway dispatches `POST /api/generate` with `keep_alive: 0` to Ollama, freeing up to 4.7 GB of VRAM.
3. **Lazy Pipeline Warmup:**
   `SAMImageProvider.warmup()` initializes the diffusion pipeline in FP16, allocating $\approx 2.05$ GB resident VRAM.
4. **Adapter Binding:**
   The requested LoRA adapter is attached via `pipe.load_lora_weights()`.
5. **Post-Inference Retention / Standby:**
   The diffusion pipeline remains resident for a configurable idle timeout (default 30 seconds). If a pending LLM request arrives, `SAMImageProvider.unload()` flushes VRAM via `torch.cuda.empty_cache()`.

---

## 4. API Request & Response Schemas

### 4.1 Generation Request Schema (`ImageGenerationRequest`)
```json
{
  "$schema": "http://json-schema.org/draft-07/schema#",
  "title": "ImageGenerationRequest",
  "type": "object",
  "required": ["prompt"],
  "properties": {
    "request_id": { "type": "string" },
    "prompt": {
      "type": "string",
      "description": "Natural language visual description, e.g. 'cinematic sci-fi landscape with distant planets'"
    },
    "negative_prompt": {
      "type": "string",
      "default": "blurry, low quality, distorted, artifacts, watermark"
    },
    "adapter_id": {
      "type": "string",
      "description": "Optional LoRA adapter identifier, e.g. 'pilot_scifi'"
    },
    "width": { "type": "integer", "default": 512 },
    "height": { "type": "integer", "default": 512 },
    "steps": { "type": "integer", "default": 25, "minimum": 15, "maximum": 50 },
    "guidance_scale": { "type": "number", "default": 7.5 },
    "seed": { "type": "integer", "description": "Deterministic generation seed" },
    "save_artifact": { "type": "boolean", "default": true }
  }
}
```

### 4.2 Generation Response Schema (`ImageGenerationResponse`)
```json
{
  "$schema": "http://json-schema.org/draft-07/schema#",
  "title": "ImageGenerationResponse",
  "type": "object",
  "required": ["request_id", "status", "artifact_path", "telemetry"],
  "properties": {
    "request_id": { "type": "string" },
    "status": { "type": "string", "enum": ["COMPLETED", "FAILED", "CANCELLED"] },
    "artifact_path": { "type": "string", "description": "Absolute filesystem path to saved PNG image" },
    "metadata_path": { "type": "string", "description": "Sidecar JSON containing generation parameters" },
    "telemetry": {
      "type": "object",
      "properties": {
        "generation_time_seconds": { "type": "number" },
        "peak_vram_mb": { "type": "number" },
        "steps_completed": { "type": "integer" },
        "seed_used": { "type": "integer" }
      }
    },
    "error": { "type": "string" }
  }
}
```

---

## 5. Streaming Progress, Cancellation & Health Checks

- **Step-Level Callbacks:** `diffusers` step callbacks emit progress events (`step_idx`, `total_steps`, `percent_complete`) dispatched to SAM's React Command Center via WebSocket.
- **Immediate Cancellation:** An atomic `threading.Event` checked at each denoising iteration allows immediate user abortion, interrupting compute within $<500$ ms.
- **Health Check Endpoint (`check_health()`):**
  - Confirms CUDA driver communication.
  - Returns live available VRAM headroom.
  - Verifies presence of base safetensors on local disk.
