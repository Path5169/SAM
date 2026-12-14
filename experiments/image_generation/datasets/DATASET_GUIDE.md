# SAM Image Intelligence — Local Dataset Engineering Guide & Provenance Specification

**Document ID:** `SAM-IMG-DATA-001`  
**Date:** 2026-11-21  
**Project:** SAM Local Diffusion Training Pipeline  
**Standards Compliance:** Local Sovereignty, Traceable Provenance, OpenRAIL/CC-BY Licensing

---

## 1. Overview & Core Principles

A high-performance diffusion model is directly shaped by its training data. In adherence to SAM's non-negotiable rules:
1. **Zero External Scraping:** No unpermitted scraping, copyright infringement, or unauthorized harvesting of protected online creative work.
2. **Strict Provenance & Auditability:** Every training image must have a traceable manifest entry recording source, license, author/creator, resolution, aspect ratio, SHA-256 hash, and full processing lineage.
3. **Dual Quality Gates:** Images must pass physical data validation (integrity, resolution, corrupt bytes, near-duplicates) and semantic conditioning validation (caption informativeness, token density, prompt alignment).
4. **Deterministic Train/Val Splits:** Training and validation pairs are strictly separated to prevent evaluation data leakage.

---

## 2. Directory Layout & Storage Hierarchy

Datasets are structured hierarchically under `experiments/image_generation/datasets/`:

```
experiments/image_generation/datasets/
├── manifests/
│   ├── pilot_dataset_v1.json            # Machine-readable JSONL/JSON manifest
│   └── dataset_schema.json              # JSON Schema definition for validation
├── raw/                                 # Raw, unmodified source images
│   └── <dataset_id>/
│       ├── img_001.png
│       └── img_002.jpg
├── processed/                           # Standardized 512x512 crops / padded
│   └── <dataset_id>_v1/
│       ├── train/
│       │   ├── img_001.png
│       │   └── img_001.txt              # Matched caption file
│       └── val/
│           ├── img_005.png
│           └── img_005.txt
└── DATASET_GUIDE.md                     # This document
```

---

## 3. Dataset Manifest Specification (`manifest.json`)

Every dataset registered into SAM Image Intelligence must have an accompanying manifest following this schema:

```json
{
  "dataset_id": "sam-scifi-pilot-v1",
  "version": "1.0.0",
  "created_at": "2026-11-21T18:00:00Z",
  "description": "Curated pilot dataset for SAM visual asset generation",
  "target_resolution": [512, 512],
  "total_items": 12,
  "train_count": 10,
  "val_count": 2,
  "license_summary": "CC0-1.0 / Public Domain / Self-Generated Synthetic",
  "items": [
    {
      "id": "item_001",
      "filename": "sam_nebula_station.png",
      "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
      "source": "Local Synthetic / Procedural Asset",
      "license": "CC0-1.0",
      "attribution": "SAM Engineering",
      "original_dimensions": [1024, 1024],
      "processed_dimensions": [512, 512],
      "split": "train",
      "caption": "cinematic sci-fi orbital station orbiting a purple gas giant nebula, volumetric lighting, photorealistic, 8k",
      "caption_tokens": 17,
      "tags": ["sci-fi", "space", "station", "nebula"]
    }
  ]
}
```

---

## 4. Dataset Validation & Processing Pipeline

The dataset tool (`dataset_tools/validate_dataset.py`) performs 7 automated validation stages:

### Stage 1: File Integrity & Corrupt Image Check
- Verifies header magic bytes (PNG, JPEG, WebP).
- Executes `PIL.Image.verify()` and `image.load()` to detect truncated buffers, decoding faults, or malformed EXIF data.

### Stage 2: Resolution & Dimension Filtering
- Minimum allowable resolution: $256 \times 256$ pixels (images below this resolution are rejected to avoid upscaling artifacts).
- Recommended resolution: $\ge 512 \times 512$ pixels.
- Aspect ratio categorization: bucketed into square ($1:1$), portrait ($3:4, 9:16$), or landscape ($4:3, 16:9$). Standard pilot training targets square $512 \times 512$ with high-quality Lanczos resampling and smart centering.

### Stage 3: Duplicate & Perceptual Near-Duplicate Detection
- Exact duplicates detected via SHA-256 hash collision.
- Near-duplicates detected via Difference Hash (dHash) / Average Hash with a Hamming distance threshold $\le 4$. Duplicate images are flagged and quarantined.

### Stage 4: Caption Quality & Token Density Inspection
- Captions must not be empty or whitespace only.
- Captions must contain at least 4 descriptive tokens.
- Maximum CLIP token limit: 77 tokens (tokens exceeding 75 + BOS/EOS are highlighted for potential truncation).
- Low-entropy captions (e.g. "image", "picture of art") are flagged for enrichment.

### Stage 5: Train / Validation Stratification
- Enforces an 80/20 or 90/10 split with deterministic seeding (`seed=42`).
- Validation images are never seen by the LoRA optimizer, ensuring honest generalization tracking.

### Stage 6: Provenance & License Verification
- Rejects any image missing declared provenance or license metadata.
- Pre-authorized licenses: `CC0`, `CC-BY-4.0`, `Public Domain`, `MIT`, `Internal Author-Generated`.

---

## 5. Adding New Training Sets

To introduce a new visual style or concept adapter:
1. Place raw image files in `datasets/raw/<new_dataset_id>/`.
2. Provide a `.txt` file with identical basename containing the caption, OR provide a `manifest.json`.
3. Run `python dataset_tools/prepare_dataset.py --input datasets/raw/<new_dataset_id> --output datasets/processed/<new_dataset_id>`.
4. Run `python dataset_tools/validate_dataset.py --dataset datasets/processed/<new_dataset_id>`.
5. Proceed to training only once validation reports `STATUS: PASSED (0 ERRORS)`.
