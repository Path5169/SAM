"""experiments/language_model_finetuning/scripts/verify_artifacts.py

Independent training artifact verification script for Phase 3.2.
Verifies:
  - Adapter file existence, size, and SHA256 checksums
  - Adapter configuration parameters
  - Base model identity and snapshot revision
  - Actual loading of base model + adapter into GPU memory
  - Trainable parameter count calculations
  - Trainer state and checkpoint manifest metrics
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
BASE_DIR = Path(__file__).resolve().parents[1]

def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest().upper()

def verify_all():
    print("=" * 70)
    print(" SAM Phase 3.2: Independent Training Artifact Verification")
    print("=" * 70)

    results = {}

    # 1. Adapter File Verification
    adapter_paths = [
        BASE_DIR / "adapters" / "luna_7b_agent" / "adapter_model.safetensors",
        BASE_DIR / "adapters" / "sam_qlora_7b" / "adapter_model.safetensors",
    ]
    
    expected_sha256 = "1198819ED7C62145797E65FC21F199487CC744D449DF690BE5C5CC1F7E12F662"
    adapter_verifications = []

    for ap in adapter_paths:
        if ap.exists():
            size = ap.stat().st_size
            sha = compute_sha256(ap)
            match = (sha == expected_sha256)
            adapter_verifications.append({
                "path": str(ap.relative_to(REPO_ROOT)),
                "size_bytes": size,
                "sha256": sha,
                "matches_dossier": match,
            })
            print(f" [ADAPTER] {ap.name} in {ap.parent.name}:")
            print(f"   Size:   {size:,} bytes")
            print(f"   SHA256: {sha}")
            print(f"   Match:  {match}")
        else:
            print(f" [ADAPTER] MISSING: {ap}")

    results["adapters"] = adapter_verifications

    # 2. Adapter Config Verification
    cfg_path = BASE_DIR / "adapters" / "luna_7b_agent" / "adapter_config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        results["adapter_config"] = {
            "base_model": cfg.get("base_model_name_or_path"),
            "r": cfg.get("r"),
            "lora_alpha": cfg.get("lora_alpha"),
            "lora_dropout": cfg.get("lora_dropout"),
            "target_modules": sorted(cfg.get("target_modules", [])),
            "peft_type": cfg.get("peft_type"),
        }
        print(f"\n [CONFIG] Base model: {cfg.get('base_model_name_or_path')}")
        print(f"   Rank: {cfg.get('r')}, Alpha: {cfg.get('lora_alpha')}")
        print(f"   Target modules ({len(cfg.get('target_modules', []))}): {cfg.get('target_modules')}")

    # 3. Checkpoint Trainer State Verification
    ckpt_state_path = BASE_DIR / "checkpoints" / "sam_qlora_7b" / "checkpoint-2" / "trainer_state.json"
    if ckpt_state_path.exists():
        state = json.loads(ckpt_state_path.read_text(encoding="utf-8"))
        results["trainer_state"] = {
            "global_step": state.get("global_step"),
            "epoch": state.get("epoch"),
            "total_flos": state.get("total_flos"),
            "log_history": state.get("log_history", []),
        }
        print(f"\n [CHECKPOINT] Checkpoint-2 Trainer State:")
        print(f"   Global Step: {state.get('global_step')}")
        print(f"   Epoch: {state.get('epoch'):.4f}")
        for log in state.get("log_history", []):
            print(f"   Log: {log}")

    # 4. Base Model Revision Verification
    hf_cache = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen2.5-7B-Instruct" / "snapshots"
    snapshot_rev = None
    if hf_cache.exists():
        snapshots = list(hf_cache.iterdir())
        if snapshots:
            snapshot_rev = snapshots[0].name
            print(f"\n [BASE MODEL] HuggingFace Snapshot: {snapshot_rev}")
    results["base_model_revision"] = snapshot_rev

    # 5. Live Loading Test: Base Model + Adapter onto GPU
    print("\n [TEST LOAD] Testing real model loading onto RTX 4050 GPU...")
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    t0 = time.perf_counter()
    base_model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-7B-Instruct",
        quantization_config=bnb_config,
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    load_time_base = time.perf_counter() - t0
    vram_base = torch.cuda.memory_allocated() / (1024 ** 2)

    t1 = time.perf_counter()
    adapter_dir = str(BASE_DIR / "adapters" / "luna_7b_agent")
    peft_model = PeftModel.from_pretrained(base_model, adapter_dir)
    load_time_adapter = time.perf_counter() - t1
    vram_total = torch.cuda.memory_allocated() / (1024 ** 2)

    trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in peft_model.parameters())

    print(f"   Base model loaded in:     {load_time_base:.1f}s (VRAM: {vram_base:.1f} MB)")
    print(f"   Adapter attached in:      {load_time_adapter:.2f}s (VRAM: {vram_total:.1f} MB)")
    print(f"   Total Parameters:         {all_params:,}")
    print(f"   Trainable Parameters:     {trainable_params:,} ({(trainable_params / all_params) * 100:.3f}%)")
    print(f"   Adapter Load Status:      SUCCESS")

    results["live_loading"] = {
        "load_time_base_sec": round(load_time_base, 2),
        "load_time_adapter_sec": round(load_time_adapter, 2),
        "vram_base_mb": round(vram_base, 1),
        "vram_total_mb": round(vram_total, 1),
        "total_parameters": all_params,
        "trainable_parameters": trainable_params,
        "status": "SUCCESS",
    }

    # Clean up GPU
    del peft_model
    del base_model
    torch.cuda.empty_cache()
    print("   GPU memory cleared successfully.")

    # Write summary verification JSON
    report_file = BASE_DIR / "reports" / "PHASE_3_2_ARTIFACT_VERIFICATION.json"
    report_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n Verification report saved to: {report_file}")
    print("=" * 70)

if __name__ == "__main__":
    verify_all()
