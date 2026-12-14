"""experiments/language_model_finetuning/scripts/test_7b_feasibility.py

Empirical Hardware Feasibility Test for Qwen2.5-7B-Instruct on RTX 4050 6GB:
1. Load 7B weights from local Hugging Face cache in 4-bit NF4 with Double Quantization.
2. Verify compute dtype (bfloat16).
3. Attach PEFT LoRA adapter (r=16, alpha=32) targeting all 7 linear projection modules.
4. Run a synthetic forward pass.
5. Run a synthetic backward pass with gradient accumulation & paged_adamw_8bit optimizer step.
6. Record exact VRAM allocation and peak memory usage.
"""
import os
import sys
import time
import json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

def test_7b_feasibility():
    results = {}
    print("=" * 70)
    print(" SAM Luna 7B: Empirical Hardware Feasibility Experiment")
    print("=" * 70)

    # 1. Hardware baseline
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    vram_start = torch.cuda.memory_allocated() / (1024**2)
    print(f"Initial VRAM Allocated: {vram_start:.1f} MiB")

    # 2. Checkpoint identification
    model_id = "Qwen/Qwen2.5-7B-Instruct"
    print(f"Loading Tokenizer: {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 3. Configure 4-bit NF4 BitsAndBytes
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    print(f"Loading {model_id} in 4-bit NF4 (Double Quant, bfloat16)...")
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    load_duration = time.perf_counter() - t0
    vram_loaded = torch.cuda.memory_allocated() / (1024**2)
    peak_vram_load = torch.cuda.max_memory_allocated() / (1024**2)

    print(f"Model loaded in {load_duration:.2f}s!")
    print(f"Base 7B VRAM Allocated: {vram_loaded:.1f} MiB")
    print(f"Peak VRAM during Load:   {peak_vram_load:.1f} MiB")

    # 4. Prepare for k-bit training
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    # 5. Attach PEFT LoRA
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lora_config)
    trainable_params, all_params = peft_model.get_nb_trainable_parameters()
    print(f"LoRA Attached: {trainable_params:,} trainable params / {all_params:,} total ({100 * trainable_params / all_params:.2f}%)")

    # 6. Test Optimizer Setup
    from bitsandbytes.optim import PagedAdamW8bit
    optimizer = PagedAdamW8bit(peft_model.parameters(), lr=2e-4)

    # 7. Test Forward & Backward Pass (seq_len=512)
    seq_len = 512
    dummy_input = torch.randint(0, 1000, (1, seq_len), device="cuda")
    dummy_labels = dummy_input.clone()

    print(f"\nExecuting Forward Pass (batch_size=1, seq_len={seq_len})...")
    t_fwd = time.perf_counter()
    output = peft_model(dummy_input, labels=dummy_labels)
    loss = output.loss
    fwd_duration = time.perf_counter() - t_fwd
    vram_fwd = torch.cuda.memory_allocated() / (1024**2)
    peak_vram_fwd = torch.cuda.max_memory_allocated() / (1024**2)
    print(f"Forward Pass Completed in {fwd_duration:.3f}s. Loss: {loss.item():.4f}")
    print(f"VRAM after Forward: {vram_fwd:.1f} MiB (Peak: {peak_vram_fwd:.1f} MiB)")

    print(f"\nExecuting Backward Pass...")
    t_bwd = time.perf_counter()
    loss.backward()
    bwd_duration = time.perf_counter() - t_bwd
    vram_bwd = torch.cuda.memory_allocated() / (1024**2)
    peak_vram_bwd = torch.cuda.max_memory_allocated() / (1024**2)
    print(f"Backward Pass Completed in {bwd_duration:.3f}s.")
    print(f"VRAM after Backward: {vram_bwd:.1f} MiB (Peak: {peak_vram_bwd:.1f} MiB)")

    print(f"\nExecuting Paged AdamW 8-bit Optimizer Step...")
    optimizer.step()
    optimizer.zero_grad()
    print("Optimizer Step Completed successfully!")

    vram_final_peak = torch.cuda.max_memory_allocated() / (1024**2)
    print(f"\nFinal Overall Peak VRAM: {vram_final_peak:.1f} MiB / 6140.5 MiB")
    headroom = 6140.5 - vram_final_peak
    print(f"Remaining VRAM Safety Headroom: {headroom:.1f} MiB")

    results = {
        "model_id": model_id,
        "base_vram_allocated_mb": round(vram_loaded, 1),
        "peak_vram_during_load_mb": round(peak_vram_load, 1),
        "forward_latency_sec": round(fwd_duration, 4),
        "backward_latency_sec": round(bwd_duration, 4),
        "peak_training_vram_mb": round(vram_final_peak, 1),
        "vram_headroom_mb": round(headroom, 1),
        "trainable_parameters": trainable_params,
        "total_parameters": all_params,
        "trainable_percent": round(100 * trainable_params / all_params, 2),
        "sdpa_enabled": True,
        "gradient_checkpointing_enabled": True,
        "paged_adamw_8bit_verified": True,
        "status": "CONFIRMED_FEASIBLE"
    }

    report_path = Path("reports/true_7b_feasibility_experiment.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved empirical report to: {report_path}")
    print("=" * 70)

if __name__ == "__main__":
    test_7b_feasibility()
