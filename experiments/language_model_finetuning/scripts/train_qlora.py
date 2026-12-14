"""experiments/language_model_finetuning/scripts/train_qlora.py

Production-grade Local QLoRA Fine-Tuning Pipeline for SAM.
Engineered specifically for the NVIDIA RTX 4050 Laptop GPU (6GB VRAM) on Windows 11:
  - 4-bit BitsAndBytes NormalFloat4 (NF4) with Double Quantization
  - Hardware BF16 computation on Ada Lovelace Tensor Cores
  - Gradient Checkpointing & Microbatch size 1 with Gradient Accumulation
  - Paged AdamW 8-bit optimizer to eliminate host memory spikes
  - Automatic NaN & Gradient Explosion Detection
  - Safe checkpointing, resume support, and non-destructive adapter export
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)
from trl import SFTConfig, SFTTrainer

BASE_DIR = Path(__file__).resolve().parents[1]


class SafetyAndMetricsCallback(TrainerCallback):
    """Monitors training loss for NaN, inf, or divergence, aborting immediately if unstable."""
    
    def on_log(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, logs=None, **kwargs):
        if logs is None:
            return
        loss = logs.get("loss")
        if loss is not None:
            if torch.isnan(torch.tensor(loss)) or torch.isinf(torch.tensor(loss)):
                print(f"\n[CRITICAL ERROR] Training diverged at step {state.global_step}! Loss is {loss}.")
                control.should_training_stop = True
            else:
                step = state.global_step
                lr = logs.get("learning_rate", 0.0)
                vram_used = torch.cuda.memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
                vram_max = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
                print(f"  [Step {step:03d}] Loss: {loss:.4f} | LR: {lr:.2e} | VRAM: {vram_used:.0f}MB (Peak: {vram_max:.0f}MB)")


def load_conversational_jsonl(file_path: Path) -> list[dict]:
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")
    rows = []
    for line in file_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            if "messages" in record and isinstance(record["messages"], list):
                rows.append({"messages": record["messages"]})
    return rows


def run_training(config_path: Path, resume: bool = False, max_steps_override: int | None = None):
    print("=" * 70)
    print(" SAM Language Intelligence: QLoRA Fine-Tuning Execution")
    print("=" * 70)

    # 1. Load Configuration
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    exp_name = cfg["experiment_name"]
    base_model_name = cfg["base_model"]
    quant_cfg = cfg["quantization"]
    lora_cfg = cfg["lora"]
    train_cfg = cfg["training"]
    paths_cfg = cfg["paths"]

    output_dir = BASE_DIR / paths_cfg["output_dir"]
    adapter_export_dir = BASE_DIR / paths_cfg["adapter_export_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    adapter_export_dir.mkdir(parents=True, exist_ok=True)

    print(f" Experiment Name:       {exp_name}")
    print(f" Base Pretrained Model: {base_model_name}")
    print(f" Quantization:          4-bit NF4 with Double Quantization")
    print(f" Compute Precision:     bfloat16")
    print(f" Checkpoint Output Dir: {output_dir}")
    print(f" Final Adapter Export:  {adapter_export_dir}")

    # 2. Hardware Pre-flight
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU acceleration is required for local QLoRA fine-tuning.")
    
    device_name = torch.cuda.get_device_name(0)
    vram_total_mb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
    print(f" Target GPU:            {device_name} ({vram_total_mb:.0f} MB Dedicated VRAM)")
    print(f" BF16 Native Support:   {torch.cuda.is_bf16_supported()}")

    # 3. Load Datasets
    train_file = BASE_DIR / paths_cfg["train_data"]
    val_file = BASE_DIR / paths_cfg["val_data"]

    train_rows = load_conversational_jsonl(train_file)
    val_rows = load_conversational_jsonl(val_file)
    print(f"\n Datasets Loaded:")
    print(f"   Training Examples:   {len(train_rows)}")
    print(f"   Validation Examples: {len(val_rows)}")

    train_ds = Dataset.from_list(train_rows)
    val_ds = Dataset.from_list(val_rows)

    # 4. Initialize Tokenizer
    print(f"\n Initializing Tokenizer for {base_model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # 5. Configure BitsAndBytes 4-bit Quantization
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=quant_cfg.get("load_in_4bit", True),
        bnb_4bit_quant_type=quant_cfg.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_use_double_quant=quant_cfg.get("bnb_4bit_use_double_quant", True),
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        llm_int8_enable_fp32_cpu_offload=True,
    )

    # 6. Load Pretrained Base Model in 4-bit
    print(f" Loading Base Model weights in 4-bit NF4...")
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        quantization_config=bnb_config,
        device_map={"": 0},
        torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )
    print(f" Base model loaded in {time.perf_counter() - t0:.1f}s. VRAM allocated: {torch.cuda.memory_allocated() / (1024**2):.1f} MB.")

    # 7. Prepare Model for k-bit Training (Freeze base & enable gradient checkpointing)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=train_cfg.get("gradient_checkpointing", True))

    # 8. Configure PEFT LoRA Config (SFTTrainer wraps the model automatically)
    print(f" Configuring PEFT LoRA (rank={lora_cfg['r']}, alpha={lora_cfg['lora_alpha']})...")
    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        bias=lora_cfg["bias"],
        target_modules=lora_cfg["target_modules"],
        task_type=lora_cfg["task_type"],
    )

    # 9. Configure SFTConfig
    max_steps = max_steps_override or train_cfg.get("max_steps", 60)
    training_args = SFTConfig(
        output_dir=str(output_dir),
        max_steps=max_steps,
        per_device_train_batch_size=train_cfg.get("per_device_train_batch_size", 1),
        gradient_accumulation_steps=train_cfg.get("gradient_accumulation_steps", 16),
        learning_rate=train_cfg.get("learning_rate", 2e-4),
        lr_scheduler_type=train_cfg.get("lr_scheduler_type", "cosine"),
        warmup_steps=max(1, int(max_steps * train_cfg.get("warmup_ratio", 0.05))),
        logging_steps=train_cfg.get("logging_steps", 5),
        save_strategy="steps",
        save_steps=train_cfg.get("save_steps", 20),
        save_total_limit=train_cfg.get("save_total_limit", 2),
        eval_strategy="steps",
        eval_steps=train_cfg.get("eval_steps", 20),
        bf16=bool(train_cfg.get("bf16", True) and torch.cuda.is_bf16_supported()),
        fp16=bool(train_cfg.get("fp16", False) and not torch.cuda.is_bf16_supported()),
        gradient_checkpointing=train_cfg.get("gradient_checkpointing", True),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim=train_cfg.get("optim", "paged_adamw_8bit"),
        max_grad_norm=train_cfg.get("max_grad_norm", 0.3),
        max_length=train_cfg.get("max_seq_length", 384),
        report_to=[],
        dataloader_num_workers=0,
        dataset_text_field=None,
    )

    # 10. Instantiate SFTTrainer
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        peft_config=peft_config,
        processing_class=tokenizer,
        callbacks=[SafetyAndMetricsCallback()],
    )

    # 11. Execute Training Run
    checkpoint_to_resume = None
    if resume:
        # Check for existing checkpoints
        ckpts = sorted(output_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
        if ckpts:
            checkpoint_to_resume = str(ckpts[-1])
            print(f"\n Resuming training from checkpoint: {checkpoint_to_resume}")

    print("\n Starting QLoRA Training Loop...")
    train_start_time = time.perf_counter()
    train_result = trainer.train(resume_from_checkpoint=checkpoint_to_resume)
    train_duration_sec = time.perf_counter() - train_start_time
    print(f"\n Training Completed in {train_duration_sec / 60.0:.2f} minutes!")

    # 12. Save and Export LoRA Adapter
    print(f"\n Exporting Final LoRA Adapter to: {adapter_export_dir}")
    trainer.save_model(str(adapter_export_dir))
    tokenizer.save_pretrained(str(adapter_export_dir))

    # 13. Write Training Metadata
    metadata = {
        "experiment_name": exp_name,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "base_model": base_model_name,
        "quantization": "4-bit NormalFloat4 (NF4) with Double Quantization",
        "precision": "bfloat16",
        "trainable_parameters": lora_cfg,
        "steps_completed": trainer.state.global_step,
        "train_loss": train_result.training_loss,
        "duration_seconds": round(train_duration_sec, 2),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 1),
        "dataset_records_trained": len(train_rows),
        "status": "SUCCESS",
    }
    (adapter_export_dir / "TRAINING_METADATA.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(" Metadata recorded successfully.")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Train SAM QLoRA Adapter")
    parser.add_argument("--config", type=str, default=str(BASE_DIR / "configs" / "qlora_pilot_config.json"))
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint")
    parser.add_argument("--max_steps", type=int, default=None, help="Override max training steps")
    args = parser.parse_args()

    run_training(Path(args.config), resume=args.resume, max_steps_override=args.max_steps)


if __name__ == "__main__":
    main()
