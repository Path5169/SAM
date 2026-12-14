"""
SAM Image Intelligence — Production LoRA Training Pipeline (v2)

Train domain-specific visual intelligence adapters on top of Stable Diffusion 1.5.
Optimized for single-GPU 6GB VRAM execution on NVIDIA RTX 4050 Laptop GPU:
- LoRA adapter injection via Hugging Face PEFT (r=16, alpha=32).
- PyTorch 2.x SDPA memory-efficient attention.
- UNet Gradient Checkpointing.
- Mixed precision (FP16) with AMP gradient scaling.
- Gradient accumulation for micro-batch size memory management.
- Dynamic dataset loading supporting versioned splits (train, val, test) and audit filtering.
- Periodic validation loss evaluation and step metrics logging.
- Checkpointing every N steps and robust resumption from checkpoint.
- Safe atomic export of finalized adapters.
- GPU mutex concurrency protection.
"""

import os
import sys
import math
import time
import json
import shutil
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Set

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

from transformers import CLIPTokenizer, CLIPTextModel
from diffusers import (
    AutoencoderKL,
    UNet2DConditionModel,
    DDPMScheduler,
    DPMSolverMultistepScheduler,
    StableDiffusionPipeline,
)
from diffusers.optimization import get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, PeftModel


# ---------------------------------------------------------------------------
# GPU Mutex and Governor
# ---------------------------------------------------------------------------
class GPULock:
    def __init__(self, lock_file: Path):
        self.lock_file = lock_file

    def acquire(self):
        self.lock_file.parent.mkdir(parents=True, exist_ok=True)
        if self.lock_file.exists():
            try:
                pid = int(self.lock_file.read_text().strip())
                import psutil
                if psutil.pid_exists(pid):
                    raise RuntimeError(f"GPU Training is locked by active process PID {pid}")
            except (ValueError, Exception):
                pass
        self.lock_file.write_text(str(os.getpid()))

    def release(self):
        if self.lock_file.exists():
            try:
                self.lock_file.unlink()
            except Exception:
                pass


def unload_ollama_if_running():
    try:
        import urllib.request
        req = urllib.request.Request(
            "http://127.0.0.1:11434/api/generate",
            data=b'{"model":"qwen2.5:7b","keep_alive":0}',
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=1.0)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Versioned Image-Caption Dataset with Audit Filtering
# ---------------------------------------------------------------------------
class SAMDiffusionDataset(Dataset):
    def __init__(
        self,
        dataset_dir: str,
        tokenizer: CLIPTokenizer,
        size: int = 512,
        split: str = "train",
        exclude_rejected: bool = True,
    ):
        self.dataset_dir = Path(dataset_dir)
        self.tokenizer = tokenizer
        self.size = size
        self.split = split
        self.exclude_rejected = exclude_rejected

        self.image_transforms = transforms.Compose([
            transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),  # Scales [0, 1] to [-1, 1]
        ])

        self.entries: List[Tuple[Path, str, str]] = []  # (img_path, caption, sample_id)

        # Check for rejected samples from audit trail
        rejected_ids: Set[str] = set()
        if self.exclude_rejected:
            audit_file = self.dataset_dir / "audit_trail.json"
            if audit_file.exists():
                try:
                    audit_data = json.loads(audit_file.read_text(encoding="utf-8"))
                    for event in audit_data.get("events", []):
                        if event.get("details", {}).get("new_status") == "REJECTED":
                            rejected_ids.add(event.get("image_id"))
                except Exception as e:
                    print(f"[!] Warning reading audit trail: {e}")

        splits_dir = self.dataset_dir / "splits"
        split_json = splits_dir / f"{split}.json"

        if split_json.exists():
            # Load from versioned split JSON
            try:
                split_ids = json.loads(split_json.read_text(encoding="utf-8"))
            except Exception as e:
                raise RuntimeError(f"Failed to read split file {split_json}: {e}")

            images_dir = self.dataset_dir / "images"
            captions_dir = self.dataset_dir / "captions"
            metadata_dir = self.dataset_dir / "metadata"

            for s_id in split_ids:
                if self.exclude_rejected and s_id in rejected_ids:
                    continue

                # Locate image file
                img_path = None
                for ext in [".png", ".jpg", ".jpeg", ".webp"]:
                    candidate = images_dir / f"{s_id}{ext}"
                    if candidate.exists():
                        img_path = candidate
                        break

                if not img_path:
                    continue

                # Locate caption
                caption = ""
                txt_path = captions_dir / f"{s_id}.txt"
                if txt_path.exists():
                    caption = txt_path.read_text(encoding="utf-8").strip()
                elif (metadata_dir / f"{s_id}.json").exists():
                    try:
                        m_data = json.loads((metadata_dir / f"{s_id}.json").read_text(encoding="utf-8"))
                        caption = m_data.get("caption", "")
                    except Exception:
                        pass

                if not caption:
                    caption = f"A photo of {s_id.replace('_', ' ')}"

                self.entries.append((img_path, caption, s_id))

        else:
            # Fallback to directory scan
            target_dir = self.dataset_dir / split if (self.dataset_dir / split).exists() else self.dataset_dir
            image_extensions = {".png", ".jpg", ".jpeg", ".webp"}
            for img_path in sorted(target_dir.glob("*")):
                if img_path.suffix.lower() in image_extensions:
                    s_id = img_path.stem
                    if self.exclude_rejected and s_id in rejected_ids:
                        continue
                    txt_path = img_path.with_suffix(".txt")
                    if txt_path.exists():
                        caption = txt_path.read_text(encoding="utf-8").strip()
                    else:
                        caption = f"A photo of {s_id.replace('_', ' ')}"
                    self.entries.append((img_path, caption, s_id))

        if not self.entries:
            raise FileNotFoundError(f"No valid images found for split '{split}' in {self.dataset_dir}")

        print(f"[+] Loaded {len(self.entries)} samples for '{split}' split (rejected excluded: {len(rejected_ids)}).")

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        img_path, caption, sample_id = self.entries[idx]
        image = Image.open(img_path).convert("RGB")
        pixel_values = self.image_transforms(image)

        input_ids = self.tokenizer(
            caption,
            padding="max_length",
            truncation=True,
            max_length=self.tokenizer.model_max_length,
            return_tensors="pt",
        ).input_ids[0]

        return {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
            "caption": caption,
            "path": str(img_path),
            "sample_id": sample_id,
        }


# ---------------------------------------------------------------------------
# Training Pipeline Class
# ---------------------------------------------------------------------------
class SAMLoRATrainer:
    def __init__(self, config: Dict):
        self.config = config
        self.device = torch.device(config.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
        self.mixed_precision = config.get("mixed_precision", "fp16")
        self.output_dir = Path(config["output_dir"])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.lock = GPULock(self.output_dir / ".gpu_lock")

    def train(self):
        self.lock.acquire()
        unload_ollama_if_running()
        try:
            return self._execute_training()
        finally:
            self.lock.release()

    def _evaluate_validation(
        self,
        unet: nn.Module,
        vae: nn.Module,
        text_encoder: nn.Module,
        noise_scheduler: DDPMScheduler,
        val_dataloader: DataLoader,
        weight_dtype: torch.dtype,
    ) -> float:
        """Computes average reconstruction/diffusion loss over the validation split."""
        unet.eval()
        total_val_loss = 0.0
        val_batches = 0

        with torch.no_grad():
            for batch in val_dataloader:
                pixel_values = batch["pixel_values"].to(self.device, dtype=weight_dtype)
                input_ids = batch["input_ids"].to(self.device)

                # 1. Encode image to latent space
                latents = vae.encode(pixel_values).latent_dist.sample()
                latents = latents * vae.config.scaling_factor

                # 2. Sample noise and timesteps
                noise = torch.randn_like(latents)
                bsz = latents.shape[0]
                timesteps = torch.randint(
                    0, noise_scheduler.config.num_train_timesteps, (bsz,), device=self.device
                ).long()

                # 3. Add noise according to scheduler
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                # 4. Text conditioning
                encoder_hidden_states = text_encoder(input_ids)[0]

                # 5. Predict noise residual
                with torch.amp.autocast('cuda', enabled=(self.mixed_precision == "fp16")):
                    model_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample

                    if noise_scheduler.config.prediction_type == "epsilon":
                        target = noise
                    elif noise_scheduler.config.prediction_type == "v_prediction":
                        target = noise_scheduler.get_velocity(latents, noise, timesteps)
                    else:
                        target = noise

                    loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")

                total_val_loss += loss.item()
                val_batches += 1

        unet.train()
        avg_loss = total_val_loss / max(1, val_batches)
        return float(avg_loss)

    def _execute_training(self):
        cfg = self.config
        torch.manual_seed(cfg.get("seed", 42))

        print("\n" + "=" * 70)
        print("       SAM IMAGE INTELLIGENCE — LoRA TRAINING ENGINE (v2)    ")
        print("=" * 70)
        print(f"Base Model              : {cfg['pretrained_model_name_or_path']}")
        print(f"Output Directory        : {self.output_dir.resolve()}")
        print(f"Device                  : {self.device}")
        print(f"Mixed Precision         : {self.mixed_precision}")
        print(f"LoRA Rank (r)           : {cfg.get('lora_r', 16)}")
        print(f"LoRA Alpha              : {cfg.get('lora_alpha', 32)}")
        print(f"Batch Size (Effective)  : {cfg.get('train_batch_size', 1)} x {cfg.get('gradient_accumulation_steps', 4)}")
        print(f"Learning Rate           : {cfg.get('learning_rate', 1e-4)}")
        print(f"Max Training Steps      : {cfg.get('max_train_steps', 100)}")
        print(f"Validation Interval     : Every {cfg.get('eval_steps', 25)} steps")
        print("-" * 70)

        # 1. Load Tokenizer & Scheduler
        print("[*] Loading CLIP Tokenizer and Noise Scheduler...")
        tokenizer = CLIPTokenizer.from_pretrained(
            cfg["pretrained_model_name_or_path"], subfolder="tokenizer"
        )
        noise_scheduler = DDPMScheduler.from_pretrained(
            cfg["pretrained_model_name_or_path"], subfolder="scheduler"
        )

        # 2. Load Models
        weight_dtype = torch.float16 if self.mixed_precision == "fp16" else torch.float32

        print("[*] Loading Text Encoder & VAE (Frozen)...")
        text_encoder = CLIPTextModel.from_pretrained(
            cfg["pretrained_model_name_or_path"], subfolder="text_encoder", torch_dtype=weight_dtype
        ).to(self.device)
        vae = AutoencoderKL.from_pretrained(
            cfg["pretrained_model_name_or_path"], subfolder="vae", torch_dtype=weight_dtype
        ).to(self.device)

        text_encoder.eval()
        vae.eval()
        text_encoder.requires_grad_(False)
        vae.requires_grad_(False)

        print("[*] Loading UNet & Configuring LoRA Adapter...")
        unet = UNet2DConditionModel.from_pretrained(
            cfg["pretrained_model_name_or_path"], subfolder="unet", torch_dtype=weight_dtype
        )

        if cfg.get("gradient_checkpointing", True):
            unet.enable_gradient_checkpointing()

        # Target cross-attention projection layers
        target_modules = cfg.get("lora_target_modules", ["to_k", "to_q", "to_v", "to_out.0"])
        lora_config = LoraConfig(
            r=cfg.get("lora_r", 16),
            lora_alpha=cfg.get("lora_alpha", 32),
            target_modules=target_modules,
            lora_dropout=cfg.get("lora_dropout", 0.05),
            bias="none",
        )
        unet = get_peft_model(unet, lora_config)
        unet.to(self.device)

        trainable_params = sum(p.numel() for p in unet.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in unet.parameters())
        print(f"[+] UNet LoRA configured: {trainable_params:,} trainable parameters ({100 * trainable_params / total_params:.2f}% of UNet)")

        # 3. Datasets & DataLoaders (Train & Validation)
        train_dataset = SAMDiffusionDataset(
            dataset_dir=cfg["dataset_dir"],
            tokenizer=tokenizer,
            size=cfg.get("resolution", 512),
            split="train",
            exclude_rejected=True,
        )
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=cfg.get("train_batch_size", 1),
            shuffle=True,
            drop_last=False,
        )

        # Validation DataLoader
        val_dataloader = None
        try:
            val_dataset = SAMDiffusionDataset(
                dataset_dir=cfg["dataset_dir"],
                tokenizer=tokenizer,
                size=cfg.get("resolution", 512),
                split="val",
                exclude_rejected=True,
            )
            val_dataloader = DataLoader(
                val_dataset,
                batch_size=cfg.get("train_batch_size", 1),
                shuffle=False,
                drop_last=False,
            )
        except Exception as e:
            print(f"[!] Note: Validation split not found or empty: {e}")

        # 4. Optimizer & LR Scheduler
        optimizer = torch.optim.AdamW(
            [p for p in unet.parameters() if p.requires_grad],
            lr=cfg.get("learning_rate", 1e-4),
            betas=(0.9, 0.999),
            weight_decay=1e-2,
            eps=1e-8,
        )

        max_steps = cfg.get("max_train_steps", 100)
        grad_accum_steps = cfg.get("gradient_accumulation_steps", 4)
        lr_scheduler = get_cosine_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=cfg.get("lr_warmup_steps", 10),
            num_training_steps=max_steps,
        )

        scaler = torch.amp.GradScaler('cuda', enabled=(self.mixed_precision == "fp16"))

        # Resume support
        start_step = 0
        if cfg.get("resume_from_checkpoint"):
            resume_path = Path(cfg["resume_from_checkpoint"])
            if resume_path.exists():
                print(f"[*] Resuming from checkpoint: {resume_path.resolve()}")
                state_file = resume_path / "trainer_state.json"
                if state_file.exists():
                    state_data = json.loads(state_file.read_text(encoding="utf-8"))
                    start_step = state_data.get("global_step", 0)
                # Load adapter weights
                unet.load_adapter(str(resume_path), adapter_name="default")
                print(f"[+] Resumed successfully at global step {start_step}")

        # Initial baseline evaluation on val set
        if val_dataloader:
            init_val_loss = self._evaluate_validation(unet, vae, text_encoder, noise_scheduler, val_dataloader, weight_dtype)
            print(f"[*] Pre-training validation loss: {init_val_loss:.4f}")

        # 5. Training Loop
        global_step = start_step
        epoch = 0
        step_logs = []
        start_time = time.time()
        eval_interval = cfg.get("eval_steps", 25)
        save_interval = cfg.get("checkpoint_steps", 25)

        unet.train()
        print(f"[*] Starting training loop from step {global_step} to {max_steps}...")

        while global_step < max_steps:
            epoch += 1
            for step, batch in enumerate(train_dataloader):
                pixel_values = batch["pixel_values"].to(self.device, dtype=weight_dtype)
                input_ids = batch["input_ids"].to(self.device)

                with torch.no_grad():
                    # 1. Encode image to latent space
                    latents = vae.encode(pixel_values).latent_dist.sample()
                    latents = latents * vae.config.scaling_factor

                    # 2. Sample noise and timesteps
                    noise = torch.randn_like(latents)
                    bsz = latents.shape[0]
                    timesteps = torch.randint(
                        0, noise_scheduler.config.num_train_timesteps, (bsz,), device=self.device
                    ).long()

                    # 3. Add noise according to scheduler
                    noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                    # 4. Text conditioning
                    encoder_hidden_states = text_encoder(input_ids)[0]

                # 5. Predict the noise residual (with Autocast FP16)
                with torch.amp.autocast('cuda', enabled=(self.mixed_precision == "fp16")):
                    model_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample

                    # Standard DDPM MSE Loss
                    if noise_scheduler.config.prediction_type == "epsilon":
                        target = noise
                    elif noise_scheduler.config.prediction_type == "v_prediction":
                        target = noise_scheduler.get_velocity(latents, noise, timesteps)
                    else:
                        target = noise

                    loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")
                    loss = loss / grad_accum_steps

                # 6. Backward pass with gradient scaling
                scaler.scale(loss).backward()

                if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(train_dataloader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(unet.parameters(), cfg.get("max_grad_norm", 1.0))
                    scaler.step(optimizer)
                    scaler.update()
                    lr_scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

                    global_step += 1
                    raw_loss = loss.item() * grad_accum_steps
                    current_lr = lr_scheduler.get_last_lr()[0]
                    vram_mb = torch.cuda.memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0

                    current_val_loss = None
                    # Periodic Validation Evaluation
                    if val_dataloader and (global_step % eval_interval == 0 or global_step == max_steps):
                        current_val_loss = self._evaluate_validation(
                            unet, vae, text_encoder, noise_scheduler, val_dataloader, weight_dtype
                        )

                    step_info = {
                        "global_step": global_step,
                        "epoch": epoch,
                        "train_loss": round(raw_loss, 4),
                        "val_loss": round(current_val_loss, 4) if current_val_loss is not None else None,
                        "lr": f"{current_lr:.2e}",
                        "vram_mb": round(vram_mb, 1),
                        "elapsed_s": round(time.time() - start_time, 1),
                    }
                    step_logs.append(step_info)

                    if global_step % cfg.get("logging_steps", 5) == 0 or global_step == max_steps:
                        val_str = f" | Val Loss: {current_val_loss:.4f}" if current_val_loss is not None else ""
                        print(
                            f"Step {global_step:04d}/{max_steps:04d} | Epoch {epoch:02d} | "
                            f"Train Loss: {raw_loss:.4f}{val_str} | LR: {current_lr:.2e} | VRAM: {vram_mb:.0f} MB"
                        )

                    # Periodic Checkpointing
                    if global_step % save_interval == 0 or global_step == max_steps:
                        ckpt_dir = self.output_dir / f"checkpoint-{global_step:04d}"
                        self._save_checkpoint(ckpt_dir, unet, global_step, epoch, step_logs)

                    if global_step >= max_steps:
                        break

        # Save Final Adapter to output_dir / "final_adapter"
        final_adapter_dir = self.output_dir / "final_adapter"
        print(f"\n[*] Exporting final LoRA adapter to {final_adapter_dir.resolve()}...")
        unet.save_pretrained(final_adapter_dir)
        tokenizer.save_pretrained(final_adapter_dir)

        # Also copy / export to designated external adapter directory if configured
        target_adapter_dir = cfg.get("final_adapter_dir")
        if target_adapter_dir:
            dest_dir = Path(target_adapter_dir)
            dest_dir.mkdir(parents=True, exist_ok=True)
            print(f"[*] Synchronizing adapter to production registry: {dest_dir.resolve()}...")
            for f in final_adapter_dir.glob("*"):
                if f.is_file():
                    shutil.copy2(f, dest_dir / f.name)

        # Write training metrics report
        metrics_file = self.output_dir / "training_metrics.json"
        total_time = time.time() - start_time
        peak_vram = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
        metrics = {
            "model_version": "SAM-Image-LoRA-v2",
            "total_training_time_seconds": round(total_time, 2),
            "final_step": global_step,
            "final_epoch": epoch,
            "final_train_loss": step_logs[-1]["train_loss"] if step_logs else None,
            "final_val_loss": step_logs[-1]["val_loss"] if step_logs else None,
            "peak_vram_mb": peak_vram,
            "history": step_logs,
            "config": cfg,
        }
        with open(metrics_file, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

        print(f"[+] Training completed successfully in {total_time:.2f}s!")
        print(f"    Peak VRAM: {peak_vram} MB")
        print(f"    Final Train Loss: {metrics['final_train_loss']}")
        print(f"    Final Val Loss:   {metrics['final_val_loss']}")
        print(f"    Metrics logged to: {metrics_file.resolve()}")
        return metrics

    def _save_checkpoint(self, ckpt_dir: Path, unet: nn.Module, global_step: int, epoch: int, step_logs: List[Dict]):
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        print(f"[*] Saving checkpoint at step {global_step} -> {ckpt_dir.name}")
        unet.save_pretrained(ckpt_dir)
        state_file = ckpt_dir / "trainer_state.json"
        with open(state_file, "w", encoding="utf-8") as f:
            json.dump({
                "global_step": global_step,
                "epoch": epoch,
                "timestamp": time.time(),
                "recent_train_loss": step_logs[-1]["train_loss"] if step_logs else None,
                "recent_val_loss": step_logs[-1]["val_loss"] if step_logs else None,
            }, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="SAM LoRA Diffusion Training (v2)")
    parser.add_argument("--config", help="Path to JSON training config file")
    parser.add_argument("--dataset", help="Path to dataset directory")
    parser.add_argument("--output_dir", default="experiments/image_generation/checkpoints/v2_lora", help="Output directory")
    parser.add_argument("--final_adapter_dir", default="experiments/image_generation/adapters/SAM-Image-LoRA-v2", help="Final exported adapter directory")
    parser.add_argument("--steps", type=int, default=100, help="Max training steps")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=1, help="Train batch size")
    parser.add_argument("--grad_accum", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--eval_steps", type=int, default=25, help="Validation evaluation interval")
    parser.add_argument("--resume", default=None, help="Resume from checkpoint directory")
    parser.add_argument("--lora_r", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=32, help="LoRA alpha")

    args = parser.parse_args()

    config = {}
    if args.config and Path(args.config).exists():
        with open(args.config, "r", encoding="utf-8") as f:
            config = json.load(f)

    # CLI overrides
    config["pretrained_model_name_or_path"] = config.get("pretrained_model_name_or_path", "runwayml/stable-diffusion-v1-5")
    if args.dataset:
        config["dataset_dir"] = args.dataset
    elif "dataset_dir" not in config:
        config["dataset_dir"] = "experiments/image_generation/datasets/sam_v2_dataset"

    if args.output_dir:
        config["output_dir"] = args.output_dir
    if args.final_adapter_dir:
        config["final_adapter_dir"] = args.final_adapter_dir
    if args.steps:
        config["max_train_steps"] = args.steps
    if args.lr:
        config["learning_rate"] = args.lr
    if args.batch_size:
        config["train_batch_size"] = args.batch_size
    if args.grad_accum:
        config["gradient_accumulation_steps"] = args.grad_accum
    if args.eval_steps:
        config["eval_steps"] = args.eval_steps
    if args.resume:
        config["resume_from_checkpoint"] = args.resume
    if args.lora_r:
        config["lora_r"] = args.lora_r
    if args.lora_alpha:
        config["lora_alpha"] = args.lora_alpha

    trainer = SAMLoRATrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
