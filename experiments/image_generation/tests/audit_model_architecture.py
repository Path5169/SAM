"""
Audit script for FLUX.1 [schnell] architecture, weights, and tensor representations.
Inspects actual runtime tensors, devices, dtypes, and memory footprint.
"""
import os
import sys
import json
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import psutil
from transformers import CLIPTextModel, CLIPTokenizer, T5Config, T5EncoderModel, T5TokenizerFast
from diffusers import FluxTransformer2DModel, GGUFQuantizationConfig, AutoencoderKL, FlowMatchEulerDiscreteScheduler
import safetensors.torch
import optimum.quanto

def get_process_ram_mb():
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)

def audit_flux_architecture():
    results = {}
    checkpoints_dir = PROJECT_ROOT / "experiments" / "image_generation" / "checkpoints" / "flux_schnell"
    base_repo = "Niansuh/FLUX.1-schnell"

    # 1. T5-XXL FP8 Audit
    print("--- 1. Auditing T5-XXL FP8 Text Encoder ---")
    t5_dir = checkpoints_dir / "t5_fp8"
    t5_weights_path = t5_dir / "model.safetensors"
    t5_config_path = t5_dir / "config.json"

    ram_before_t5 = get_process_ram_mb()
    t0 = time.perf_counter()

    cfg = T5Config.from_pretrained(str(t5_config_path))
    with torch.device("meta"):
        t5_model = T5EncoderModel(cfg)

    state_dict = safetensors.torch.load_file(str(t5_weights_path))
    qmap = {
        k[:-len(".weight._data")]: {"weights": "qfloat8", "activations": None}
        for k in state_dict.keys()
        if k.endswith(".weight._data")
    }
    optimum.quanto.requantize(t5_model, state_dict, qmap, device=torch.device("cpu"))
    t5_model.to(torch.bfloat16)

    t5_load_time = time.perf_counter() - t0
    ram_after_t5 = get_process_ram_mb()

    # Inspect sample tensor from T5
    sample_weight = t5_model.encoder.block[0].layer[0].SelfAttention.q.weight
    sample_dtype = str(sample_weight.dtype)
    sample_class = type(sample_weight).__name__
    sample_device = str(sample_weight.device)

    # Test T5 text encoding forward pass
    t5_tokenizer = T5TokenizerFast.from_pretrained(base_repo, subfolder="tokenizer_2")
    test_prompt = "A high-precision photorealistic autonomous system"
    t5_inputs = t5_tokenizer(test_prompt, padding="max_length", max_length=256, truncation=True, return_tensors="pt")
    with torch.no_grad():
        t5_out = t5_model(t5_inputs.input_ids)[0]

    t5_audit = {
        "config_vocab_size": cfg.vocab_size,
        "d_model": cfg.d_model,
        "num_layers": cfg.num_layers,
        "num_heads": cfg.num_heads,
        "load_time_seconds": round(t5_load_time, 3),
        "ram_consumption_mb": round(ram_after_t5 - ram_before_t5, 1),
        "sample_weight_class": sample_class,
        "sample_weight_dtype": sample_dtype,
        "device_placement": sample_device,
        "forward_output_shape": list(t5_out.shape),
        "forward_output_dtype": str(t5_out.dtype),
        "is_quantized": "WeightQBytesTensor" in sample_class or "QBytesTensor" in sample_class,
    }
    results["t5_xxl_audit"] = t5_audit
    print(f"  T5 Loaded: {t5_load_time:.2f}s | RAM: {ram_after_t5 - ram_before_t5:.1f} MB | Output Shape: {t5_out.shape} ({t5_out.dtype})")

    # Clean up T5 from RAM to test transformer
    del t5_model, t5_inputs, t5_out, state_dict
    torch.cuda.empty_cache()

    # 2. GGUF Transformer Audit
    print("--- 2. Auditing FLUX 12B Flow Transformer GGUF ---")
    transformer_path = checkpoints_dir / "flux1-schnell-Q3_K_S.gguf"
    if not transformer_path.exists():
        transformer_path = checkpoints_dir / "flux1-schnell-Q4_K_S.gguf"

    t0 = time.perf_counter()
    quant_config = GGUFQuantizationConfig(compute_dtype=torch.bfloat16)

    transformer = FluxTransformer2DModel.from_single_file(
        str(transformer_path),
        config=base_repo,
        subfolder="transformer",
        quantization_config=quant_config,
        torch_dtype=torch.bfloat16,
    )
    trans_load_time = time.perf_counter() - t0

    # Inspect transformer parameters & blocks
    num_params = sum(p.numel() for p in transformer.parameters())
    num_double_blocks = len(transformer.transformer_blocks) if hasattr(transformer, "transformer_blocks") else 0
    num_single_blocks = len(transformer.single_transformer_blocks) if hasattr(transformer, "single_transformer_blocks") else 0

    sample_param = next(transformer.parameters())

    trans_audit = {
        "file_path": str(transformer_path),
        "file_size_gb": round(transformer_path.stat().st_size / (1024**3), 2),
        "parameter_count": num_params,
        "num_double_blocks": num_double_blocks,
        "num_single_blocks": num_single_blocks,
        "load_time_seconds": round(trans_load_time, 3),
        "sample_param_dtype": str(sample_param.dtype),
        "sample_param_device": str(sample_param.device),
        "is_flow_transformer": num_double_blocks == 19 and num_single_blocks == 38,
    }
    results["flux_transformer_audit"] = trans_audit
    print(f"  Transformer Loaded: {trans_load_time:.2f}s | Blocks: {num_double_blocks} double + {num_single_blocks} single = {num_double_blocks+num_single_blocks} | Params: {num_params:,}")

    del transformer
    torch.cuda.empty_cache()

    # 3. CLIP Text Encoder & VAE Audit
    print("--- 3. Auditing CLIP Text Encoder & VAE ---")
    clip_tok = CLIPTokenizer.from_pretrained(base_repo, subfolder="tokenizer", local_files_only=True)
    clip_model = CLIPTextModel.from_pretrained(base_repo, subfolder="text_encoder", torch_dtype=torch.bfloat16, local_files_only=True)
    vae = AutoencoderKL.from_pretrained(base_repo, subfolder="vae", torch_dtype=torch.bfloat16, local_files_only=True)
    
    # Locate snapshot for scheduler
    from huggingface_hub import snapshot_download
    snapshot_dir = Path("C:/Users/PARTH/.cache/huggingface/hub/models--Niansuh--FLUX.1-schnell/snapshots/e69accbbbb51bd4722bc6ec9a3a2fa620e7ce7e5/scheduler")
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(str(snapshot_dir), local_files_only=True)

    clip_max_len = clip_tok.model_max_length
    vae_latent_channels = vae.config.latent_channels
    scheduler_steps = scheduler.config.num_train_timesteps

    clip_vae_audit = {
        "clip_model_class": type(clip_model).__name__,
        "clip_max_token_length": clip_max_len,
        "clip_dtype": str(next(clip_model.parameters()).dtype),
        "vae_model_class": type(vae).__name__,
        "vae_latent_channels": vae_latent_channels,
        "vae_scaling_factor": vae.config.scaling_factor,
        "scheduler_class": type(scheduler).__name__,
        "scheduler_train_timesteps": scheduler_steps,
    }
    results["clip_vae_scheduler_audit"] = clip_vae_audit
    print(f"  CLIP Max Len: {clip_max_len} | VAE Latent Channels: {vae_latent_channels} | Scheduler: {type(scheduler).__name__}")

    del clip_model, vae, scheduler

    output_path = PROJECT_ROOT / "experiments" / "image_generation" / "reports" / "FLUX_MODEL_ARCHITECTURE_AUDIT.json"
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[Audit Complete] Saved audit to: {output_path}")

if __name__ == "__main__":
    audit_flux_architecture()
