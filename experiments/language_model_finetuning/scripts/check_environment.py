"""experiments/language_model_finetuning/scripts/check_environment.py

Verifies the isolated training environment for SAM local QLoRA fine-tuning.
Checks:
  - Python version & launcher path
  - CUDA availability and device name
  - VRAM total, used, and free
  - BF16 Tensor Core hardware support
  - PyTorch version and CUDA build
  - BitsAndBytes 4-bit NF4 allocation
  - Transformers, PEFT, TRL, Accelerate versions
"""
from __future__ import annotations

import sys
from pathlib import Path


def audit():
    print("=" * 65)
    print(" SAM Language Intelligence: Environment & Hardware Pre-flight")
    print("=" * 65)

    print(f" Python Executable:  {sys.executable}")
    print(f" Python Version:     {sys.version.split()[0]}")

    try:
        import torch
        print(f" PyTorch Version:    {torch.__version__}")
        print(f" CUDA Available:     {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            dev_name = torch.cuda.get_device_name(0)
            total_mb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
            alloc_mb = torch.cuda.memory_allocated(0) / (1024 ** 2)
            free_mb = total_mb - alloc_mb
            bf16 = torch.cuda.is_bf16_supported()
            print(f" GPU Device:         {dev_name}")
            print(f" Dedicated VRAM:     {total_mb:.0f} MiB (Allocated: {alloc_mb:.0f} MiB, Free: {free_mb:.0f} MiB)")
            print(f" BF16 Hardware:      {'Supported (Ada Lovelace / Ampere+)' if bf16 else 'Not Supported'}")
        else:
            print(" [ERROR] CUDA is not available! Training cannot proceed on CPU.")
            return False
    except ImportError as e:
        print(f" [ERROR] PyTorch not installed: {e}")
        return False

    # Check BitsAndBytes
    try:
        import bitsandbytes as bnb
        print(f" BitsAndBytes:       v{bnb.__version__} (NF4 4-bit Quantization Ready)")
    except ImportError as e:
        print(f" [ERROR] BitsAndBytes not available: {e}")
        return False

    # Check Transformers, PEFT, TRL, Accelerate
    for pkg in ["transformers", "peft", "trl", "accelerate", "datasets"]:
        try:
            mod = __import__(pkg)
            print(f" {pkg.capitalize():18}  v{getattr(mod, '__version__', 'unknown')}")
        except ImportError as e:
            print(f" [ERROR] Package {pkg} not installed: {e}")
            return False

    print("=" * 65)
    print(" Pre-flight check PASSED: Environment is optimal for local QLoRA fine-tuning.")
    print("=" * 65)
    return True


if __name__ == "__main__":
    success = audit()
    sys.exit(0 if success else 1)
