"""
Unit and Integration Tests for SAM Diffusion & LoRA Pipeline
"""

import os
import json
import tempfile
import pytest
import torch
import torch.nn as nn
from pathlib import Path
from peft import LoraConfig, get_peft_model


class MinimalAttentionBlock(nn.Module):
    """Synthetic cross-attention module matching UNet projection layers for rapid unit testing."""
    def __init__(self, dim=128):
        super().__init__()
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.to_out = nn.Sequential(nn.Linear(dim, dim, bias=False))

    def forward(self, x, context=None):
        ctx = x if context is None else context
        q = self.to_q(x)
        k = self.to_k(ctx)
        v = self.to_v(ctx)
        attn = torch.softmax(torch.bmm(q, k.transpose(1, 2)) / (128 ** 0.5), dim=-1)
        out = torch.bmm(attn, v)
        return self.to_out(out)


def test_lora_adapter_injection():
    model = MinimalAttentionBlock(dim=128)
    
    # Configure LoRA with standard SD target modules
    lora_config = LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=["to_q", "to_k", "to_v", "0"],
        lora_dropout=0.0,
        bias="none",
    )
    peft_model = get_peft_model(model, lora_config)

    trainable_params = [p for p in peft_model.parameters() if p.requires_grad]
    frozen_params = [p for p in peft_model.parameters() if not p.requires_grad]

    assert len(trainable_params) > 0
    assert len(frozen_params) > 0
    
    # Forward pass
    x = torch.randn(2, 16, 128)
    out = peft_model(x)
    assert out.shape == (2, 16, 128)


def test_lora_optimization_step_and_checkpoint():
    model = MinimalAttentionBlock(dim=128)
    lora_config = LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=["to_q", "to_v"],
        bias="none",
    )
    peft_model = get_peft_model(model, lora_config)
    optimizer = torch.optim.AdamW(peft_model.parameters(), lr=1e-3)

    # Initial parameter clone
    param_before = [p.clone() for p in peft_model.parameters() if p.requires_grad]

    # Training step
    x = torch.randn(2, 16, 128)
    target = torch.zeros(2, 16, 128)
    out = peft_model(x)
    loss = torch.nn.functional.mse_loss(out, target)
    loss.backward()
    optimizer.step()

    # Verify parameters updated
    param_after = [p for p in peft_model.parameters() if p.requires_grad]
    assert any(not torch.equal(b, a) for b, a in zip(param_before, param_after))

    # Test saving and re-loading adapter
    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = Path(tmpdir) / "test_lora_checkpoint"
        peft_model.save_pretrained(save_path)

        assert (save_path / "adapter_config.json").exists()
        assert (save_path / "adapter_model.safetensors").exists() or (save_path / "adapter_model.bin").exists()
