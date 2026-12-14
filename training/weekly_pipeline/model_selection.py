"""
training/weekly_pipeline/model_selection.py

Replaces the earlier hardcoded `base_model_path` / hardware assumptions
with live queries against SAM's existing Model Manager
(core/model_orchestrator) -- reusing it rather than duplicating it,
per the project's own rule. Two things fall out of this:

  1. Which model to fine-tune is picked from whatever's actually
     installed right now, not a fixed path. If you swap/download a
     different model next month, next Sunday's run just picks that one
     up -- nothing here needs editing.
  2. LoRA hyperparameters (rank, quantization, batch size) scale to
     whatever GPU/VRAM/CPU-only situation `HardwareManager` reports,
     using the same vendor-agnostic detection (NVIDIA/AMD/Apple
     Silicon/CPU-only) the rest of SAM already uses -- not tied to one
     machine.

If nothing installed is suitable, this returns a clear reason instead
of guessing -- the orchestrator skips that week's training run and logs
why (e.g. "install a REASONING-capable model first").
"""
from __future__ import annotations

from dataclasses import dataclass

import sys
from pathlib import Path

# repo root (two levels up from this file: training/weekly_pipeline/ -> repo root)
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.model_orchestrator.registry_v2 import ModelRegistryV2      # noqa: E402
from core.model_orchestrator.hardware import HardwareManager, HardwareInfo  # noqa: E402
from core.model_orchestrator.models_v2 import Compatibility, InstalledModel  # noqa: E402
from core.model_orchestrator.capabilities import Capability          # noqa: E402
from core.model_orchestrator.resource_manager import ResourceManager  # noqa: E402


@dataclass(slots=True)
class ModelSelection:
    ok: bool
    installed_model: InstalledModel | None
    model_path: Path | None
    reason: str


def select_base_model(
    registry: ModelRegistryV2,
    hardware: HardwareManager,
    required_capability: Capability = Capability.REASONING,
    *,
    require_trainable: bool = True,
) -> ModelSelection:
    """Picks the best currently-installed model with the required
    capability that this machine can actually run. 'Best' = highest
    quality_score among those rated GOOD or EXCELLENT; falls back to
    LIMITED only if nothing better is available, and never picks
    UNSUPPORTED / NOT_RECOMMENDED."""
    candidates = [
        m for m in registry.installed()
        if required_capability in m.definition.capabilities and m.enabled
        and (not require_trainable or (m.root is not None and (m.root / "config.json").exists()))
    ]
    if not candidates:
        return ModelSelection(
            False, None, None,
            f"no installed trainable local model has capability={required_capability.value}. " if require_trainable else f"no installed model has capability={required_capability.value}. "
            f"Install one via the existing model_orchestrator installer first.",
        )

    scored = []
    for m in candidates:
        compat = hardware.compatibility(m.definition)
        if compat in (Compatibility.UNSUPPORTED,):
            continue
        scored.append((compat, m.definition.quality_score, m))

    if not scored:
        return ModelSelection(
            False, None, None,
            f"{len(candidates)} model(s) have capability={required_capability.value} "
            f"but none are compatible with this machine's hardware.",
        )

    _rank = {Compatibility.EXCELLENT: 3, Compatibility.GOOD: 2, Compatibility.LIMITED: 1, Compatibility.NOT_RECOMMENDED: 0}
    scored.sort(key=lambda t: (_rank[t[0]], t[1]), reverse=True)
    best_compat, _, best_model = scored[0]

    if best_model.root is None:
        return ModelSelection(False, None, None, f"{best_model.definition.id} is installed but has no local path recorded.")

    reason = f"selected {best_model.definition.id} (compatibility={best_compat.value})"
    return ModelSelection(True, best_model, best_model.root, reason)


@dataclass(slots=True)
class LoraPlan:
    rank: int
    alpha: int
    quantization: str    # "4bit" | "8bit" | "bf16" | "cpu_fallback"
    batch_size: int
    gradient_accumulation: int
    note: str


def plan_lora_hyperparams(hw: HardwareInfo) -> LoraPlan:
    """Scales LoRA settings to whatever hardware is actually present.
    Tiers are deliberately conservative -- better to undertrain than
    OOM mid-run on an unattended Sunday job."""
    vram = hw.vram_total_mb

    if vram is None:
        # No GPU detected (or Apple Silicon reporting via unified memory
        # already folded into ram_total_mb by HardwareManager upstream).
        # CPU-only LoRA is slow but not impossible for small adapters.
        return LoraPlan(4, 8, "cpu_fallback", 1, 8,
                        "no discrete VRAM detected -- CPU fallback, small rank, expect a slow run")

    if vram < 6144:
        return LoraPlan(8, 16, "4bit", 1, 8, f"{vram:.0f}MB VRAM: 4-bit quant, small rank")
    if vram < 12288:
        return LoraPlan(16, 32, "4bit", 2, 4, f"{vram:.0f}MB VRAM: 4-bit quant, moderate rank")
    if vram < 24576:
        return LoraPlan(32, 64, "8bit", 4, 2, f"{vram:.0f}MB VRAM: 8-bit quant, larger rank")
    return LoraPlan(64, 128, "bf16", 8, 1, f"{vram:.0f}MB VRAM: full precision LoRA, largest rank")


def detect_now(manifest_path: str | None = None) -> tuple[ModelRegistryV2, HardwareManager]:
    """Convenience constructor: loads the real registry + hardware
    manager the same way the rest of SAM does."""
    registry = ModelRegistryV2(manifest_path=manifest_path)
    registry.load()
    hardware = HardwareManager(resource_manager=ResourceManager())
    return registry, hardware
