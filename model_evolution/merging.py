"""Compatibility-gated, non-destructive MergeKit candidate planning."""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

from .adapters import AdapterManifest, assert_compatible


@dataclass(frozen=True)
class MergePlan:
    method: str
    adapters: tuple[str, ...]
    output_dir: str
    config: dict

    def write(self, path: Path | str) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2, sort_keys=True), encoding="utf-8")


def plan_merge(adapters: list[AdapterManifest], *, method: str, output_dir: Path | str) -> MergePlan:
    if method not in {"linear", "slerp", "ties", "dare", "task_arithmetic"}:
        raise ValueError("Unsupported merge method.")
    if len(adapters) < 2:
        raise ValueError("A merge needs at least two independently evaluated adapters.")
    for adapter in adapters:
        if not adapter.evaluation_report.get("passed"):
            raise ValueError(f"Adapter has not passed evaluation: {adapter.adapter_id}")
    for adapter in adapters[1:]: assert_compatible(adapters[0], adapter)
    target = Path(output_dir).resolve()
    if target.exists() and any(target.iterdir()):
        raise ValueError("Merge output directory must be new or empty; existing artifacts are never overwritten.")
    return MergePlan(method, tuple(adapter.adapter_id for adapter in adapters), str(target), {
        "base_model": adapters[0].base_model, "base_checkpoint_hash": adapters[0].base_checkpoint_hash,
        "tokenizer_id": adapters[0].tokenizer_id, "target_modules": adapters[0].target_modules,
        "requires_human_promotion": True,
    })
