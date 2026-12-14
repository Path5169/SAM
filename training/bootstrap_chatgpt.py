"""
Bootstrap SAM's first personal LoRA adapter from a ChatGPT export.

Usage:
  python -m training.bootstrap_chatgpt /path/to/conversations.json

This imports locally, builds context-aware SFT data, selects a compatible
installed SAM reasoning model, and trains an adapter. It does NOT deploy the
adapter automatically because SAM's evaluation gate must approve it first.
"""
from __future__ import annotations
import argparse
from pathlib import Path
from .chatgpt_import import import_export
from .build_sft_dataset import build
from .weekly_pipeline import model_selection, train
from .weekly_pipeline.capabilities_compat import capability_from_name
from .weekly_pipeline.config import WeeklyPipelineConfig

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("export", type=Path)
    ap.add_argument("--work-dir", type=Path, default=Path("data/bootstrap_chatgpt"))
    args=ap.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    log=args.work_dir/"chatgpt_export.jsonl"
    sft=args.work_dir/"sft.jsonl"
    n=import_export(args.export, log)
    m=build(log, sft)
    print(f"Imported {n} turns; built {m} conversational examples.")
    if m < 20:
        raise SystemExit("Not enough valid assistant examples for the current training gate (minimum 20).")

    cfg=WeeklyPipelineConfig()
    registry, hardware=model_selection.detect_now(cfg.model_manifest_path)
    selection=model_selection.select_base_model(
        registry, hardware, capability_from_name(cfg.required_capability)
    )
    plan=model_selection.plan_lora_hyperparams(hardware.snapshot())
    if not selection.ok:
        raise SystemExit(selection.reason)
    print(f"Base model: {selection.model_path}")
    print(f"LoRA plan: {plan}")
    result=train.run_lora_finetune(
        args.work_dir, cfg.categories, selection, plan,
        args.work_dir/"adapter", "bootstrap_chatgpt"
    )
    if (result.adapter_path/"SKIPPED").exists():
        raise SystemExit((result.adapter_path/"SKIPPED").read_text())
    print(f"Adapter trained: {result.adapter_path}")
    print("NOT deployed automatically: run SAM's evaluation gate before making it current.")

if __name__=="__main__":
    main()
