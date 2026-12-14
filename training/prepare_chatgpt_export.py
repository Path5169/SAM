"""
One-shot importer for a ChatGPT export:
    python -m training.prepare_chatgpt_export /path/to/conversations.json

Produces:
  data/conversation_log/chatgpt_export.jsonl
  data/training/sam_chatgpt_sft.jsonl

No network access is used.
"""
from __future__ import annotations
import argparse
from pathlib import Path
from .chatgpt_import import import_export
from .build_sft_dataset import build

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("export", type=Path)
    ap.add_argument("--log", type=Path, default=Path("data/conversation_log/chatgpt_export.jsonl"))
    ap.add_argument("--dataset", type=Path, default=Path("data/training/sam_chatgpt_sft.jsonl"))
    ap.add_argument("--max-context-turns", type=int, default=12)
    a=ap.parse_args()
    n=import_export(a.export,a.log)
    m=build(a.log,a.dataset,a.max_context_turns)
    print(f"Imported turns: {n}")
    print(f"SFT examples:   {m}")
    print(f"Dataset:        {a.dataset}")
if __name__=="__main__":
    main()
