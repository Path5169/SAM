"""
Import a ChatGPT data-export conversations.json into SAM's training source format.

Supports the current ChatGPT export shape:
  [{"title": ..., "mapping": {...}, "create_time": ...}, ...]

Output is append-only JSONL with:
  ts, role, text, conversation_id

This module deliberately does not send data anywhere. It only reads the
export file and writes local files.
"""
from __future__ import annotations
import argparse, json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

def _content_text(message: dict[str, Any]) -> str:
    content = message.get("content") or {}
    parts = content.get("parts")
    if isinstance(parts, list):
        out = []
        for p in parts:
            if isinstance(p, str):
                out.append(p)
            elif isinstance(p, dict) and isinstance(p.get("text"), str):
                out.append(p["text"])
        return "\n".join(x for x in out if x).strip()
    if isinstance(content, str):
        return content.strip()
    return ""

def _role(message: dict[str, Any]) -> str | None:
    role = ((message.get("author") or {}).get("role") or "").lower()
    if role in {"user", "assistant"}:
        return role
    return None

def _ts(value: Any, fallback: float) -> str:
    try:
        x = float(value)
    except (TypeError, ValueError):
        x = fallback
    return datetime.fromtimestamp(x, tz=timezone.utc).isoformat()

def iter_export(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Expected ChatGPT conversations export to be a JSON list.")
    for i, conv in enumerate(data):
        mapping = conv.get("mapping") or {}
        nodes = []
        for node_id, node in mapping.items():
            msg = (node or {}).get("message")
            if not isinstance(msg, dict):
                continue
            role = _role(msg)
            text = _content_text(msg)
            if not role or not text:
                continue
            nodes.append((
                msg.get("create_time") or node.get("create_time") or conv.get("create_time") or i,
                node_id, role, text
            ))
        nodes.sort(key=lambda x: (float(x[0]) if isinstance(x[0], (int,float)) else str(x[0]), x[1]))
        cid = str(conv.get("conversation_id") or conv.get("id") or conv.get("title") or f"conversation-{i}")
        for ts, _, role, text in nodes:
            yield {
                "ts": _ts(ts, i),
                "role": role,
                "text": text,
                "conversation_id": cid,
            }

def import_export(src: Path, out: Path) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out.open("w", encoding="utf-8") as f:
        for rec in iter_export(src):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    return count

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("export", type=Path, help="ChatGPT conversations.json")
    ap.add_argument("--output", type=Path, default=Path("data/conversation_log/chatgpt_export.jsonl"))
    args = ap.parse_args()
    n = import_export(args.export, args.output)
    print(f"Imported {n} user/assistant turns -> {args.output}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
