"""
Build high-quality conversational SFT records from SAM's normalized JSONL logs.

Each assistant turn becomes one example containing a bounded preceding
conversation context. This is preferable to training on isolated turns:
SAM learns how context, tone and recurring terminology affect the response.

The output is JSONL in the standard {"messages": [...]} conversational form.
"""
from __future__ import annotations
import argparse, json
from collections import defaultdict
from pathlib import Path

def _load(path: Path):
    by_conv = defaultdict(list)
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        try:
            x=json.loads(line)
            if x.get("role") in {"user","assistant"} and str(x.get("text","")).strip():
                by_conv[str(x.get("conversation_id","unknown"))].append(x)
        except Exception:
            continue
    for cid, turns in by_conv.items():
        turns.sort(key=lambda x: x.get("ts",""))
    return by_conv

def build(src: Path, out: Path, max_context_turns: int = 12, min_user_chars: int = 3) -> int:
    by_conv = _load(src)
    out.parent.mkdir(parents=True, exist_ok=True)
    n=0
    with out.open("w", encoding="utf-8") as f:
        for cid, turns in by_conv.items():
            for i, turn in enumerate(turns):
                if turn["role"] != "assistant":
                    continue
                context = turns[max(0, i-max_context_turns):i]
                if not any(x["role"]=="user" and len(x["text"].strip()) >= min_user_chars for x in context):
                    continue
                msgs=[{"role":x["role"],"content":x["text"]} for x in context]
                msgs.append({"role":"assistant","content":turn["text"]})
                f.write(json.dumps({"messages":msgs,"conversation_id":cid}, ensure_ascii=False)+"\n")
                n+=1
    return n

def build_from_turns(turns, out: Path, max_context_turns: int = 12, min_user_chars: int = 3) -> int:
    """Build SFT records directly from SAM RawTurn objects."""
    by_conv = defaultdict(list)
    for t in turns:
        if getattr(t, "role", None) in {"user", "assistant"} and str(getattr(t, "text", "")).strip():
            by_conv[str(getattr(t, "conversation_id", "unknown"))].append({
                "ts": getattr(t, "ts").isoformat(),
                "role": t.role,
                "text": t.text,
            })
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w", encoding="utf-8") as f:
        for cid, ts in by_conv.items():
            ts.sort(key=lambda x: x["ts"])
            for i, turn in enumerate(ts):
                if turn["role"] != "assistant":
                    continue
                context = ts[max(0, i-max_context_turns):i]
                if not any(x["role"] == "user" and len(x["text"].strip()) >= min_user_chars for x in context):
                    continue
                msgs = [{"role": x["role"], "content": x["text"]} for x in context]
                msgs.append({"role": "assistant", "content": turn["text"]})
                f.write(json.dumps({"messages": msgs, "conversation_id": cid}, ensure_ascii=False) + "\n")
                n += 1
    return n

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("--output", type=Path, default=Path("data/training/sam_conversations.jsonl"))
    ap.add_argument("--max-context-turns", type=int, default=12)
    args=ap.parse_args()
    print(f"Built {build(args.source,args.output,args.max_context_turns)} SFT examples -> {args.output}")

if __name__=="__main__":
    main()
