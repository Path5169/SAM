"""
training/weekly_pipeline/dataset_build.py

Takes categorized turns and writes them out as per-category JSONL under
dataset_output_dir/<week_id>/. Also writes review_queue.jsonl (low
confidence items awaiting your labeling) and removed_log.jsonl
(explicitly filtered noise, with a reason -- auditable, not silently
dropped, per the "noise removed" bucket in your original taxonomy).
"""
from __future__ import annotations

import json
from pathlib import Path

from .categorize import Labeled

_NOISE_MIN_LEN = 8  # chars; anything shorter is near-certainly noise ("ok", "yes", "lol")


def _is_noise(item: Labeled) -> str | None:
    text = item.turn.text.strip()
    if len(text) < _NOISE_MIN_LEN:
        return "too_short"
    if text.lower() in {"ok", "okay", "yes", "no", "thanks", "thank you", "sure"}:
        return "low_signal_ack"
    return None


def build_week_dataset(
    week_dir: Path,
    auto_labeled: list[Labeled],
    needs_review: list[Labeled],
) -> dict[str, int]:
    week_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}

    category_files = {
        cat: (week_dir / f"{cat}.jsonl").open("w", encoding="utf-8")
        for cat in {item.category for item in auto_labeled}
    }
    removed_f = (week_dir / "removed_log.jsonl").open("w", encoding="utf-8")
    review_f = (week_dir / "review_queue.jsonl").open("w", encoding="utf-8")

    try:
        for item in auto_labeled:
            noise_reason = _is_noise(item)
            if noise_reason:
                removed_f.write(json.dumps({
                    "text": item.turn.text, "reason": noise_reason,
                    "would_have_been": item.category,
                }) + "\n")
                continue
            rec = {
                "conversation_id": item.turn.conversation_id,
                "ts": item.turn.ts.isoformat(),
                "role": item.turn.role,
                "text": item.turn.text,
                "confidence": item.confidence,
                "label_reason": item.reason,
            }
            category_files[item.category].write(json.dumps(rec) + "\n")
            counts[item.category] = counts.get(item.category, 0) + 1

        for item in needs_review:
            review_f.write(json.dumps({
                "conversation_id": item.turn.conversation_id,
                "ts": item.turn.ts.isoformat(),
                "text": item.turn.text,
                "best_guess": item.category,
                "confidence": item.confidence,
                "reason": item.reason,
            }) + "\n")
        counts["review_queue"] = len(needs_review)
    finally:
        for f in category_files.values():
            f.close()
        removed_f.close()
        review_f.close()

    return counts
