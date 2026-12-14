"""
training/weekly_pipeline/categorize.py

First-pass classification into your 8 buckets. This is deliberately a
cheap heuristic layer, not a second LLM call per turn -- keeps the
weekly run fast and avoids paying inference cost to classify data that
will itself become training data.

Design choice carried over from our earlier conversation: subjective
categories (personality, humor, communication_style, preferences) are
NOT auto-labeled below the confidence threshold. They go to
review_queue.jsonl for you to eyeball. Objective/structural categories
(technical, architecture_decisions) are cheap to detect reliably via
keyword/shape signals, so those can clear the bar more often.

Swap `_score` for an embedding-similarity classifier later without
touching anything else in the pipeline -- this function is the only
seam that matters.
"""
from __future__ import annotations

from dataclasses import dataclass

from .collect import RawTurn

CATEGORIES = (
    "personality",
    "communication_style",
    "humor",
    "technical",
    "architecture_decisions",
    "ideal_responses",
    "preferences",
)

_ARCH_MARKERS = ("decided to", "we should use", "architecture", "instead of", "tradeoff", "rationale")
_TECH_MARKERS = ("def ", "class ", "error", "traceback", "```", "function", "bug", "install", "config")
_PREF_MARKERS = ("i prefer", "i like when", "don't", "never do", "always do", "i hate when")
_HUMOR_MARKERS = ("lol", "lmao", "haha", "😂", "joke")


@dataclass(slots=True)
class Labeled:
    turn: RawTurn
    category: str | None      # None -> goes to review queue
    confidence: float
    reason: str


def _score(turn: RawTurn) -> Labeled:
    text = turn.text.lower()

    if any(m in text for m in _ARCH_MARKERS):
        return Labeled(turn, "architecture_decisions", 0.85, "decision/tradeoff markers")

    if "```" in turn.text or any(m in text for m in _TECH_MARKERS):
        return Labeled(turn, "technical", 0.80, "code/error markers")

    if any(m in text for m in _PREF_MARKERS):
        return Labeled(turn, "preferences", 0.75, "explicit preference phrasing")

    if any(m in text for m in _HUMOR_MARKERS):
        return Labeled(turn, "humor", 0.65, "humor markers")  # below default threshold on purpose

    # Everything else is a candidate for personality / communication_style /
    # ideal_responses, but those require more context (tone, not keywords)
    # than a heuristic can honestly claim -- always route to review.
    return Labeled(turn, None, 0.40, "no strong signal; needs human judgment")


def categorize(turns: list[RawTurn], min_confidence: float) -> tuple[list[Labeled], list[Labeled]]:
    """Returns (auto_labeled, needs_review)."""
    auto: list[Labeled] = []
    review: list[Labeled] = []
    for t in turns:
        result = _score(t)
        if result.category is not None and result.confidence >= min_confidence:
            auto.append(result)
        else:
            review.append(result)
    return auto, review
