"""
training/weekly_pipeline/evaluate.py

Runs a small fixed held-out prompt set through both the currently
deployed adapter and the newly trained one, scores both, and decides
whether the new one is safe to deploy. This is what stops a bad week's
data (mislabeled batch, weird outlier conversation) from silently
degrading SAM every Sunday.

`score_response` is a placeholder -- plug in whatever scoring you trust
(a rubric, a judge model, exact-match on regression prompts you care
about). The important structural piece is: train -> eval -> compare ->
gate, not the specific scorer.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class EvalResult:
    score: float
    detail: dict


def score_response(prompt: str, response: str) -> float:
    """Placeholder: replace with a real rubric/judge. Must return 0.0-1.0."""
    raise NotImplementedError("Plug in a real scorer before relying on this gate.")


def run_eval(adapter_path: Path, held_out_prompts_path: Path) -> EvalResult:
    """Run a held-out evaluation.

    Deployment is deliberately blocked until a real local generation adapter
    is supplied. This prevents a training job from turning an unverified
    adapter into SAM's active brain.
    """
    if not adapter_path.exists():
        raise FileNotFoundError(adapter_path)
    if not held_out_prompts_path.exists():
        raise FileNotFoundError(held_out_prompts_path)
    raise NotImplementedError(
        "No local evaluator is configured yet. Connect the adapter to SAM's "
        "local inference runtime and implement score_response() before deployment."
    )


def passes_gate(new: EvalResult, baseline: EvalResult, max_allowed_regression: float) -> bool:
    if baseline.score == 0:
        return True  # no baseline yet (first-ever run) -- nothing to regress against
    return (baseline.score - new.score) <= max_allowed_regression
