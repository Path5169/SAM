"""
training/weekly_pipeline/config.py

Single source of truth for the weekly fine-tune pipeline's settings.
Nothing here does I/O; it's just the knobs. Load it from a JSON/YAML
file in a real deployment instead of hardcoding, but the dataclass
defaults below are safe to run as-is for a first test.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class WeeklyPipelineConfig:
    # IANA timezone name. "Sunday" is evaluated in THIS timezone, not UTC
    # and not the server's local clock. Detected default based on your
    # current offset (+05:30) -- change if this is wrong.
    timezone: str = "Asia/Kolkata"

    # Which weekday triggers a run. Python's date.weekday(): Monday=0 ... Sunday=6
    target_weekday: int = 6  # Sunday

    # Hour (0-23, in `timezone`) the run is allowed to start. Keeps it from
    # firing at midnight if that's inconvenient -- e.g. run at 4am Sunday
    # so it's done before you're likely to be using SAM.
    run_after_hour: int = 4

    # Where raw conversation logs live between runs. This pipeline expects
    # append-only JSONL: one conversation turn per line. Point this at
    # wherever SAM/your ChatGPT-export importer writes turns.
    conversation_log_dir: Path = field(
        default_factory=lambda: Path("data/conversation_log")
    )

    # Where per-week categorized datasets and artifacts are written.
    dataset_output_dir: Path = field(
        default_factory=lambda: Path("data/weekly_datasets")
    )

    # Which capability the base model must have (from SAM's own
    # core/model_orchestrator.Capability enum). The actual model + its
    # local path are looked up live each run from whatever's installed --
    # not a fixed path. Change this if identity/style training should
    # target a different specialist than REASONING.
    required_capability: str = "reasoning"

    # Optional: path to the model manifest file model_orchestrator's
    # registry reads from. None = use its own default location.
    model_manifest_path: str | None = None

    # Where trained LoRA adapters are written/archived.
    adapter_output_dir: Path = field(
        default_factory=lambda: Path("data/adapters")
    )

    # Persistent on/off + last-run bookkeeping.
    state_path: Path = field(
        default_factory=lambda: Path("data/weekly_pipeline_state.json")
    )

    # Categories -- must match categorize.py's CATEGORY set.
    categories: tuple[str, ...] = (
        "personality",
        "communication_style",
        "humor",
        "technical",
        "architecture_decisions",
        "ideal_responses",
        "preferences",
    )

    # Below this confidence, an item goes to review_queue.jsonl instead of
    # being silently auto-labeled. Subjective categories (personality,
    # humor, style) should NOT be guessed at low confidence.
    min_auto_label_confidence: float = 0.72

    # Safety gate: if the post-train eval score regresses more than this
    # fraction vs. the currently deployed adapter, do not deploy.
    max_allowed_regression: float = 0.03
