"""
training/weekly_pipeline/orchestrator.py

The one function that runs end-to-end on a Sunday: collect -> categorize
-> build dataset -> train -> eval -> deploy (or skip deploy on failure/
regression). Every stage failure is caught and recorded in state rather
than crashing the process, since this is meant to run unattended.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

from . import collect, categorize, dataset_build, state as state_mod
from .calendar_schedule import CalendarSignals, evaluate
from .config import WeeklyPipelineConfig

log = logging.getLogger(__name__)


def check_and_run(config: WeeklyPipelineConfig) -> str:
    """Call this periodically (e.g. once a day, or hooked into SAM's
    existing core/scheduler tick). Returns a human-readable outcome
    string; does nothing and returns quickly on every day that isn't a
    qualifying Sunday."""
    st = state_mod.load_state(config.state_path)

    signals = CalendarSignals(
        now_utc=datetime.now(timezone.utc),
        timezone=config.timezone,
        target_weekday=config.target_weekday,
        run_after_hour=config.run_after_hour,
        pipeline_enabled=st.enabled,
        last_completed_week_id=st.last_run_week_id if st.last_run_status == "success" else None,
    )
    decision = evaluate(signals)
    if not decision.should_run:
        return f"skipped: {decision.reason}"

    return _run_pipeline(config, st, decision.week_id, decision.now_local)


def _run_pipeline(config: WeeklyPipelineConfig, st, week_id: str, now_local: datetime) -> str:
    state_mod.record_run_start(config.state_path, st, week_id, now_local)

    try:
        since = now_local - timedelta(days=7)
        turns = collect.collect_week(config.conversation_log_dir, since, now_local)

        auto_labeled, needs_review = categorize.categorize(turns, config.min_auto_label_confidence)

        week_dir = config.dataset_output_dir / week_id
        counts = dataset_build.build_week_dataset(week_dir, auto_labeled, needs_review)

        # Build context-aware conversational SFT examples from the same
        # normalized turns. This is the actual identity/style training input;
        # category files remain useful for audit/review.
        from ..build_sft_dataset import build_from_turns
        sft_count = build_from_turns(turns, week_dir / "sft.jsonl")
        counts["sft"] = sft_count
        log.info("week %s dataset built: %s", week_id, counts)

        # Base model + hyperparameters are resolved live against SAM's own
        # Model Manager and this machine's actual hardware -- see
        # model_selection.py. Nothing here is a fixed path or a hardcoded
        # GPU assumption; swap models or hardware and this adapts.
        from . import model_selection, train as train_mod
        from .capabilities_compat import capability_from_name

        registry, hardware = model_selection.detect_now(config.model_manifest_path)
        selection = model_selection.select_base_model(
            registry, hardware, capability_from_name(config.required_capability),
        )
        lora_plan = model_selection.plan_lora_hyperparams(hardware.snapshot())
        log.info("model selection: %s | lora plan: %s", selection.reason, lora_plan.note)

        result = train_mod.run_lora_finetune(
            week_dir, config.categories, selection, lora_plan,
            config.adapter_output_dir, week_id,
        )

        if (result.adapter_path / "SKIPPED").exists():
            state_mod.record_run_end(config.state_path, st, datetime.now(timezone.utc),
                                      "skipped", (result.adapter_path / "SKIPPED").read_text())
            return f"skipped: {(result.adapter_path / 'SKIPPED').read_text()}"

        # Never deploy a newly trained adapter without a real held-out evaluation.
        # The current evaluator intentionally raises until a local generation +
        # rubric scorer is configured, so unattended training can produce an
        # artifact but cannot silently replace a known-good adapter.
        state_mod.record_run_end(config.state_path, st, datetime.now(timezone.utc),
                                  "awaiting_evaluation", f"{result.examples_used} examples; adapter={result.adapter_path}")
        return f"trained: {result.examples_used} examples; awaiting evaluation before deployment"

    except Exception as exc:  # unattended run: never crash the loop
        log.exception("weekly pipeline failed for %s", week_id)
        state_mod.record_run_end(config.state_path, st, datetime.now(timezone.utc),
                                  "failed", str(exc))
        return f"failed: {exc}"
