# Weekly Fine-Tune Pipeline

Runs Sunday-to-Sunday, autonomously, timezone-aware, stoppable. Ties into
the 8-category dataset taxonomy from earlier.

## What's real vs. what's a stub

**Fully working, no changes needed:**
- `calendar_schedule.py`: correctly evaluates "is it Sunday" in your
  actual configured timezone (default: Asia/Kolkata, based on your
  detected offset: change in `config.py` if wrong)
- `state.py`: start/stop, last-run tracking, run history
- `collect.py`, `categorize.py`, `dataset_build.py`: full pipeline for
  turning raw logs into your 8 category JSONL files + review queue +
  removed log
- `cli.py`: `status` / `stop` / `start` / `run-now` / `daemon`
- `orchestrator.py`: wires all stages together, never crashes on
  failure (records it and moves on)

**Structurally complete but needs YOUR specifics filled in:**
- `train.py`: the actual `peft`/`transformers` LoRA training call is
  commented out with a `NotImplementedError` marker, because it depends
  on your base model path, quantization, and GPU/VRAM, none of which I
  know yet
- `evaluate.py`: same: the scoring function and the local inference
  call (`generate()`) are placeholders
- `config.py`: `base_model_path` is a placeholder string, and
  `conversation_log_dir` assumes JSONL turns; adjust `collect._parse_line`
  if your actual log format differs

## Before this can run for real, I need from you:

1. **Base model path**: what local model is SAM actually running on
   (path + whether it's quantized)?
2. **Where conversations actually get logged**: does SAM already write
   turn-by-turn logs somewhere, or does this need to read from the
   ChatGPT export you're uploading later plus whatever SAM logs itself?
3. **GPU/VRAM** on the laptop this runs on, so training hyperparameters
   (batch size, LoRA rank) aren't guessed blind.

## Quick start once wired up

```bash
python -m training.weekly_pipeline.cli start      # enable
python -m training.weekly_pipeline.cli status      # check state
python -m training.weekly_pipeline.cli run-now      # test immediately, any day
python -m training.weekly_pipeline.cli stop         # disable: safe, doesn't kill an in-flight run
python -m training.weekly_pipeline.cli daemon        # leave running for real weekly automation
```

For a laptop that isn't always on, OS-level scheduling (cron / Task
Scheduler, weekly Sunday trigger) is more reliable than the `daemon`
loop surviving sleep/shutdown: see the docstring in `cli.py`.


## Initial ChatGPT-history bootstrap

The repository now includes a local-only ChatGPT export importer. After
requesting your ChatGPT data export, locate `conversations.json` in the
downloaded export and run:

```bash
python -m training.prepare_chatgpt_export /path/to/conversations.json
```

This produces a normalized conversation log and a context-aware conversational
SFT dataset. The raw export is never uploaded by this code. The SFT records
use bounded preceding context and train against assistant turns, so SAM learns
conversation behavior rather than treating every message as an isolated fact.

For the weekly pipeline, the same SFT construction is generated automatically
from SAM's own normalized conversation logs.
