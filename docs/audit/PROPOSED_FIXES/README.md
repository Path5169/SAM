# Proposed fixes (review-only)

Nothing in this folder is applied to the source tree. Each item is a proposal
for the repository owner to review and apply.

## Rules used

- No patch was applied, no file was staged, no git history was changed.
- Patches are unified diffs against `HEAD` (`f2c2334`) plus the current
  working tree. `data/*` modifications in the tree are user data and are not
  part of any patch.
- Every patch was validated with `git apply --check` (read-only) so it applies
  cleanly. That check does not modify files.

## Index

| ID | Title | Severity | Files | State |
|----|-------|----------|-------|-------|
| FIX-001 | TaskEngine shutdown + wiring in `stop_runtime` | Med (BUG-008/026) | `autonomy/task_engine/engine.py`, `runtime/orchestrator/bootstrap.py` | patch ready, needs review |
| FIX-002 | Stop committing runtime data and secrets | Critical (BUG-022) | `.gitignore`, git index | documented only (see why) |
| FIX-003 | Verification evidence must record outcome, not invocation | Med (BUG-027) | `autonomy/task_engine/engine.py` | documented only (needs design choice) |
| FIX-004 | Orphan test triage | High (BUG-012/023) | `tests/**` | documented list, no deletion |

## How to review a patch

```bash
git apply --check docs/audit/PROPOSED_FIXES/FIX-001-taskengine-shutdown.patch
git apply --stat  docs/audit/PROPOSED_FIXES/FIX-001-taskengine-shutdown.patch
# apply only when you decide to:
git apply docs/audit/PROPOSED_FIXES/FIX-001-taskengine-shutdown.patch
```

Each `.md` next to a `.patch` records: symptom, root cause, exact change,
expected behaviour, regression test to add, risks, and rollback.
