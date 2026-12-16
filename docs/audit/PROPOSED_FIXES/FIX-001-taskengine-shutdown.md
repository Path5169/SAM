# FIX-001 — TaskEngine shutdown

- Bug IDs: BUG-008 (open since chunk 2), BUG-026 (new, chunk 4)
- Severity: Medium
- Files: `autonomy/task_engine/engine.py`, `runtime/orchestrator/bootstrap.py`
- Patch: `FIX-001-taskengine-shutdown.patch`

## Symptom

A task that is `EXECUTING` when SAM stops stays `EXECUTING` in `data/tasks.db`.
Nothing marks it interrupted. On the next start `recover_on_startup()` only
rewrites tasks in `PLANNING`/`EXECUTING`/`VERIFYING` — but only if the process
was killed, not if it stopped through `stop_runtime()`, because
`stop_runtime()` never touches the engine at all. A clean exit can therefore
look the same as a crashed worker with no record of the interruption.

## Root cause

1. `TaskEngine` has no `stop`/`shutdown` method (grep over `autonomy/task_engine`).
2. `stop_runtime()` (bootstrap.py:950-1057) stops screen awareness, background
   work, watchdog, ambient jarvis, native runtime, event bridge, voice, mic,
   integrations, memory manager and model gateway. It never reads
   `context.task_engine`.

`TaskEngine.execute_task()` runs on the caller's asyncio task and keeps no
handle, so there is nothing to cancel. The missing part is recording the
interruption and refusing new work.

## Change

- Add `async def shutdown(reason="Runtime shutdown")` to `TaskEngine`:
  - iterate `store.list_active_tasks()`;
  - for `PLANNING`/`EXECUTING`/`VERIFYING`, call `self.transition(task, READY, reason)`
    (already persists and emits `task.state_changed`);
  - return the affected ids.
- Call it from `stop_runtime()` before `memory_manager.close()`, inside
  try/except with a warning, matching the existing style.

## Expected behaviour

- Clean shutdown leaves interrupted tasks in `READY` with
  `metadata.last_transition_reason = "Runtime shutdown"`.
- Restart finds them with the normal recovery path and does not need a crash.
- A shutdown failure cannot block memory close, session save or compose shutdown.

## Regression test to add (not written; review first)

`tests/unit/autonomy/test_task_engine_shutdown.py`:

1. create a task, transition to `EXECUTING`, call `await engine.shutdown()`;
2. assert status is `READY` and the reason is recorded;
3. assert a `COMPLETED` task is untouched;
4. call `stop_runtime()` on a context whose `task_engine` raises, and assert
   memory close and `compose.shutdown` still run.

## Risks

- `transition()` emits through `event_sink`; if the sink is a live websocket at
  shutdown it may raise. `_emit` already swallows exceptions.
- Marking tasks `READY` is the same semantic the crash path already uses, so
  no new state is introduced. If you prefer `INTERRUPTED`, `TaskState` must
  gain that member (larger change; not in this patch).

## Rollback

Revert the two hunks. No data migration is involved.
