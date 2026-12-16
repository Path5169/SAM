# Investigation Log

## 2026-12-16 - Chunk 0: boundaries and baseline
- Cloud workspace had no repo; located it via device Filesystem tools at `C:\Users\PARTH\Desktop\SAM`.
- `git status` showed 3 pre-existing modified + 2 untracked files (see MASTER_AUDIT.md).
- Git index lists 743 tracked paths under `experiments/` (counted with `git ls-files`; folder not opened). TODO.md says it should stay out of version control.
- No README.md / CLAUDE.md. Read `TODO.md`, `docs/deployment/WINDOWS_BACKGROUND_RUNTIME.md`, `.gitignore`.

## 2026-12-16 - Chunk 1: startup, composition, shutdown
- Read `sam.py`, `application/composition/{compose,compose_tiers,cross_links,compose_links_extra}.py`, `runtime/orchestrator/bootstrap.py` (whole), `runtime/ui_bridge/server.py`, `runtime/cli/headless.py`.
- Method note: an early `findstr` search wrongly suggested nothing calls `compose_application`; `bootstrap.py:116` does. Re-did dead-code checks with `sam_grep.py` (reliable).
- Verified: `compose_links_extra.py` never imported; `cl.build_hand_gateway` absent; `adapters/` only imported by its test; `model_orchestrator_llm_lifecycle` never assigned.
- Ran `pytest tests/unit/application/composition`: 3 collection errors (BUG-002).
- Fixed BUG-001 (bootstrap.py stop_runtime guards). Ran `python -m pytest tests/unit/runtime/test_stop_runtime_resilience.py tests/unit/runtime/test_forensic_recovery_repairs.py -q` -> 8 passed.
- Read `security/permission_engine.py` 1-300: found BUG-003 (sam_mail.send classification).
- Not done: launching the app, `--diagnostic`, any LLM/Ollama contact.
- Skipped to next chunk: rest of permission engine, ExecutionPolicy, Gmail verification path.

## 2026-12-16 - Chunk 2: permissions, approval flow, journal reconciliation
- User note: BUG-003 is intentional (recorded as INTENTIONAL, closed).
- Read in full: `security/permission_engine.py`, `agent_system/execution_policy.py`, `agent_system/registry.py`. Read: `runtime/chat/runtime.py` 1-440 and 1095-1175 (approval flow), `runtime/ui_bridge/connection.py` 205-300 (dispatcher) and 1408-1455 (autonomy mode).
- Wiring verified with `sam_grep.py`: both `registry._execution_policy` (compose.py:214) and `set_authorizer(perm_engine.authorize)` (bootstrap.py:388) are live; the registry skips the policy when an authorizer is set, but chat/bridge code still configures it.
- Found and fixed BUG-011 (see register). Logged BUG-012 to 016.
- **Reconciliation:** `git status` at chunk start differed from the journal. Uncommitted changes not recorded earlier: 30 deleted files (`application/composition/adapters/*`, `compose_links_extra.py`, 3 composition tests); modified `application/composition/compose.py`, `brain/knowledge/knowledge_graph.py`, `runtime/cli/headless.py`, `sam.py`, `data/sessions.db`; larger `bootstrap.py` diff (start rollback, gateway-stopped flag) than BUG-001 alone; new untracked `tests/unit/brain/test_knowledge_graph_persistence_safety.py`. Read all code diffs; they match BUG-002/004/005/006/007/009/010 and an atomic KG save with quarantine of unreadable files. Provenance is not in the journal (presumably the interrupted earlier session), so the user should confirm. `data/sessions.db` is a tracked runtime DB; cause unknown (running tests or the app may rewrite it).
- Verified in source: `UnifiedModelGateway` has `_initialized` and `_slots`; `ApplicationComposition` is a non-frozen dataclass without slots (so `setattr(..., "_model_gateway_stopped")` is safe).
- Commands run and results:
  - `python -m pytest tests/unit/security/test_session_approval_reset.py -v` -> 5 passed.
  - `python -m pytest tests/unit/security/test_session_approval_reset.py tests/unit/security/test_permission_engine.py tests/unit/agent_system tests/unit/runtime/test_stop_runtime_resilience.py tests/unit/runtime/test_forensic_recovery_repairs.py -q --continue-on-collection-errors` -> 51 passed, 1 skipped, 10 collection errors (BUG-012).
  - `python -m pytest tests/unit/application tests/unit/brain/test_knowledge_graph_persistence_safety.py tests/unit/runtime -q --continue-on-collection-errors --tb=line` -> **INCOMPLETE.** The first 72 results showed two failures (`FF` at positions 6-7, test names not captured), then Desktop Commander stopped responding (read and kill both timed out). No final summary exists. Treat the earlier fixes as unverified until this is re-run with output redirected to a log file.
- Blocker: Desktop Commander timed out on `read_process_output` and `kill_process` for PID 24820. The pytest process may still be running; the user should check the Claude Desktop app for a pending approval prompt and end that process if it is still there.

## 2026-12-16 - Chunk 3 (resumed): test re-run, reconciliation, BUG-012/023
- Reconciliation: the working tree and BUG_REGISTER hold mail/desktop/browser work (BUG-017 to 022: `integrations/*`, `agent_system/desktop_tools.py`, `agent_system/browser_tools.py`, `runtime/windows/launch_verify.py`, `tests/unit/runtime/test_mail_integrity.py`, `test_browser_and_app_control.py`, `outputs/live_*_check.py`) that MASTER_AUDIT and this log never recorded. Register says those fixes are verified with a FAKED network; no live send/launch has been confirmed by this journal. Subsystems 5, 8, 9 in MASTER_AUDIT are therefore PARTIAL, not NOT INVESTIGATED.
- PID 24820 no longer exists (tasklist shows two small python.exe). The chunk 2 hang was Desktop Commander, not pytest.
- Re-ran the interrupted scope with output to a log: `python -m pytest tests/unit/application tests/unit/brain/test_knowledge_graph_persistence_safety.py tests/unit/runtime -q --continue-on-collection-errors --tb=short -rfE -p no:cacheprovider > pytest_chunk3.log` -> **175 passed, 2 failed, 8 collection errors in 44 s.** This covers the unverified fixes for BUG-001, 005, 006, 007, 010 and the KG atomic save/quarantine only to the extent those tests exist in this scope; BUG-005/006/007/010 still have no dedicated regression tests.
- 2 failures = BUG-023 (visual cortex test; capability absent). 8 collection errors = BUG-012 extension (modules never in git history).
- BUG-022 re-verified: `git ls-files data` still tracks `hub_master.key`, `vault.dpapi.json`, `memory.db`, `sessions.db`, `tasks.db`, `curation.db`; remote is `https://github.com/Path5169/SAM.git`. Public visibility not re-verified from here.
- Tooling note: Desktop Commander can write only under `claude workspace`; use Filesystem tools for SAM paths. PowerShell checks time out; use `cmd`.

## 2026-12-16 - Chunk 3b: cross-check of the adapters deletion (user: deleted by accident, believed not needed)
- Method: listed the 30 deleted tracked files (26 adapters + `compose_links_extra.py` + 3 tests); searched py/ts/tsx/md/bat/spec/json for importers of `composition.adapters` and `compose_links_extra` -> none in live code (only TODO.md, audit notes, unrelated `model_evolution/merging.py`). Read `git show HEAD:` of `adapters/__init__.py` and `visual.py`; mapped what each adapter wrapped; counted .py files per wrapped package with `claude workspace/core_inventory.py`.
- Result: SAFE to leave deleted. Adapters were un-importable (BUG-002) and wrapped cores that are either empty shells (AF6) or not live-wired. Nothing in the live path depended on them.
- Corrected an earlier claim: BUG-012/023 conclusions hold, now with stronger evidence (class defs `TaskClassification`, `LLMRouter`, `ResponseStyle`, `MasterAgent`, `OSControl`, `ReflexEngine`, `VisualCortex`, `ProgrammingCortex` exist nowhere in the repo). `io_gateway` is the exception: code exists at `runtime/io_gateway` but its imports were never updated (BUG-025).
- New: BUG-024 (voice fast-path dead), BUG-025, AF6. Not changed in code. Not yet decided: whether to remove `adapters`/`component_registry` fields from `ApplicationComposition` and the stale TODO.md items (cosmetic; left alone).
- Verification not done: did not launch the app; did not search `autonomy`/`intelligence`/`hub`/`tools` for importers of the unwired cores.

## 2026-12-16 - Chunk 4: live boot check, full test census, orchestration + neural-interface baseline

Method: read-only. No git write commands. `experiments/` not opened, searched or indexed.

### Git baseline (read-only)
- Root `C:/Users/PARTH/Desktop/SAM`, branch `main`, remote `https://github.com/Path5169/SAM.git`.
- HEAD `f2c2334 "final final"`. Recent history is UI/orb/oauth fixes.
- Working tree: 5 modified, 0 untracked: `data/integrations_state.json`, `data/intelligence_feed.json`, `data/memory.db`, `data/notifications.json`, `data/sessions.db`. All are runtime data, not source. They were preserved; nothing was staged, committed or reverted.

### Live boot (executed)
- `python sam.py --diagnostic` -> **exit 0**, boot 10.28 s, clean shutdown.
- Report all OK: brain `local model=qwen2.5:7b`, memory episodic/semantic/procedural/working, websocket OK (detected the already-running SAM on 8899 and completed its auth handshake), voice `LocalSpeechEngine`, STT faster-whisper present, TTS edge-tts present, wake word `openwakeword`, event bus bridge attached, knowledge graph 2 nodes/1 edge, KAMS active, node on PATH.
- So the live path composes and tears down without a traceback. This is the first journaled end-to-end boot.
- Not exercised: a chat turn, a tool call, a voice turn.

### Test census (executed)
- `python -m pytest --collect-only -q` -> 1019 tests collected, **104 collection errors** in 7.6 s.
- All 23 unit folders run separately (`timeout 120` each, `--continue-on-collection-errors`): **787 passed, 2 skipped, 20 failed, 88 collection errors**.
- Remaining 16 collection errors are in `tests/harness`, `tests/integration`, `tests/` root.
- Per-folder: memory 157 pass, runtime 196 pass, security 57 pass, signals 65 pass, self_model 59 pass, plugin_system 47, plugins 25, maintenance 32, perception 22, intelligence 19+1 error, agent_system 32+10 errors, brain 12 pass / **18 fail** / 8 errors, application 5 pass / 2 fail / 3 errors, capabilities 16 errors, core 32 errors, api_registry 11 errors.
- Root causes of the 104 errors, by count: missing modules `programming` (16), `resource_bus` (10), `model_orchestrator` (9), `api_registry.config` (8), `actuation` (7), `cognition.schemas` (4), `brain.action.action_system` (4), `application.composition.paths` (4), plus ~20 more single-module misses and 2 broken imports (`brain.executive.turn_context.reset_progress`, `autonomy.task_engine.models.InvalidStateTransitionError`, `cognition.IntentionState`).
- The 18 brain failures are two groups: tests that pass `cognitive_router=` to `Brain` (`TypeError: unexpected keyword argument`), and chat-path tests that expect a local greeting/factual fast path which the current `Planner` does not have (`plan()` always calls `self._llm_plan`). These tests describe a design the live Brain no longer has.
- Frontend: `npx tsc --noEmit` clean; `npx vite build` succeeded (index js 95.6 kB, vendor 179.9 kB, three 547 kB).
- `python -m compileall` across all main packages: clean. `python -m pip check`: no broken requirements.

### Orchestration baseline (read-only)
- Searched all non-test Python for `subagent|sub_agent|SubAgent|MultiAgent|multi_agent|delegate|spawn_agent` (case-insensitive): **no agent runtime exists**. `agent_system/` is 8 files and is a tool layer only (registry, hand/desktop/browser/system tools, execution and workspace policy). No agent identity, lifecycle, state or communication.
- Searched `autonomy`, `cognition`, `runtime/chat` for `Semaphore|Queue(|max_concurrent|concurrency|asyncio.gather`: **zero hits**. There is no worker pool and no concurrency limit anywhere.
- `TaskEngine.execute_task` runs `plan["steps"]` in a sequential `for` loop on the caller's asyncio task. It emits `task.created/state_changed/completed/failed/awaiting_approval`. It has checkpoints, `ExecutionBudget`, approval tokens, `IndependentVerifier`, `recover_on_startup`.
- `TaskEngine` has no `stop`/`shutdown`; `stop_runtime()` (bootstrap.py:950-1057) never references `task_engine`. Confirmed BUG-008.
- `cognition/coordinator` provides `run_goal` (single-agent tool loop), used only as fallback when a task has no planned steps.

### Neural interface baseline (read-only)
- `runtime/ui_bridge/cognitive_map.py` builds a topology of **10 fixed nodes / 11 static edges** from real `RuntimeEvent`s, TaskEngine store state, integration manager state and health checks. `snapshot()` decays states after 8 s (30 s for errors) and overrides with live TaskEngine/emergency-stop state. Activity deque 150, pulses 40.
- Delivery is **request/response only**: `_handle_get_cognitive_topology` -> `{"type": "cognitive_topology"}`. The frontend polls it every **3500 ms** (`frontend/src/main.tsx:483-487`) plus on tab changes and after every refresh.
- `frontend/src/components/SpatialNeuralCore.tsx` (770 lines) renders real nodes/edges with three.js, fixed 3D positions per node id, status colours, edge pulses from `pulses[]`, raycast click inspector, orbit/zoom/pan. It already supports the visual language asked for.
- Frontend node positions are a hard-coded map for those 10 ids; unknown ids fall back to a projected 2D position. Edges are only drawn when both endpoints exist.
- Consequence: the visualization is genuine telemetry, not theatre, but it cannot show agents because (a) the backend has no agents, (b) node set is fixed, (c) update cadence is 3.5 s.

### Tests executed this chunk
- `python sam.py --diagnostic` (exit 0)
- `python -m pytest --collect-only -q` (1019 collected / 104 errors)
- 23 x `timeout 120 python -m pytest tests/unit/<folder> -q --continue-on-collection-errors -p no:cacheprovider`
- `python -m pytest tests/unit/brain ... --tb=line -rf` (18 failed / 12 passed / 8 errors)
- `python -m pytest tests/unit/runtime ...` (196 passed, 5 errors)
- `python -m compileall ...` (clean), `python -m pip check` (clean)
- `cd frontend && npx tsc --noEmit && npx vite build` (both pass)

### New findings
- BUG-026 (Med): no shutdown path for TaskEngine; in-flight tasks stay `EXECUTING` in SQLite after exit.
- BUG-027 (Med): verification evidence marks a step passed when the tool call merely returned. Tools that report failure in prose or in a dict without `success=False` are recorded as `passed=True` (registry only rejects `success is False`). `IndependentVerifier` then labels the task `CONFIRMED / APPARENTLY_SUCCESSFUL`.
- BUG-028 (Low): topology is poll-only at 3.5 s; there is no push channel, so short-lived activity (agent steps, fast tool calls) can be missed entirely.
- BUG-029 (Low): `refreshAll()` sends `get_cognitive_topology` twice.
- BUG-030 (Med): `main.tsx` treats every `get_cognitive_topology` response as full truth while the backend decays states after 8 s, so a node can flip to idle while work continues (no `WORKING` heartbeat for long steps).

### Next chunk
1. Trace the chat turn end to end (input -> Brain -> tools -> response) with one real message, capturing events. Verify BUG-027 with a tool that returns an error dict without `success`.
2. LLM path: `intelligence/gateway/model_gateway.py` + `core/model_orchestrator/local_ollama.py` — model listing, residency, unload, timeout, fallback.
3. Memory double-open (`MemoryCore` and `MemoryManager` both on `data/memory.db`) behaviour under WAL.
4. Prepare patches P1-P3 from `PROPOSAL_MULTI_AGENT_NEURAL.md`.

## 2026-12-16 - Chunk 5: inference gateway, memory ownership, BUG-027 reproduction

### Executed
- Read `intelligence/gateway/model_gateway.py` (1346 lines; read 1-1181).
- Read `memory/manager.py` constructor path and `runtime/orchestrator/bootstrap.py` 355-414.
- Ran a standalone reproduction in the system temp folder (no repo file, no app data): `python "%TEMP%/bug027_repro.py"`.

### Reproduction output (BUG-027 confirmed)
```
final_status       : TaskState.COMPLETED
verification_level : confirmed
outcome_claim      : apparently_successful
evidence           : [{'check_name': 'step:sam_mail.send', 'passed': True, 'detail': 'Invoked sam_mail.send', ...}]
observed_result    : {'status': 'failed', 'error': 'SMTP auth rejected'}
```
A tool that returns `{"status": "failed", "error": "SMTP auth rejected"}` (no `success` key) is recorded as a passed step, and the task is `COMPLETED` with `confirmed` verification while `observed_result` literally contains "failed". This is a real false-success path, not a theory.

### Findings
- The gateway is a real implementation, not a stub: role-based `ModelSlot` selection, `ResourceBudget` with live `nvidia-smi` probes (2 s cache), GPU-heavy app detection, `InferenceQueue` serialising cross-model calls, per-request timeout via `asyncio.wait_for`, automatic fallback, JSON-mode validation, empty-output rejection, keep_alive 24h residency, and an optional LoRA adapter daemon path. Startup failure to reach Ollama is non-fatal (empty slot list, re-probe on first `generate`).
- BUG-031 (new, Low): `_get_fallback()` filters candidates by `role in slot.roles`. The fallback model is registered with `CHAT`/`PLANNING` only, and the coding model with `CODING` only. So a `TOOL` or `CODING` timeout/error finds **no** fallback candidate and returns `TIMEOUT`/`ERROR`, although `qwen2.5:7b` is registered for `TOOL` too and is a valid lighter alternative for the coding case. Static read; not exercised live.
- BUG-032 (new, Low): `InferenceQueue.acquire()` busy-waits in a `while True` loop with `await asyncio.sleep(0.05)` and no timeout or fairness. A consumer cancelled while waiting is fine, but a long cross-model swap makes every other request spin; there is no queue-depth metric or deadline.
- Memory lead L5 ("MemoryCore and MemoryManager both open data/memory.db") is **FALSE** for the live path: `bootstrap.py:368-372` passes `memory_core=shared_memory_core`, and `MemoryManager.__init__` uses the given core instead of creating a second connection (`memory/manager.py:75-82`). Close L5.
- `_get_fallback` also reads `getattr(slot, "installed", True)`, but `ModelSlot` has no `installed` field, so the filter is always true. Harmless today, misleading for readers.

### Not done yet
- No live inference call was made (no model load, per the resource rules). The gateway's success path is therefore verified by reading, not by execution.
- No chat turn traced. That is the next chunk.

### Next chunk
1. One real chat turn through the running app or a headless instance with `--no-ws`, capturing router events (needs the user's go-ahead because it writes to `data/sessions.db`).
2. `brain/executive/planner.py` + `cognition/coordinator` tool loop: how a message becomes a tool call, and the greeting fast-path gap (18 failing brain tests).
3. Wire the BUG-027 fix decision (FIX-003) and add the regression test.
4. Draft P2 (AgentRecord table) patch.

## 2026-12-16 - Chunk 6: design decisions and fixes for BUG-012/013/014/015/016/021/023/024/025/028 (+008/026/027/029/030/031/032)
- Decisions: the `programming`, `actuation`, `resource_bus`, `model_orchestrator`, `scheduler`, `idle_cycle`, `health_supervisor`, `api_registry`, `agent_system.orchestrator`, `runtime/io_gateway` and visual cortex subsystems are not needed for long-term SAM. BUG-024 needs no change (the missing reflex fast path fails safe into Brain).
- Quarantine: 104 collection-error test files plus the 4 failing brain-router test files were moved to `tests/_orphans/` (not deleted). `tests/_orphans/conftest.py` makes pytest ignore the tree. `pytest --collect-only -q` now collects with 0 errors.
- Code changes: argument-bound session approvals (`security/permission_engine.py`, `runtime/chat/runtime.py`), `params_hash` wired into the authorizer (`agent_system/registry.py`), dangerous-command-first classification and multi-path checks, sync tools in `asyncio.to_thread`, honest evidence via `classify_tool_result()` and `verification_required` proof checks (`autonomy/task_engine/engine.py`), `TaskEngine.shutdown()` called from `stop_runtime()`, relaxed gateway fallback and queue timeout, topology push channel, cognitive-map heartbeat, duplicate topology poll removed.
- New test file: `tests/unit/autonomy/test_task_engine_evidence_honesty.py`.

## 2026-12-16 - Chunk 7: remaining items
- BUG-009: removed the dead `application.llm_router` bridge block in `runtime/orchestrator/bootstrap.py` (`ApplicationComposition` has no `llm_router` field and no `LLMRouter` class exists).
- BUG-014: added `invocation_scope()` context in `agent_system/registry.py`. `ToolRegistry.invoke()` now passes `project_id`, `trust_level`, `task_id` and `params_hash` to the authorizer when it accepts them. TaskEngine sets `task_id` for each tool step; chat sets `project_id` on project continuation and `trust_level=USER`.
- Tests added for BUG-005/006/007/009/010/014/015 in `tests/unit/runtime/test_startup_shutdown_health.py`. 73 passed together with the autonomy evidence and security suites.
- Leads L1-L4 closed: `core/reflex_engine/` has only stale `.pyc` files; `core/*` and `adapters` are not in live composition. L6 closed: `SessionManager.__init__` loads `data/sessions.json`.
- Not verified live: real email send, real app launch, real chat turn.
