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
  - `python -m pytest tests/unit/security/test_session_approval_reset.py tests/unit/security/test_permission_engine.py tests/unit/agent_system tests/unit/runtime/test_stop_runtime_resilience.py tests/unit/runtime/test_forensic_recovery_repairs.py -q --continue-on-collection-errors` -> 51 passed, 1 skipped (not identified), 10 collection errors (BUG-012).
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
