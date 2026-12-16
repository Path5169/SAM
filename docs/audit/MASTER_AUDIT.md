# SAM Audit - Master Status

Journal started: 2026-12-16. Read this file first at the start of every chunk.

## Boundaries
- Repo root: `C:\Users\PARTH\Desktop\SAM` (branch `main`, HEAD `341ab8d`).
- **`experiments/` is out of scope.** Never read, index, search, or modify it. Search helper `C:\Users\PARTH\Desktop\claude workspace\sam_grep.py` skips it and other heavy dirs.
- Also excluded: `.venv`, `node_modules`, `build/`, `dist/`, `__pycache__`, `.pytest_cache`, model weight files, `checkpoints/`, `native/target/`.
- Tooling: Desktop Commander shell works with `cmd` (PowerShell check times out); use Filesystem tools to read/write SAM files. Plain `findstr` output proved unreliable for negative claims; use `sam_grep.py`.

## Baseline Git state (before audit)
Pre-existing uncommitted changes (user's work, do NOT revert):
- M `frontend/src/components/IntegrationsCenter.tsx`, `integrations/manager.py`, `tools/launchers/sam_desktop.py`
- ?? `build_sam.bat`, `tools/launchers/native_orb_layered.py`

Audit changes: `docs/audit/*` (new), `runtime/orchestrator/bootstrap.py` (BUG-001 fix, plus start-rollback and gateway-stopped flag found uncommitted in chunk 2), `tests/unit/runtime/test_stop_runtime_resilience.py` (new). Chunk 2 additions: BUG-011 fix in `agent_system/execution_policy.py`, `security/permission_engine.py`, `runtime/ui_bridge/connection.py`, `runtime/chat/runtime.py`, plus new `tests/unit/security/test_session_approval_reset.py`.

Uncommitted changes found at chunk 2 start that the journal did not record (provenance unknown; presumably the interrupted earlier session; user to confirm): 30 deleted files (`application/composition/adapters/*`, `compose_links_extra.py`, 3 tests under `tests/unit/application/composition/`); modified `application/composition/compose.py`, `brain/knowledge/knowledge_graph.py`, `runtime/cli/headless.py`, `sam.py`, `data/sessions.db`; untracked `tests/unit/brain/test_knowledge_graph_persistence_safety.py`. See INVESTIGATION_LOG chunk 2. No commits.

## Documentation reality
- No root `README.md` or `CLAUDE.md` (never in Git). TODO.md is partly inaccurate (see BUG-004, BUG-002). Treat it as a claim list.

## Actual startup path (verified)
`sam.py` -> `runtime.ui_bridge.server.serve` (--web) or `runtime.cli.headless.run_headless` (default) -> `runtime.orchestrator.bootstrap.start_runtime` -> `application.composition.compose.compose_application()` (4 components: event_bus, memory, knowledge_graph, brain) -> `compose.birth()` (flags only) -> runtime subsystems + "Phase 1-6" subsystems (ModelGateway, MemoryManager, PermissionEngine, CognitiveCoordinator, TaskEngine, IntegrationManager). Shutdown: `stop_runtime` -> `compose.shutdown`.

## Subsystem status
Legend: WORKING / BROKEN / PARTIAL / NOT INVESTIGATED / UNABLE TO VERIFY

| # | Subsystem | Status | Notes |
|---|-----------|--------|-------|
| 1 | Startup/shutdown + composition | PARTIAL | Fixes for BUG-005/006/007/009/010 are in the working tree but UNVERIFIED (no tests; the broader run was interrupted, see log). BUG-001 FIXED-VERIFIED. Open: 008. Nothing actually launched yet (not run: `start_sam.bat`, `--diagnostic`). |
| 2 | Event bus + reflex engine | NOT INVESTIGATED | `SimpleEventBus` (in compose.py) swallows handler exceptions and drops async handlers published from threads without a loop. `core/event_bus`, `core/reflex_engine` may be unused. |
| 3 | UI bridge / WebSocket | PARTIAL | `server.py` auth handshake read; `connection.py` (large) not read. |
| 4 | LLM / Ollama | NOT INVESTIGATED | static inspection only; no model loads |
| 5 | Tool execution + verification | NOT INVESTIGATED | Gmail tools claim readback verification; implementation in `integrations/manager.py` (has user edits) not traced. |
| 6 | Memory / knowledge graph | NOT INVESTIGATED | See lead L5 |
| 7 | Voice / TTS | NOT INVESTIGATED | |
| 8 | Desktop/Windows integration | NOT INVESTIGATED | |
| 9 | Google auth / integrations | NOT INVESTIGATED | |
| 10 | Scheduler / autonomy | NOT INVESTIGATED | See BUG-008 |
| 11 | Security / approvals | PARTIAL | `permission_engine.py`, `execution_policy.py`, `registry.py` read in full; approval flow in `runtime/chat/runtime.py` and mode switching in `connection.py` read. BUG-011 fixed and verified. Open leads: 013-016. Not checked: real tool registrations vs `classify_tool_call` (BUG-015), other callers of `evaluate`/`authorize` (BUG-014), `workspace_policy.py`. BUG-012 means path/OS authorization tests do not run. |
| 12 | Logging / diagnostics | NOT INVESTIGATED | |

## Next checkpoint
**Chunk 4 (2026-12-16) completed: live boot verified, full test census, orchestration and neural-interface baseline.** Evidence in INVESTIGATION_LOG chunk 4. Headline results:
- `python sam.py --diagnostic` -> exit 0, boot 10.28 s, clean shutdown, every check OK (Ollama reachable, 5 model slots, openwakeword, KG 2 nodes). This is the first journaled full boot.
- Test census: 1019 collected, 104 collection errors. Unit folders: 787 passed, 2 skipped, 20 failed, 88 errors. Frontend `tsc` clean, `vite build` OK. `compileall` and `pip check` clean.
- No multi-agent layer exists. No concurrency primitives in `autonomy`/`cognition`/`runtime/chat`. `TaskEngine.execute_task` is sequential and has no shutdown path.
- The neural view is real telemetry but fixed at 10 nodes / 11 static edges and refreshed by a 3.5 s poll only.
- New: BUG-026 (no TaskEngine shutdown), BUG-027 (evidence records invocation, not outcome), BUG-028 (poll-only topology), BUG-029 (duplicate topology request), BUG-030 (8 s state decay hides long activity).
- New docs: `PROPOSAL_MULTI_AGENT_NEURAL.md` (design, 9-patch sequence), `PROPOSED_FIXES/` (FIX-001 patch validated with `git apply --check`; FIX-002..004 documented).

**Chunk 5 (2026-12-16) completed: inference gateway read, BUG-027 reproduced, lead L5 closed.** See INVESTIGATION_LOG chunk 5. The gateway is a real implementation (role slots, live VRAM budget, queue, timeout, fallback). BUG-027 reproduced: a tool returning `{"status": "failed"}` yields `COMPLETED` + `confirmed` verification with evidence `passed=True`. New: BUG-031 (fallback role gap), BUG-032 (queue spin). L5 closed: `MemoryManager` reuses the shared `MemoryCore`, so there is no second SQLite connection.

Next chunk: (1) one real chat turn traced end to end (needs user go-ahead: writes `data/sessions.db`); (2) planner/coordinator path and the greeting fast-path gap; (3) decide FIX-003 and add its regression test; (4) draft P2 (AgentRecord table) patch.

## Chunk 3 checkpoint (superseded)
**Chunk 3 status (2026-12-16, resumed): step 1 DONE (175 passed / 2 failed / 8 errors, see log). Step 3 DONE (BUG-012 determined: modules never tracked; BUG-023 added). Subsystems 5, 8, 9 are PARTIAL (mail/desktop/browser fixes exist but were verified with a faked network; no live check journaled).** Remaining, in order:
1. Regression tests for BUG-005/006/007/010 (health probes, gateway-stopped flag, start rollback, headless early death).
2. Run a REAL end-to-end check (not faked): `python outputs/live_mail_check.py` and `live_app_check.py` after reading them; they touch the user's real Gmail and desktop, so ask first.
3. BUG-015/014: enumerate real tool registrations and `evaluate`/`authorize` callers.
4. Event bus (subsystem 2) and UI bridge `connection.py` (subsystem 3), then Ollama path (subsystem 4) by static read only.
Pending user decisions: BUG-022 (rotate/untrack secrets), BUG-023 (delete orphan test or locate visual cortex), AF1 (untrack experiments/), confirm uncommitted deletions, BUG-013.

## Superseded plan (chunk 3 as first written)
Chunk 3, in this order:
1. Re-run the interrupted test scope with output redirected to a log file (`... > "C:\Users\PARTH\Desktop\claude workspace\pytest_chunk3.log" 2>&1`), read the log with the Filesystem tool, and identify the two failures seen in `tests/unit/application`. Check no stray pytest process from chunk 2 (PID 24820) is still running.
2. Add regression tests for the unverified fixes (start rollback, headless early-death, health probes, KG quarantine/atomic save).
3. BUG-012: determine whether the 8 missing modules moved or were removed (`git log --diff-filter=D`), and whether their behavior is still registered elsewhere.
4. BUG-015/014: enumerate real tool registrations and `evaluate`/`authorize` callers.
5. Then the Gmail send end-to-end trace (`integrations/manager.py`, read-only: it has user edits).
Pending user decisions: confirm the uncommitted deletions/changes listed above; BUG-013 (bind approvals to arguments?). BUG-003 is closed as intentional.
