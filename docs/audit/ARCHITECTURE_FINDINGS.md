# Architecture Findings

Verified systemic issues. Leads go to BUG_REGISTER.md.

## Confirmed
- AF1 (hygiene): 743 files under `experiments/` are tracked in Git although TODO.md says they should not be. Needs a user decision (untracking is a Git change; not done by audit).
- AF2 (docs): No root README or CLAUDE.md, yet TODO.md relies on them. TODO.md also describes composition code that does not exist (`_compose_tier3_respiratory`, `diagnostics.py`, `paths.py`, `build_hand_gateway`), so it cannot be trusted.
- AF3 (two architectures): The running system uses a slim composition (4 components) plus a large ad-hoc "Phase 1-6" wiring block inside `start_runtime()`. A second, older design (`application/composition/adapters/`, `compose_links_extra.py`, `core/component_registry`, `core/health_supervisor`) is orphaned and partly un-importable. Risk: fixes applied to the dead layer do nothing, and tests on it give false confidence. Proposal (needs decision): either delete the orphaned layer with its tests, or reconnect it deliberately; do not keep both.
- AF4 (lifecycle ownership): `start_runtime` is the only live owner of startup/shutdown, but it has no rollback and inconsistent error boundaries (BUG-007). Proposed fix: wrap the body so a partial failure calls `stop_runtime` on what exists; do after the user confirms.
- AF5 (health honesty): runtime "health" for brain/memory/event_bus is structural, not a probe (BUG-005). Any UI or diagnostic showing "healthy" for these is not evidence the LLM or DB works.

- AF6 (empty shells, verified chunk 3): `core/{actuation,component_registry,event_bus,health_supervisor,idle_cycle,reflex_engine,resource_bus,scheduler}` and `capabilities/{visual,programming}` contain ZERO .py files (only `__pycache__`/empty dirs; `capabilities/` has no tracked files at all). These are the cores the deleted adapters wrapped. Their code is not in this repo, so reflex engine, health supervisor, idle/sleep cycle, resource bus, scheduler, visual cortex and programming cortex are not running and cannot run from this tree. Present with real source but NOT imported by the live-entry dirs searched (`runtime`, `application`, `brain`, `agent_system`, `integrations`, `services`, `memory`; NOT searched: `autonomy`, `intelligence`, `hub`, `tools`, `skills`, `plugins` so a second importer is still possible): `regulation`, `signals/reward`, `signals/incidents`, `self_model`, `threat_monitor`, `maintenance`. Wired live: `brain`, `memory`, `cognition` (coordinator), `perception` (ephemeral input, auditory), `security` (permission engine, vault, google auth), `core/model_orchestrator` (local_ollama, gpu manager).
- AF3 resolution (adapters deletion, chunk 3): the 26 deleted adapters were lifecycle wrappers whose base class imported the non-existent top-level `component_registry`, so the package could not be imported. No live code, PyInstaller spec, script or frontend file imports `application.composition.adapters` or `compose_links_extra` (searched py/ts/tsx/md/bat/spec/json; the only other `.adapters` hit is the unrelated LoRA module `model_evolution/merging.py`). Deletion removes no working behaviour. What it does expose: `ApplicationComposition` still declares `adapters`/`component_registry` fields (`runtime/contracts/application.py`, `compose.py:141,260`) and `runtime/diagnostics/health.py:23` imports `component_registry.contracts.health` (not on any live import path; unreferenced by live code per grep of runtime/application/brain/agent_system).

## To investigate
- Whether anything outside tests imports `core/*` packages (event_bus, reflex_engine, health_supervisor, scheduler, resource_bus, idle_cycle, actuation).
- Duplicate package pairs: `plugins` vs `plugin_system`, `skills` vs `skill_system`, `capabilities` vs `capability_runtime`.

## Chunk 4 additions (verified 2026-12-16)

- AF7 (no orchestration layer): there is no agent identity, lifecycle, registry,
  scheduler, supervisor or agent-to-agent channel anywhere in the tree. A
  codebase-wide search for `subagent|sub_agent|SubAgent|MultiAgent|multi_agent|delegate|spawn_agent`
  returns tool-code hits only. `agent_system/` (8 files) is a tool layer, not an
  agent layer. Any multi-agent feature must be built, not enabled.
- AF8 (no concurrency machinery): zero matches for
  `Semaphore|Queue(|max_concurrent|concurrency|asyncio.gather` in `autonomy`,
  `cognition`, `runtime/chat`. `TaskEngine.execute_task` is a sequential loop on
  the caller's asyncio task, keeps no handle registry, and cannot be cancelled.
  Concurrency today comes only from accidental `create_task` sites, unmanaged.
- AF9 (telemetry transport is poll-based): the neural view is fed by
  `get_cognitive_topology` request/response. `CognitiveTelemetryTracker` builds
  10 fixed nodes and 11 static edges; `SpatialNeuralCore` has a hard-coded 3D
  position map for exactly those 10 ids. The renderer is real-data driven (good),
  but the node set and the transport are closed to dynamic actors (agents).
- AF10 (single task, single model): one `UnifiedModelGateway` with a model-slot
  list, one TaskEngine, one coordinator loop. The local hardware is the reason
  (6 GB VRAM), and it is also the design constraint any orchestration proposal
  must respect: parallelism must come from tool I/O and non-LLM work, not from
  loading more models.
- AF11 (test estate is two codebases): 104 collection errors reference modules
  that never existed in this git history, plus 18 brain tests that describe a
  `cognitive_router`/greeting fast path the live Brain does not have. The test
  estate is partly from an older, larger codebase. Treat a green test run as
  weak evidence until this is triaged (FIX-004).
