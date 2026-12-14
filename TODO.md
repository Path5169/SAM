# TODO

Open work for SAM, most important first. Check items off as they land. Context for an AI assistant is in `CLAUDE.md`.

## 0. Verify the adapter rebuild (do this first)

The `application/composition/adapters/` package was rebuilt from scratch after its files were deleted, and three subsystems were newly wired. It was exercised in isolation with stand-in cores, **not** against the real application.

- [x] `python -m pytest tests/unit/application/composition -q`
- [x] `python sam.py --diagnostic`: every component `healthy` or `degraded` with a reason; no `UNHEALTHY`.
- [x] Confirm the cross-link section lists these as **wired**: `RewardCore -> Brain/EventBus`, `MemoryCore -> EventBus`, `HandExecutionGateway`.
- [ ] Start the full app (`tools\launchers\start_sam.bat`), send a chat message, then stop it cleanly. Confirm no traceback and no hang on shutdown.
- [ ] Try a fast-path reflex (for example a media pause/play command) and confirm it still executes through the gateway.
- [x] Add real tests: `tests/unit/application/composition/test_adapters.py` (every adapter instantiates, full lifecycle runs, a failing core degrades instead of raising, Pain/Security activate `core.lifecycle`, async cores run on the `sam-adapter-loop` thread).

## 1. Runtime behaviour that could not be checked from outside

- [ ] **Event bus loop binding.** The bus is activated on the shared adapter loop; chat code publishes from other loops. Confirm publish/subscribe works end to end and that no "attached to a different loop" errors appear.
- [ ] **Health probe cost.** Probes run on the heartbeat. Confirm none is slow; `reflex_engine` and `threat_monitor` call their bridges (5 s timeout) and `component_registry` validates (cached 10 s).
- [ ] **Registry dependency edges.** `compose_links_extra.py` adds `reward -> event_bus` and `memory -> event_bus`. Confirm no cycle is reported and the startup order is sensible.
- [ ] **Brain resume.** `BrainAdapter` has no true suspend; recover re-calls `activate()`. Confirm that is idempotent for the real `Brain`.

## 2. Wiring gaps found, not yet fixed

- [ ] **Reflex engine receives no event-bus signals.** Only direct signal injection reaches it. Needs a subscription from the event bus to `inject_signal`; the signal shape must be confirmed first.
- [ ] **Reflex outbox consumers.** `ReflexEngineAdapter` now drains Brain notifications and escalations into bounded buffers, but nothing forwards them. Decide where they should go (Brain, pain/incidents, UI).
- [ ] **Threat monitor registration.** Components are not registered with the threat monitor at startup; it observes only what is reported to it. Register admitted components after birth.
- [ ] **`RegulationPortForSleep` returns hardcoded zeros** for stress and recovery urgency. Needs a design decision on where those values come from.
- [x] **Reward persistence.** Reward uses `JSONFileRewardRepository` under `data/reward/`.
- [x] **Reward links use public `add_awareness_sink()` / `add_propagator()`** on `RewardCore` in `compose_links_extra.py`.
- [ ] Audit remaining `cross_links*` shims that appear unreferenced by `compose_tiers.py` (many are used indirectly through `build_*` factories; confirm each) and either wire or delete.

## 3. Naming cleanup (body-part vocabulary)

Package and component ids are already plain. These still use the older vocabulary:

- [x] Variables in `compose_tiers.py`: `circulatory_*` (resource bus), `respiratory_*` (io gateway), `lymphatic_*` (maintenance), `endocrine_*` (regulation), `sensory_*` (perception), `spinal_*` (reflex engine), `ns_instance` (event bus), `sleep_*` (idle cycle).
- [x] Function names: `_compose_tier3_respiratory`, `_compose_tier4_sleep_lymphatic_security`.
- [ ] Shim classes in `cross_links*`: `...ForRespiratory`, `...ForLymphatic`, `...ForSensory`, `...ForSleep`.
- [x] Adapter classes: `HandSystemAdapter`, `PainSystemAdapter`, `SleepSystemAdapter`, `RewardSystemAdapter` (renamed to `ActuationAdapter`, `IncidentsAdapter`, `IdleCycleAdapter`, `RewardAdapter` in `compose_tiers.py` and `adapters/__init__.py`).
- [x] Constants in `core/component_registry/links/policy.py` (`SKIN`, `DIGESTIVE_SYSTEM`, `PAIN_SYSTEM`) and the `spinal-cord-loop` thread name.

Do this as one mechanical, test-backed change, not piecemeal.

## 4. Product gaps (from the README)

- [ ] Memory recall can miss a detail when a follow-up gives no useful clue.
- [ ] Chat session does not resume across a backend restart.
- [ ] Reliable Windows voice playback.
- [ ] A more complete assistant interface.
- [ ] Background autonomy: clear authority, scheduling and observable outcomes before it is treated as finished.
- [ ] The fine-tuned `luna_7b_agent_v2` model adapter is isolated for evaluation and is not the primary chat model; decide whether to promote it.

## 5. Repository hygiene

- [x] Consolidated/removed obsolete root-level and `docs/` audit/phase report files (`PHASE_*.md`, `FLUX_*.md`, `IMPLEMENTATION_REPORT.md`, `MODEL_SWITCHING_TESTS.md`, `docs/reports/`).
- [ ] Keep `experiments/` out of version control and out of source archives (large model files).
- [ ] Add a short `CONTRIBUTING` section to `docs/` pointing at `CLAUDE.md` rules (hooks never raise, health never blocks).
- [ ] Review `application/composition/diagnostics.py` further: it referenced component-source metadata that no longer existed; `paths.py` now provides a compatibility inventory (`PYTHON_COMPONENT_SOURCES`). Decide whether that report is still wanted or should be derived from the registry.
