# FIX-004 — Orphan test triage (104 collection errors)

- Bug IDs: BUG-012, BUG-023
- Severity: High (coverage), no runtime impact
- Files: `tests/**` only
- Action: **list only.** This audit deleted nothing.

## Measured state (chunk 4)

- 1019 tests collected, 104 collection errors.
- Unit folders: 787 passed, 2 skipped, 20 failed, 88 errors.
- Errors come from imports of modules that are not in this repository and were
  never in its history (`git log --diff-filter=D` finds no deletion).

## Missing modules, by number of error files

| Module | Files |
|---|---|
| `programming` | 16 |
| `resource_bus` | 10 |
| `model_orchestrator` | 9 |
| `api_registry.config` | 8 |
| `actuation` | 7 |
| `cognition.schemas` | 4 |
| `brain.action.action_system` | 4 |
| `application.composition.paths` | 4 |
| `scheduler`, `agent_system.orchestrator`, `agent_system.image_tools`, `api_registry.errors`, `brain.response_style.response_style`, `brain.identity.identity`, `application.control.{master,os_control}`, `agent_system.{audit_log,autonomy,llm_bridge_v2,tool_result_limits,workspace_tools}`, `brain.llm_bridge`, `brain.memory.working`, `io_gateway`, `idle_cycle`, `health_supervisor`, `core.event_bus.*`, `core.model_orchestrator.{gateway,models,models_v2,gpu_resource_manager}` | 1-2 each |

Two broken imports (module exists, symbol does not):
`brain.executive.turn_context.reset_progress`, `autonomy.task_engine.models.InvalidStateTransitionError`,
`cognition.IntentionState`.

## Decision needed per group

**Delete (safe):** tests that assert a capability with no implementation in the
repo and no importers of that name — `test_visual_cortex_integration.py`
(BUG-023), `tests/unit/capabilities/programming/*`, `tests/unit/core/*`
(`resource_bus`, `event_bus` health), `tests/unit/api_registry/*` (the whole
`api_registry` package is stale: `config`, `errors`, adapters exist? check), the
`programming`/`actuation`/`scheduler`/`idle_cycle`/`health_supervisor` groups,
`tests/unit/agent_system/test_{image_tools,autonomy_core,nested_delegation,tool_result_limits,workspace_tools,audit_log}.py`.

**Keep and repair (coverage matters):**
`tests/unit/agent_system/test_hand_tools_path_authorization.py` and
`test_hand_os_control_authority.py`. They exercise real security behaviour but
import missing helpers. Port them to the current
`agent_system/workspace_policy.py` + `registry.invoke` API instead of deleting.

**Investigate before deciding:**
- `tests/unit/brain/*` 18 failures: tests describe a `cognitive_router` and a
  local greeting fast path. Decide whether to restore the feature or update the
  tests. The live `Planner` always calls the model, so a greeting costs an
  inference today.
- `tests/harness/test_companion_behavior_suite.py` evaluates `gmail.send` with a
  stub tier `"reversible"` while the real registration is `system_control`
  (recorded earlier). It cannot catch policy regressions.

## Suggested order

1. Fix the two symbol imports (may recover ~10 files at once).
2. Repair the two authorization tests (highest value).
3. Delete the zero-implementation groups, one commit per group, so the change
   is easy to review.
4. Decide the brain router question; then either restore or delete.
5. Add `--strict-markers`/a CI gate so collection errors cannot creep back.
   (`pytest.ini` already sets `norecursedirs`; a `-p no:randomly`-free simple
   `pytest --collect-only -q` check in CI would be enough.)
