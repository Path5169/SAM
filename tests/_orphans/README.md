# Quarantined tests

These test files were moved here from `tests/` on 2026-12-16. They are kept
for reference and are not deleted. `conftest.py` makes pytest ignore this
folder.

## Why they are here

1. **Orphan tests (104 collection errors).** These tests import modules that
   are not in this repository and were never in its git history:
   `programming`, `resource_bus`, `model_orchestrator`, `actuation`,
   `scheduler`, `idle_cycle`, `health_supervisor`, `api_registry.config`,
   `agent_system.orchestrator`, `application.control.*`, `brain.llm_bridge`,
   `brain.response_style`, `io_gateway`, and others.
   Decision: these subsystems are not needed for long-term SAM. Tests were
   moved, not deleted.

2. **Brain router tests (18 failures).** `test_cognitive_router_integration.py`,
   `test_compound_requests_reach_agent.py`, `test_general_chat_llm_fallback.py`,
   and `test_planner_tool_only.py` describe a `cognitive_router` and a local
   greeting fast path that do not exist in the live code. The live Planner
   always calls the model. Decision: the router feature is not restored; the
   tests are quarantined.

3. **Visual cortex test.** The `visual.*` capability has no implementation in
   this repository.

## What stays active

`tests/unit/agent_system/test_hand_tools_path_authorization.py` and
`test_hand_os_control_authority.py` also import missing modules and are
quarantined here. Security path/OS regression coverage still exists in
`tests/unit/security`.
