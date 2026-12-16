# PROPOSAL — Multi-agent orchestration and a live neural interface

Status: **design only.** No source file was changed. Patch sequence at the end.
Evidence base: chunk 4 of `INVESTIGATION_LOG.md` (read-only inspection of the
current tree at `f2c2334`).

---

## 1. What exists today (verified)

| Layer | Component | State |
|---|---|---|
| Tools | `agent_system/registry.py` (`ToolRegistry`, `ToolSpec`, `ToolInvokeRecord`, invoke listeners, timeout, authorizer hook) | Working |
| Tools | `agent_system/{hand,desktop,browser,system}_tools.py`, `workspace_policy.py`, `execution_policy.py` | Working |
| Tasks | `autonomy/task_engine/` — `TaskRecord`, plan steps, `ExecutionBudget`, checkpoints, approvals, `IndependentVerifier`, `SQLiteTaskStore`, `recover_on_startup` | Working, sequential |
| Reasoning | `cognition/coordinator` — `run_goal` tool loop | Working, single agent |
| Events | `runtime/events/router.py` — `EventRouter` with dedupe, dead letters, cross-loop marshalling, bounded background queue | Working |
| Telemetry | `runtime/ui_bridge/cognitive_map.py` — 10 fixed nodes, 11 static edges, real event-driven states | Working, static set |
| Rendering | `frontend/src/components/SpatialNeuralCore.tsx` — three.js, status colours, edge pulses, click inspector | Working |
| Model | `intelligence/gateway/model_gateway.py` (`UnifiedModelGateway`), `core/model_orchestrator/local_ollama.py` | Working, one gateway |

There is **no agent layer**: no agent identity, lifecycle, registry, state,
supervisor, scheduler or agent-to-agent channel. Searches for
`subagent|sub_agent|SubAgent|MultiAgent|multi_agent|delegate|spawn_agent`
find nothing outside tool code.

There is **no concurrency machinery**: zero matches for
`Semaphore|Queue(|max_concurrent|asyncio.gather` in `autonomy`, `cognition`
and `runtime/chat`. `TaskEngine.execute_task` walks `plan["steps"]` in a
`for` loop on the caller's asyncio task.

The neural view is **genuine but narrow**: real events, real task store, real
health; 10 hard-coded node ids, 11 static edges, and a 3.5 s poll. It cannot
show agents because the backend has none and because the node set is fixed.

---

## 2. Answers to the ten required questions

1. **What orchestration infrastructure exists?** None. The closest pieces are
   `TaskEngine` (durability, steps, budget, approval, verification) and
   `ToolRegistry` (permission-aware actions).
2. **What can already run concurrently?** asyncio tasks can: websocket
   handlers, `chat` promoting work with `create_task`, background work. But
   `TaskEngine` keeps no registry of running tasks, so concurrency is
   unmanaged and unrecoverable.
3. **What prevents real parallel agents?** Missing agent entity; no scheduler;
   no execution handles to cancel; approvals are keyed by tool name globally
   (BUG-013), so two agents would share one grant; SQLite store serialises
   writes through one connection; the topology can only show 10 fixed nodes.
4. **What can be reused?** `TaskEngine` (one TaskRecord per agent task),
   `ToolRegistry` + `PermissionEngine` (all actions), `EventRouter` (transport),
   `CognitiveTelemetryTracker` (topology), `SpatialNeuralCore` (renderer),
   `UnifiedModelGateway` (inference), `ExecutionBudget` (per-agent limits).
5. **Backend changes needed:** `AgentOrchestrator` (plan → dispatch → aggregate
   → verify), `AgentRuntime` (one execution unit), `ModelLease` scheduler,
   agent state table, new `RuntimeEventKind`s, dynamic nodes in
   `cognitive_map.py`, a push channel, and a shutdown path.
6. **Frontend changes needed:** agent node type, dynamic layout/orbit slots,
   entrance/exit animation, agent inspector fields, event-driven updates
   instead of poll-only.
7. **Agent state representation:** one canonical `AgentRecord` in the backend;
   the visual node is a projection of it, never a parallel truth.
8. **Event delivery:** new runtime event kinds pushed through the existing
   `EventRouter` → websocket `subscribe_all` fan-out, plus topology snapshots
   as the reconciliation source.
9. **Hardware scheduling:** a single inference lease (default concurrency 1),
   priority queue, VRAM guard, CPU fallback; agents doing non-LLM work
   (scanning files, inspecting a page) may run several at once.
10. **Independent verification:** every agent returns evidence; a separate
    verifier step re-checks claims with `IndependentVerifier` and marks
    disagreements instead of averaging them.

---

## 3. Why one model, many agents

Do **not** load nine models. On a 6 GB RTX 4050, Ollama already serialises.
Agents should be **roles over one model**: a role card (system prompt, allowed
tools, budget, acceptance rule) plus its own durable task and workspace view.
This keeps the local-first promise and avoids VRAM thrash.

A role has: `id`, `label`, `instruction`, `allowed_tools` (subset),
`default_budget`, `read_only` flag, `acceptance` (what counts as verified).

Proposed role set (all share the same underlying model unless the user installs
a smaller verifier):

`research`, `coding`, `debugging`, `system`, `browser`, `memory`, `planning`,
`verification`, `ui_inspection`.

---

## 4. Components

### 4.1 AgentOrchestrator (new)
Single entry point: `orchestrator.run(objective, *, budget, allowed_roles)`.

1. **Plan** — one model call produces a decomposition:
   `[{agent_role, objective, depends_on: [step_id], parallel_group}]`.
   Uses the existing planner prompt style; no new model.
2. **Validate** — reject cycles, reject steps whose tools the user has not
   allowed, clamp to `ExecutionBudget`.
3. **Dispatch** — starts every step whose dependencies are complete, subject to
   the scheduler. Independent steps start together.
4. **Aggregate** — collects agent results, runs conflict detection, and calls
   the verifier role for the merged output.
5. **Report** — returns a consolidated result plus per-agent evidence.

### 4.2 AgentRuntime (new)
One execution unit. It is **not** a chat session. Fields:

```
agent_id, role, parent_task_id, objective, state, step_index,
allowed_tools, budget, model_lease, started_at, ended_at,
evidence[], errors[], result_summary
```

States: `created → queued → active → waiting (approval/model) → verifying →
completed | failed | cancelled | terminated`.

It executes by calling `TaskEngine` on its own `TaskRecord` (reuse, not a
second engine), or `coordinator.run_goal` when the step has no plan. It owns a
`CancellationToken` and a per-agent `asyncio.Task` handle so the supervisor can
cancel it.

### 4.3 ModelLeaseScheduler (new)
- One `asyncio.Semaphore(n)` where `n = 1` by default; configurable.
- Before acquiring: read live VRAM (`nvidia-smi` already used by the telemetry
  path) and refuse to queue a large-context call when free VRAM is below a
  floor; degrade to smaller context or CPU model instead.
- Priority: `urgent` (user-facing) > `normal` (agent step) > `background`.
- Timeout per lease; a lease that leaks is reclaimed by the supervisor.
- Non-inference work does not take a lease, so parallelism still helps.

### 4.4 AgentSupervisor (new)
- Owns the registry of running `AgentRuntime`s.
- Heartbeats: each agent reports its step every N seconds; a stale agent is
  marked `failed` (reason `stalled`) and cancelled.
- Retry policy: `retry_limit` from budget, only for idempotent steps; an
  approval-required step is never auto-retried.
- Crash recovery: agents are rows in SQLite, so restart marks them `interrupted`
  and the orchestrator can resume from the last completed dependency.

### 4.5 VerificationAgent
- Input: the merged result + evidence list + the original objective.
- Runs `IndependentVerifier.compute_verification_level` and one model call that
  answers "does the evidence support the claim?".
- Output: `verified | partially_verified | unverified | contradicted` plus a
  reason. `contradicted` is surfaced to the user, never silently dropped.

---

## 5. Execution flow (end to end)

```
User objective
  -> ChatRuntime detects multi-part work
  -> AgentOrchestrator.run()
       1. plan (lease)
       2. validate (permissions, budget, cycles)
       3. emit orchestration.created
       4. for each ready step: AgentSupervisor.spawn()
              emit agent.created
              AgentRuntime.start() -> emit agent.activated, task.assigned
              acquire ModelLease (if the step needs inference)
              execute via TaskEngine/coordinator -> emit step.*, tool.*
              emit agent.waiting | agent.completed | agent.failed
       5. aggregate -> emit orchestration.aggregating
       6. verify   -> emit verification.*
       7. emit orchestration.completed
```

The neural view subscribes to the same events. There is exactly **one** source
of truth: `AgentRecord` in the backend.

---

## 6. State and event schemas

### 6.1 AgentRecord (SQLite `agents` table, new)

```json
{
  "agent_id": "agt_01H...",
  "parent_task_id": "tsk_...",
  "role": "debugging",
  "objective": "Trace why voice fast-path never fires",
  "state": "active",
  "step_index": 2,
  "allowed_tools": ["read_file", "code_search"],
  "budget": {"max_steps": 8, "timeout_seconds": 180, "retry_limit": 1, "max_tool_calls": 12},
  "model": "qwen2.5:7b",
  "depends_on": ["agt_01H...a"],
  "evidence": [{"check_name": "file:runtime/voice/runtime.py", "passed": true, "detail": "..."}],
  "error": null,
  "created_at": 0.0,
  "updated_at": 0.0
}
```

Migration is additive: new table, no change to `tasks`. `TaskEngine` keeps
owning the task rows; `AgentRecord` references them.

### 6.2 New `RuntimeEventKind` members

```
AGENT_CREATED        {agent_id, role, objective, parent_task_id}
AGENT_ACTIVATED      {agent_id, model}
AGENT_TASK_ASSIGNED  {agent_id, task_id, step_index, objective}
AGENT_PROGRESS       {agent_id, step_index, detail, elapsed_ms}
AGENT_COMMUNICATING  {from_agent, to_agent, message_type, summary}
AGENT_WAITING        {agent_id, reason: "approval"|"model"|"dependency"}
AGENT_COMPLETED      {agent_id, verification, summary}
AGENT_FAILED         {agent_id, error, retryable}
AGENT_TERMINATED     {agent_id, reason}
MODEL_INFERENCE_STARTED   {agent_id, model, prompt_tokens_est}
MODEL_INFERENCE_COMPLETED {agent_id, model, duration_ms}
TOOL_INVOKED         {agent_id, tool, risk_tier, duration_ms, ok}
```

`TOOL_INVOKED` can reuse `ACTIVITY` today, but a dedicated kind lets the view
draw a tool edge pulse without parsing prose.

### 6.3 Topology node extension (additive)

`NodeRuntimeState.group` gains `"agent"`. New optional fields:
`is_agent: bool`, `parent_id: str|null`, `role: str`, `model: str|null`,
`progress: float|null` (only when a real fraction exists), `display: bool`.

`snapshot()` merges `AgentSupervisor.list_visible()` into the node list and
emits agent edges `cognitive_core -> agent` (assignment) and
`agent -> tool_registry|llm_gateway|working_memory` (activity, only while the
agent is active).

---

## 7. Frontend design

- `CognitiveNode` gains `group: "agent"`, `is_agent`, `parent_id`, `role`,
  `model`, `progress`.
- **Layout:** dynamic agents are placed on an orbit around the core
  (`angle = 2π * index / max(6, count)`), with a slow drift and collision
  avoidance via simple repulsion. No random jitter that implies activity.
- **Entrance:** scale 0 -> target with ease-out over 420 ms, opacity fade.
  **Exit:** fade + shrink over 320 ms, then dispose the mesh.
- **Status:** same colour ramp as today (`processing`, `waiting`, `completed`,
  `error`); a failed agent keeps a dim red halo for 30 s.
- **Edges:** parent/child edges are tubes built when both nodes exist; pulses
  only from real `AGENT_COMMUNICATING`/`TOOL_INVOKED` events.
- **Inspector:** extend the existing floating inspector with role, objective,
  current step, model, tools used, elapsed, evidence, verification, error.
- **Delivery:** add a push message `agent_event` from the connection handler's
  `subscribe_all` fan-out; keep the 3.5 s topology poll as reconciliation.
  Poll interval should drop to 1.5 s only while `agents_active > 0`.

No new rendering dependency: three.js is already in use.

---

## 8. Security and permission boundaries

- An agent can only call tools in its `allowed_tools` list; the orchestrator
  sets the list from the role card **and** from the user's current autonomy
  mode. The registry still enforces `PermissionEngine` on every call.
- Agent identity is passed to the registry as `task_id`/`agent_id` so approvals
  are per task, not global. This depends on BUG-013 being fixed; until then,
  two agents can consume each other's approval.
- Read-only roles (`research`, `memory`, `verification`, `ui_inspection`) get a
  read-only tool subset and cannot write memory or files.
- `system` and `browser` roles require approval for every consequential action,
  even in AUTO mode.
- No agent may call `AgentOrchestrator` recursively; depth is capped at 1.
- All agent events carry `correlation_id` = parent task id, so the audit trail
  is complete.

---

## 9. Failure recovery

| Failure | Handling |
|---|---|
| Agent raises | mark `failed`, emit event, release lease, retry per budget if idempotent |
| Agent stalls (no heartbeat) | supervisor marks `failed:stalled`, cancels its asyncio task |
| Model gateway error | lease released, agent waits, one retry with smaller context |
| Approval denied | agent -> `cancelled`, dependent steps skipped with reason |
| Orchestrator crash | agents rows are `interrupted`; on restart resume ready steps only |
| Verifier contradiction | result marked `contradicted`, user sees both claims |

Cancellation is cooperative: token checked between steps and before each tool
call; a tool already running is awaited or timed out (registry timeout).

---

## 10. Testing strategy

1. **Unit** — `AgentRecord` transitions, dependency graph (cycles, ordering),
   scheduler concurrency cap, lease release on exception, stall detection.
2. **Contract** — every new event kind has a schema test; topology node for an
   agent has a matching record.
3. **Integration** — fake model + fake tools: 3 independent steps must run
   concurrently (assert overlapping `started_at`), dependent steps must not.
4. **Failure** — one agent raises; assert the others complete and the result is
   `partially_verified`, not `completed`.
5. **Frontend** — a pure function `layoutAgents(nodes)` is unit-testable;
   reducer that consumes `agent_event` has a test.
6. **No mocks for the live path** — the existing habit of asserting on MagicMock
   `execute` (visible in `TaskEngine.execute_task`) should not be copied.

---

## 11. Performance notes

- Inference stays serialised; concurrency comes from non-LLM work and from
  overlapping tool I/O, which is the honest win on this hardware.
- Each running agent costs one asyncio task plus one `TaskRecord`; SQLite writes
  are small. The real cost is prompt tokens, so each agent gets a trimmed
  context (its objective, its dependency outputs, no full chat history).
- Topology snapshots grow with agent count; cap visible agents at 8 (the view
  degrades gracefully, the rest stay in the inspector/task list).
- Push events are coalesced: `AGENT_PROGRESS` at most once per second per agent.

---

## 12. Patch sequence (each independently reviewable)

| # | Patch | Risk | Why this order |
|---|---|---|---|
| P1 | `FIX-001` TaskEngine shutdown + wiring | Low | Precondition for crash-safe agents |
| P2 | `AgentRecord` model + SQLite table + store methods | Low | Pure addition, no behaviour change |
| P3 | `AgentRuntime` + `AgentSupervisor` with sequential execution | Med | Proves lifecycle/events with one agent |
| P4 | `ModelLeaseScheduler` + parallel dispatch for independent steps | Med | Real concurrency, bounded |
| P5 | New runtime event kinds + `agent_event` push channel | Med | Frontend contract |
| P6 | `cognitive_map` dynamic agent nodes + edges | Low | Visual truth |
| P7 | `SpatialNeuralCore` agent layout, entrance/exit, inspector | Med | UI |
| P8 | Orchestrator planner + aggregation + conflict detection | High | Multi-step objectives |
| P9 | Verification agent wired into the result path | Med | Honest outcomes |

P2-P4 can be developed and tested headless without touching the UI, so the
system stays usable at every step.

---

## 13. Open questions for the owner

1. Should agents be user-triggered only, or may the orchestrator spawn them from
   an autonomous objective? (Affects approval UX and cost.)
2. Autonomy default: how many concurrent agents are acceptable while the user
   is present (2? 4?)? This is the scheduler's default `n`.
3. Should the verifier use the same model (cheap, weaker independence) or a
   second local model (stronger, more VRAM)?
4. Are agent results allowed to write to memory directly, or only through the
   Memory Agent with a consolidation pass?
5. Do you want an explicit "agent workspace" folder under `data/` for file
   artifacts, or should agents share the normal workspace policy?
