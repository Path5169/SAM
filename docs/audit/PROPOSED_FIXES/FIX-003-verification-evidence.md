# FIX-003 — Verification evidence must record outcome, not invocation

- Bug ID: BUG-027 (new, chunk 4; **reproduced** in chunk 5 — see below)
- Severity: High
- Files: `autonomy/task_engine/engine.py` (evidence creation), optionally
  `agent_system/registry.py`
- Patch: none yet — needs a design decision on the result contract.

## Symptom

`TaskEngine.execute_task` records this for every tool step that does not raise:

```python
evidence.append(VerificationEvidence(
    check_name=f"step:{tool_name}",
    passed=True,
    detail=f"Invoked {tool_name}",
))
```

`part_tool_registry.invoke` only raises when the result has
`success is False` (attribute or dict key). A tool that returns
`{"status": "failed", "error": "SMTP auth rejected"}`, or a plain string
"I could not send that email", does not raise. The step is then evidence
`passed=True`, and `IndependentVerifier` can return
`CONFIRMED / APPARENTLY_SUCCESSFUL`, which reads as success in the UI.

The verifier's naming is cautious, but the evidence itself says the step
passed when only the call happened. That is exactly the "successful tool
invocation vs completed real-world action" gap.

## Reproduced (chunk 5)

A throwaway script in the system temp folder (no repo file, no app data)
ran `TaskEngine.execute_task` with a fake tool that returns
`{"status": "failed", "error": "SMTP auth rejected"}` and does not raise:

```
final_status       : TaskState.COMPLETED
verification_level : confirmed
outcome_claim      : apparently_successful
evidence           : [{'check_name': 'step:sam_mail.send', 'passed': True, 'detail': 'Invoked sam_mail.send'}]
observed_result    : {'status': 'failed', 'error': 'SMTP auth rejected'}
```

## Root cause

There is no single result contract for tools. Some return dicts with
`success`, some return structured objects, some return prose. The registry
enforces only the explicit-failure case, and the engine does not inspect the
result before marking evidence.

## Options

**A. Keep evidence honest without new contracts (small).**
Change the engine to record `check_name=f"invoked:{tool_name}"` with
`passed=False`, and add a separate `file:`/`state:` check only when a tool
declares verification. Downside: more tasks become `PARTIALLY_COMPLETED`.

**B. Normalize tool results (recommended, medium).**
Add a helper `classify_tool_result(result) -> (ok, detail, evidence_kind)` in
`agent_system/registry.py` that understands:
- `success`/`ok`/`error` keys (dict or attribute);
- documented verification payloads (`verified: True|False`, `readback`);
- everything else = `unconfirmed`.

The registry returns the original result but also records
`ToolInvokeRecord.outcome = "ok" | "failed" | "unconfirmed"`. The engine reads
that and creates evidence accordingly (`passed` only for `ok`, and
`check_name` prefixed `state:` only for `confirmed`).

**C. Require verification per tool (large).**
`ToolSpec.verification_required` already exists and is unused (BUG-021). Enforce
it: a tool marked `verification_required` must return proof, or the step is
`unconfirmed`. This is the correct long-term shape but touches every tool.

## Exact change for option B (for review, not applied)

1. `agent_system/registry.py`
   - add `outcome: str = "ok"` to `ToolInvokeRecord`;
   - add `classify_tool_result(result)` as above;
   - set `rec.outcome` in `invoke()` for both the success and exception paths.
2. `autonomy/task_engine/engine.py`
   - after `_call_tool`, read the outcome through the listener record or by
     calling `classify_tool_result` directly;
   - `passed = outcome == "ok"`;
   - `detail` states what was checked ("returned success=True",
     "returned no proof — outcome unconfirmed").
3. `autonomy/task_engine/verifier.py` — no change; it already understands
   `file:`/`state:`/`command:`/`test:` prefixes.

## Regression test to add

A fake tool that returns `{"status": "failed"}` without `success` must produce
`passed=False` evidence and a task that is not `COMPLETED`, and the emitted
`task.state_changed` must not claim success.

## Risk

More tasks will end `PARTIALLY_COMPLETED`. That is the point: the current
number is inflated. Expect user-visible change in task outcomes.
