"""Executive planner for structured multi-step task plans."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class PlanStep:
    type: str
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class Plan:
    steps: list[PlanStep] = field(default_factory=list)
    rationale: str = ""


@dataclass
class DeliberationContext:
    signal: Any = None
    working_context: dict[str, Any] = field(default_factory=dict)
    active_goal: Any = None
    knowledge_nodes: list[Any] = field(default_factory=list)
    self_state: dict[str, Any] = field(default_factory=dict)
    uncertainty: Any = None
    raw_input: str = ""


_AMBIGUOUS_DESTRUCTIVE_RE = re.compile(
    r"\b(?:delete|remove|wipe|erase|format|drop)\b.*\b(?:file|files|folder|all|everything|it|that|this)\b",
    re.IGNORECASE,
)


class Planner:
    """Plans safe, grounded steps and filters malformed model envelopes."""

    def __init__(
        self,
        model_gateway: Any = None,
        tool_registry: Any = None,
        *,
        llm_caller: Any = None,
        identity_context: Any = None,
    ) -> None:
        self.model_gateway = model_gateway
        self.tool_registry = tool_registry
        self.llm_caller = llm_caller
        self.identity_context = identity_context

    async def plan(self, ctx: Any) -> Plan:
        goal = getattr(ctx, "active_goal", None)
        raw_input = str(getattr(ctx, "raw_input", "") or "")
        goal_text = raw_input or str(getattr(goal, "description", "") or goal or "")
        if goal_text and _AMBIGUOUS_DESTRUCTIVE_RE.search(goal_text):
            return Plan(
                steps=[
                    PlanStep(
                        type="respond",
                        payload={
                            "content": "Which specific file or target would you like me to remove?"
                        },
                    )
                ],
                rationale="clarify_ambiguous_destructive_request",
            )
        if getattr(self, "llm_caller", None) is not None:
            return await self._llm_plan(ctx)
        return Plan(
            steps=[PlanStep(type="respond", payload={"content": goal_text or "Ready."})],
            rationale="direct_plan",
        )

    async def _llm_plan(self, ctx: Any) -> Plan:
        goal = getattr(ctx, "active_goal", None)
        raw_input = str(getattr(ctx, "raw_input", "") or getattr(goal, "description", "") or goal or "")
        if raw_input and _AMBIGUOUS_DESTRUCTIVE_RE.search(raw_input):
            return Plan(
                steps=[
                    PlanStep(
                        type="respond",
                        payload={
                            "content": "Which specific file or target would you like me to remove?"
                        },
                    )
                ],
                rationale="clarify_ambiguous_destructive_request",
            )
        if getattr(self, "llm_caller", None) is None:
            return Plan(
                steps=[PlanStep(type="respond", payload={"content": raw_input or "Ready."})],
                rationale="direct_plan",
            )
        sys_prompt = self.identity_context() if callable(getattr(self, "identity_context", None)) else ""
        reply = await self.llm_caller(sys_prompt, [{"role": "user", "content": raw_input}])
        parsed = self._parse(str(reply or ""), ctx, allow_raw_fallback=False)
        if parsed is not None:
            return parsed
        text = str(reply or "").strip() or "Ready."
        return Plan(
            steps=[PlanStep(type="respond", payload={"content": text})],
            rationale="direct_response",
        )

    def _parse(
        self,
        raw_text: str,
        ctx: Any,
        *,
        allow_raw_fallback: bool = True,
    ) -> Plan | None:
        text = (raw_text or "").strip()
        if not text:
            return None
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                if {"context", "knowledge", "self", "uncertainty"}.issubset(obj.keys()):
                    if not allow_raw_fallback:
                        return None
                    return Plan(
                        steps=[
                            PlanStep(
                                type="respond",
                                payload={"content": "Let me know what you would like me to do next."},
                            )
                        ],
                        rationale="filtered_echoed_internal_state",
                    )
                if "tool_name" in obj or "tool_args" in obj:
                    if not allow_raw_fallback:
                        return None
                    return Plan(
                        steps=[
                            PlanStep(
                                type="respond",
                                payload={"content": "I could not complete that action without a valid step."},
                            )
                        ],
                        rationale="filtered_raw_tool_envelope",
                    )
        except Exception:
            pass

        if not allow_raw_fallback:
            return None
        return Plan(
            steps=[PlanStep(type="respond", payload={"content": text})],
            rationale="raw_text_fallback",
        )
