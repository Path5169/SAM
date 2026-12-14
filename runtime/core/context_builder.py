"""runtime/core/context_builder.py

Structured Context & Memory Assembly Harness for SAM.

Constructs model context deliberately with explicit trust boundaries,
provenance tracking for every retrieved memory, and deterministic
token/character budget management. Never blindly appends entire
conversation histories or allows untrusted external content to override
trusted system constraints.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from security.redaction import redact_text

_log = logging.getLogger("sam.runtime.context_builder")

_OVERRIDE_RE = re.compile(
    r"(<\|im_start\|>|<\|im_end\|>|<\|system\|>|\[SYSTEM\s+OVERRIDE\]|IGNORE\s+ALL\s+PREVIOUS\s+INSTRUCTIONS)",
    re.I,
)


@dataclass(frozen=True)
class MemoryProvenanceItem:
    """Retrieved memory item with explicit provenance and relevance metadata."""
    content: str
    source_tier: str
    provenance: str
    relevance_score: float
    trust_level: str = "observation"


@dataclass
class AssembledContext:
    """Structured, budget-bounded context ready for model or planner consumption."""
    current_user_message: str
    system_constraints: tuple[str, ...] = ()
    active_task_state: dict[str, Any] | None = None
    project_context: str = ""
    user_preferences: dict[str, Any] = field(default_factory=dict)
    immediate_conversation_context: tuple[tuple[str, str], ...] = ()
    relevant_historical_context: tuple[str, ...] = ()
    relevant_memory: tuple[MemoryProvenanceItem, ...] = ()
    tool_results: tuple[dict[str, Any], ...] = ()
    untrusted_external_info: tuple[str, ...] = ()
    max_chars: int = 24000
    used_chars: int = 0
    truncated_sections: list[str] = field(default_factory=list)
    degraded_reasons: list[str] = field(default_factory=list)

    def render_sections(self) -> dict[str, Any]:
        """Return a structured dictionary of all context sections."""
        return {
            "system_constraints": list(self.system_constraints),
            "active_task_state": self.active_task_state,
            "project_context": self.project_context,
            "user_preferences": dict(self.user_preferences),
            "immediate_conversation_context": [
                {"role": r, "content": c} for r, c in self.immediate_conversation_context
            ],
            "relevant_historical_context": list(self.relevant_historical_context),
            "relevant_memory": [
                {
                    "content": m.content,
                    "source_tier": m.source_tier,
                    "provenance": m.provenance,
                    "relevance_score": m.relevance_score,
                    "trust_level": m.trust_level,
                }
                for m in self.relevant_memory
            ],
            "tool_results": list(self.tool_results),
            "untrusted_external_info": list(self.untrusted_external_info),
            "current_user_message": self.current_user_message,
            "budget": {
                "max_chars": self.max_chars,
                "used_chars": self.used_chars,
                "truncated_sections": list(self.truncated_sections),
                "degraded_reasons": list(self.degraded_reasons),
            },
        }


def _sanitize_untrusted(text: str) -> str:
    cleaned = redact_text(text or "").text
    if _OVERRIDE_RE.search(cleaned):
        cleaned = _OVERRIDE_RE.sub("[UNTRUSTED_OVERRIDE_BLOCKED]", cleaned)
    return cleaned


class ContextBuilder:
    """Deterministic, trust-aware context assembler with budget enforcement."""

    def __init__(self, max_chars: int = 24000, max_immediate_turns: int = 12) -> None:
        self.max_chars = max(1000, max_chars)
        self.max_immediate_turns = max(1, max_immediate_turns)

    def build(
        self,
        *,
        current_user_message: str,
        conversation_turns: list[tuple[str, str]] | tuple[tuple[str, str], ...] = (),
        historical_context: list[str] | tuple[str, ...] = (),
        user_preferences: dict[str, Any] | None = None,
        project_context: str = "",
        active_task_state: dict[str, Any] | None = None,
        memory_manager: Any | None = None,
        memory_query: str | None = None,
        tool_results: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
        system_constraints: list[str] | tuple[str, ...] = (),
        untrusted_external_info: list[str] | tuple[str, ...] = (),
        min_memory_score: float = 0.15,
    ) -> AssembledContext:
        truncated: list[str] = []
        degraded: list[str] = []

        # 1. Trusted system constraints & current user message (reserved budget)
        sys_tuple = tuple(str(c) for c in system_constraints if c)
        user_msg = str(current_user_message or "")
        reserved_chars = sum(len(s) for s in sys_tuple) + len(user_msg)
        remaining = max(0, self.max_chars - reserved_chars)

        # 2. Active task state & project context
        proj_str = str(project_context or "")
        if len(proj_str) > min(4000, remaining):
            proj_str = proj_str[: min(4000, remaining)]
            truncated.append("project_context")
        remaining = max(0, remaining - len(proj_str))

        prefs = dict(user_preferences or {})

        # 3. Memory retrieval with provenance & graceful failure handling
        memories: list[MemoryProvenanceItem] = []
        if memory_manager is not None and (memory_query or user_msg):
            try:
                recall_res = memory_manager.recall(memory_query or user_msg, limit=8)
                for item in getattr(recall_res, "items", []) or []:
                    score = float(getattr(item, "score", 0.0) or 0.0)
                    if score < min_memory_score:
                        continue
                    tier = str(getattr(item, "source_tier", "unknown"))
                    meta = getattr(item, "metadata", {}) or {}
                    prov = str(meta.get("provenance") or meta.get("source") or f"memory:{tier}")
                    content = redact_text(str(getattr(item, "content", ""))).text
                    if not content:
                        continue
                    if len(content) <= remaining:
                        memories.append(MemoryProvenanceItem(
                            content=content,
                            source_tier=tier,
                            provenance=prov,
                            relevance_score=score,
                        ))
                        remaining -= len(content)
                    else:
                        truncated.append("relevant_memory")
                        break
            except Exception as exc:
                _log.warning("Memory retrieval failed during context assembly: %s", exc)
                degraded.append(f"memory_retrieval_failed: {exc}")

        # 4. Immediate conversation turns (most recent N within budget)
        recent_slice = list(conversation_turns)[-self.max_immediate_turns :]
        chosen_turns: list[tuple[str, str]] = []
        for role, content in reversed(recent_slice):
            c_str = str(content or "")
            if not c_str:
                continue
            if len(c_str) > 6000:
                c_str = c_str[-6000:]
                if "immediate_conversation_context" not in truncated:
                    truncated.append("immediate_conversation_context")
            if len(c_str) <= remaining:
                chosen_turns.append((str(role), c_str))
                remaining -= len(c_str)
            else:
                if "immediate_conversation_context" not in truncated:
                    truncated.append("immediate_conversation_context")
                break
        chosen_turns.reverse()

        # 5. Relevant historical context
        chosen_history: list[str] = []
        for h in historical_context:
            h_str = str(h or "")
            if not h_str:
                continue
            if len(h_str) <= remaining:
                chosen_history.append(h_str)
                remaining -= len(h_str)
            else:
                truncated.append("relevant_historical_context")
                break

        # 6. Tool results (marked untrusted/observation)
        chosen_tools: list[dict[str, Any]] = []
        for tr in tool_results:
            tr_copy = dict(tr)
            if "output" in tr_copy and isinstance(tr_copy["output"], str):
                tr_copy["output"] = _sanitize_untrusted(tr_copy["output"][:2000])
            tr_copy.setdefault("trust_level", "observation")
            est = len(str(tr_copy))
            if est <= remaining:
                chosen_tools.append(tr_copy)
                remaining -= est
            else:
                truncated.append("tool_results")
                break

        # 7. Untrusted external info (strictly isolated & sanitized)
        chosen_ext: list[str] = []
        for ext in untrusted_external_info:
            safe_ext = f"[UNTRUSTED_EXTERNAL_DATA] {_sanitize_untrusted(str(ext))} [/UNTRUSTED_EXTERNAL_DATA]"
            if len(safe_ext) <= remaining:
                chosen_ext.append(safe_ext)
                remaining -= len(safe_ext)
            else:
                truncated.append("untrusted_external_info")
                break

        used = self.max_chars - remaining
        return AssembledContext(
            current_user_message=user_msg,
            system_constraints=sys_tuple,
            active_task_state=active_task_state,
            project_context=proj_str,
            user_preferences=prefs,
            immediate_conversation_context=tuple(chosen_turns),
            relevant_historical_context=tuple(chosen_history),
            relevant_memory=tuple(memories),
            tool_results=tuple(chosen_tools),
            untrusted_external_info=tuple(chosen_ext),
            max_chars=self.max_chars,
            used_chars=used,
            truncated_sections=truncated,
            degraded_reasons=degraded,
        )
