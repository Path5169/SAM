"""Modern local-first Brain coordinator backed by UnifiedModelGateway and local Ollama."""
from __future__ import annotations

import logging
import os
from typing import Any

from brain.executive.turn_context import get_recent_turns
from brain.identity.personality import PersonalityTraits
from cognition.coordinator.tool_loop import run_tool_loop
from intelligence.gateway.schemas import InferenceRole

logger = logging.getLogger("sam.brain")


class Brain:
    """Core conversational & reasoning coordinator for SAM."""

    def __init__(
        self,
        *,
        model_gateway: Any = None,
        memory_core: Any = None,
        knowledge_graph: Any = None,
        tool_registry: Any = None,
        personality: PersonalityTraits | None = None,
        effort_policy: Any = None,
    ) -> None:
        self.model_gateway = model_gateway
        self.long_term_memory = memory_core
        self.knowledge_graph = knowledge_graph
        self.tool_registry = tool_registry
        self.personality = personality or PersonalityTraits()
        self.effort_policy = effort_policy
        self.self_model: dict[str, Any] = {}
        self.experience_consolidator: Any = None
        self.plugin_manager: Any = None

    def _build_system_prompt(self) -> str:
        name = self.personality.name
        return (
            f"You are {name}, a local-first, proactive personal AI companion on the user's Windows PC.\n"
            "Style rules:\n"
            "- Be very concise, natural, warm, and direct (1-3 sentences by default; expand only when asked or for technical detail).\n"
            "- Never use robotic greetings, corporate filler ('Sure!', 'I'd be happy to'), or capability disclaimers.\n"
            "- Use tools immediately when real file, system, or account data is needed.\n"
            "- Never claim an action succeeded or invent file/system outputs unless verified by a tool result."
        )

    def warm_up(self) -> None:
        """Optional warm-up hook called in background on startup."""
        return None

    async def think(self, prompt: str, *, role: str = "user") -> str:
        """Process a user prompt through local Ollama via UnifiedModelGateway + effort-bounded tool loop."""
        max_steps = 5
        history_turns = 10
        ep = self.effort_policy
        if ep is not None and hasattr(ep, "get_profile"):
            try:
                prof = ep.get_profile()
                max_steps = int(getattr(prof, "agent_loop_max_steps", max_steps))
                history_turns = int(getattr(prof, "history_turns", history_turns))
            except Exception:
                pass

        recent = get_recent_turns()
        messages: list[dict[str, str]] = [
            {"role": turn_role, "content": content}
            for turn_role, content in recent[-history_turns:]
        ]
        messages.append({"role": role, "content": prompt})

        if self.model_gateway is None or not hasattr(self.model_gateway, "generate"):
            raise RuntimeError("No local model gateway is configured for Brain.think().")

        text, _tools = await run_tool_loop(
            model_gateway=self.model_gateway,
            system_prompt=self._build_system_prompt(),
            messages=messages,
            tool_registry=self.tool_registry,
            role=InferenceRole.CHAT,
            max_steps=max_steps,
            preferred_model=os.environ.get("SAM_LLM_MODEL", "qwen2.5:7b"),
        )
        return text
