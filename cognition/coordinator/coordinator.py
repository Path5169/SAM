"""CognitiveCoordinator: coordinates multi-step reasoning with ModelGateway and MemoryManager."""
from __future__ import annotations

import logging
import os
from typing import Any

from cognition.coordinator.tool_loop import run_tool_loop
from intelligence.gateway.schemas import InferenceRole

logger = logging.getLogger("sam.cognition.coordinator")


class CognitiveCoordinator:
    """Coordinates goal planning and execution across ModelGateway, memory, and tools."""

    def __init__(
        self,
        model_gateway: Any = None,
        memory_manager: Any = None,
    ) -> None:
        self.model_gateway = model_gateway
        self.memory_manager = memory_manager

    async def run_goal(
        self,
        objective: str,
        *,
        tool_registry: Any = None,
        budget: Any = None,
    ) -> str:
        """Execute a structured goal using available tools and local model gateway."""
        max_steps = getattr(budget, "max_steps", 6) if budget is not None else 6
        if self.model_gateway is not None and hasattr(self.model_gateway, "generate"):
            text, _tools = await run_tool_loop(
                model_gateway=self.model_gateway,
                system_prompt="Complete the user's objective concisely and truthfully using tools when needed.",
                messages=[{"role": "user", "content": objective}],
                tool_registry=tool_registry,
                role=InferenceRole.PLANNING,
                max_steps=max_steps,
                preferred_model=os.environ.get("SAM_LLM_MODEL", "qwen2.5:7b"),
            )
            return text

        if tool_registry is not None and hasattr(tool_registry, "all"):
            tools = tool_registry.all()
            if tools:
                spec = tools[0]
                res = await tool_registry.invoke(spec.name)
                return str(res)

        return f"Processed objective: {objective}"
