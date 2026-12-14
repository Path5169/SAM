# Idea Processor
"""Process free‑form user utterances into executable plans.

The processor is instantiated with the runtime ``context`` which already
contains:
* ``context.planner`` – the existing SAM planner capable of generating a
  JSON‑structured plan from a prompt.
* ``context.background_work`` – the background work manager that can execute
  shell commands or internal SAM actions.
* ``context.guardrail`` – object exposing ``policy_level`` (strict|balanced|open).

The public API is ``await IdeaProcessor.process(user_text)`` which:
1. Constructs a short meta‑prompt for the planner.
2. Calls ``await context.planner.generate_plan(prompt)``.
3. Parses the JSON list of tasks.
4. For each task, if ``requires_approval`` is true and the guardrail is not
   ``open``, the task is queued for user approval; otherwise it is handed to
   ``background_work`` immediately.
5. Publishes a concise notice via ``AmbientJarvis`` and the UI.
"""

from __future__ import annotations

import json
import logging
from typing import Any, List, Dict

logger = logging.getLogger(__name__)


class IdeaProcessor:
    def __init__(self, context: Any) -> None:
        self.context = context
        self.router = context.router
        self.guardrail = getattr(context, "guardrail", None)
        # AmbientJarvis may be None during early bootstrap – guard against it.
        self.ambient = getattr(context, "ambient_jarvis", None)

    async def _publish(self, title: str, message: str, speak: bool = True) -> None:
        if self.ambient:
            await self.ambient.notify_and_speak(message, title=title, speak=speak)
        else:
            # Fallback: simple router notice
            from ..models.events import RuntimeEvent, RuntimeEventKind
            await self.router.publish(
                RuntimeEvent(
                    kind=RuntimeEventKind.NOTICE,
                    payload={"title": title, "summary": message},
                )
            )

    async def process(self, user_text: str) -> None:
        """Turn *user_text* into a concrete plan and launch it.

        Raises ``RuntimeError`` if the planner fails or returns malformed data.
        """
        logger.info("IdeaProcessor received free‑form request: %s", user_text)

        # 1️⃣ Build a short prompt for the planner.
        planner_prompt = (
            "You are a planning assistant. Convert the following user idea into a JSON "
            "list of concrete tasks. Each task must contain the fields:\n"
            "  - `description`: short English description\n"
            "  - `command`: exact shell command or internal SAM command to run\n"
            "  - `requires_approval`: true/false – set true for any potentially "
            "destructive operation unless the guardrail level is `open`.\n"
            f"User idea: {user_text}\n"
        )

        # 2️⃣ Ask the planner.
        try:
            # The existing planner is accessed through the runtime context.
            plan_json = await self.context.planner.generate_plan(planner_prompt)
        except Exception as exc:
            await self._publish("IdeaProcessor error", f"Planner failed: {exc}")
            raise

        # 3️⃣ Parse the JSON – the planner should return a JSON string.
        try:
            tasks: List[Dict[str, Any]] = json.loads(plan_json)
        except Exception as exc:
            await self._publish(
                "IdeaProcessor error",
                f"Failed to parse planner output as JSON: {exc}\nOutput was: {plan_json}",
            )
            raise RuntimeError("Invalid planner output")

        if not isinstance(tasks, list):
            raise RuntimeError("Planner did not return a list of tasks")

        # 4️⃣ Iterate and enqueue.
        for idx, task in enumerate(tasks, start=1):
            description = task.get("description") or "(no description)"
            command = task.get("command")
            requires_approval = bool(task.get("requires_approval", False))

            if not command:
                logger.warning("Task %d missing command – skipping", idx)
                continue

            # Guardrail check
            if requires_approval and getattr(self.guardrail, "policy_level", "balanced") != "open":
                # Queue for user approval via the chat runtime.
                await self._publish(
                    "IdeaProcessor approval needed",
                    f"Task {idx}: {description}\nCommand: `{command}`\nPlease approve (yes/confirm) to proceed.",
                )
                # The actual approval handling is done elsewhere – we just pause.
                continue

            # Direct execution via background work.
            await self.context.background_work.schedule_task(command, description=description)
            await self._publish(
                "IdeaProcessor launched",
                f"Task {idx} started: {description}\nCommand: `{command}`",
                speak=False,
            )

        await self._publish("IdeaProcessor", "All tasks processed.")
