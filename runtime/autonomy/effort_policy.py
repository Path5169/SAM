"""Persistent Effort Level policy for SAM reasoning, tool, and verification depth.

Operates independently of Proactivity Level: high effort does not grant
additional autonomy, and high proactivity does not force heavy compute.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from autonomy.task_engine.models import ExecutionBudget
from config.app_paths import data_root

logger = logging.getLogger("sam.runtime.effort")


@dataclass(frozen=True)
class EffortProfile:
    level: int
    label: str
    description: str
    max_steps: int
    max_tool_calls: int
    timeout_seconds: float
    agent_loop_max_steps: int
    history_turns: int
    verification_depth: str
    prefer_fast_model: bool = False

    def to_budget(self) -> ExecutionBudget:
        return ExecutionBudget(
            max_steps=self.max_steps,
            timeout_seconds=self.timeout_seconds,
            retry_limit=2 if self.level <= 2 else 3,
            max_tool_calls=self.max_tool_calls,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


EFFORT_PROFILES: dict[int, EffortProfile] = {
    1: EffortProfile(
        level=1,
        label="Quick",
        description="Minimal reasoning and fast responses for simple requests.",
        max_steps=6,
        max_tool_calls=10,
        timeout_seconds=60.0,
        agent_loop_max_steps=4,
        history_turns=6,
        verification_depth="basic",
        prefer_fast_model=True,
    ),
    2: EffortProfile(
        level=2,
        label="Balanced",
        description="Appropriate reasoning, tool budget, and verification for ordinary tasks.",
        max_steps=15,
        max_tool_calls=25,
        timeout_seconds=180.0,
        agent_loop_max_steps=8,
        history_turns=12,
        verification_depth="standard",
        prefer_fast_model=False,
    ),
    3: EffortProfile(
        level=3,
        label="Thorough",
        description="More context gathering, multi-step planning, and verification.",
        max_steps=25,
        max_tool_calls=50,
        timeout_seconds=300.0,
        agent_loop_max_steps=12,
        history_turns=20,
        verification_depth="thorough",
        prefer_fast_model=False,
    ),
    4: EffortProfile(
        level=4,
        label="Deep",
        description="Detailed investigation, deeper reasoning budgets, and stronger validation.",
        max_steps=35,
        max_tool_calls=75,
        timeout_seconds=450.0,
        agent_loop_max_steps=16,
        history_turns=30,
        verification_depth="deep",
        prefer_fast_model=False,
    ),
    5: EffortProfile(
        level=5,
        label="Maximum",
        description="Most comprehensive reasoning, research, verification, and execution budget.",
        max_steps=50,
        max_tool_calls=100,
        timeout_seconds=600.0,
        agent_loop_max_steps=20,
        history_turns=40,
        verification_depth="exhaustive",
        prefer_fast_model=False,
    ),
}


class EffortPolicyManager:
    """Manages and persists SAM's user-adjustable Effort Level (1..5)."""

    def __init__(self, state_path: Path | None = None, default_level: int = 2) -> None:
        base = data_root() / "data"
        base.mkdir(parents=True, exist_ok=True)
        self._state_path = state_path or (base / "effort_state.json")
        self._level = max(1, min(5, int(default_level)))
        self._load()

    @property
    def level(self) -> int:
        return self._level

    def get_profile(self) -> EffortProfile:
        return EFFORT_PROFILES[self._level]

    def set_effort_level(self, level: int) -> EffortProfile:
        clamped = max(1, min(5, int(level)))
        self._level = clamped
        self._save()
        return self.get_profile()

    def execution_budget(self) -> ExecutionBudget:
        return self.get_profile().to_budget()

    def _load(self) -> None:
        if not self._state_path.exists():
            return
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("effort_level"), int):
                self._level = max(1, min(5, raw["effort_level"]))
        except Exception as exc:
            logger.debug("Could not load effort state: %r", exc)

    def _save(self) -> None:
        try:
            payload = {
                "effort_level": self._level,
                "updated_at": time.time(),
            }
            tmp = self._state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp.replace(self._state_path)
        except Exception as exc:
            logger.debug("Could not save effort state: %r", exc)
