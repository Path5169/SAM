"""Adapter: RewardCore (signals/reward) plus the default builder."""
from __future__ import annotations

from component_registry.metadata.identity import ComponentCategory

from ._base import BaseComponentAdapter


def build_default_reward_core():
    """RewardCore with default engines and durable JSON repository.

    Brain and EventBus do not exist yet at tier 0, so their links are attached
    afterwards by ``compose_links_extra._compose_extra_links``.
    """
    from config.app_paths import data_root
    from signals.reward import (
        InMemoryRewardRepository, JSONFileRewardRepository, ReinforcementTracker,
        RewardAssessmentEngine, RewardCore, RewardDecayEngine, RewardGenerator,
    )
    assessment = RewardAssessmentEngine()
    decay = RewardDecayEngine()
    try:
        repo = JSONFileRewardRepository(data_root() / "reward")
    except Exception:
        repo = InMemoryRewardRepository()
    return RewardCore(
        RewardGenerator(assessment), ReinforcementTracker(decay), decay, repo,
    )


class RewardAdapter(BaseComponentAdapter):
    CATEGORY = ComponentCategory.REGULATORY
    SUMMARY = "Outcome-driven reward signals with reinforcement and decay."
    CAPABILITIES = ("outcome_processing", "reinforcement", "awareness_notifications")
    INIT_HOOKS = ("initialize",)
    ACTIVATE_HOOKS = ("activate",)
    SLEEP_HOOKS = ("suspend",)
    RECOVER_HOOKS = ("resume",)
    SHUTDOWN_HOOKS = ("shutdown",)

    def probe(self):
        return self.state_report(getattr(self.instance, "state", None))
