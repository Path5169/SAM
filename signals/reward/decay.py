"""Reward Decay Engine.

Reduces the influence of past reinforcement over time so SAM keeps
adapting to a changing environment instead of being permanently anchored
to old behavior. Operates purely on (value, elapsed time, category) and
holds no reward history of its own.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Mapping


@dataclass(frozen=True, slots=True)
class DecayPolicy:
    half_life: timedelta
    floor: float = 0.0  # minimum residual fraction of the original value

    def __post_init__(self) -> None:
        if self.half_life <= timedelta(0):
            raise ValueError("half_life must be positive")
        if not 0.0 <= self.floor < 1.0:
            raise ValueError("floor must be in [0.0, 1.0)")


DEFAULT_POLICY = DecayPolicy(half_life=timedelta(days=14))


class RewardDecayEngine:
    """Applies exponential decay, with optional per-category overrides."""

    def __init__(
        self,
        default_policy: DecayPolicy = DEFAULT_POLICY,
        category_policies: Mapping[str, DecayPolicy] | None = None,
    ) -> None:
        self._default_policy = default_policy
        self._category_policies: dict[str, DecayPolicy] = dict(category_policies or {})

    def policy_for(self, category_key: str) -> DecayPolicy:
        return self._category_policies.get(category_key, self._default_policy)

    def set_policy(self, category_key: str, policy: DecayPolicy) -> None:
        self._category_policies[category_key] = policy

    def decay(self, value: float, elapsed: timedelta, category_key: str) -> float:
        if elapsed <= timedelta(0):
            return value
        policy = self.policy_for(category_key)
        half_lives = elapsed / policy.half_life
        decayed = value * (0.5 ** half_lives)
        floor_value = value * policy.floor
        return max(decayed, floor_value)
