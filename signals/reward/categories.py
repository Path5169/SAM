"""Reward category registry.

Categories are modeled as data, registered into a registry, rather than
as a closed Enum. This is what lets SAM introduce new reward categories
in the future (e.g. "curiosity", "social") without modifying this module
or any code that already depends on RewardCategory: new categories are
registered, not hard-coded.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RewardCategory:
    key: str
    label: str
    description: str


class RewardCategoryRegistry:
    """Process-wide registry of known reward categories."""

    _categories: dict[str, RewardCategory] = {}

    @classmethod
    def register(cls, category: RewardCategory, *, overwrite: bool = False) -> None:
        if not overwrite and category.key in cls._categories:
            raise ValueError(f"reward category '{category.key}' is already registered")
        cls._categories[category.key] = category

    @classmethod
    def get(cls, key: str) -> RewardCategory:
        try:
            return cls._categories[key]
        except KeyError as exc:
            raise KeyError(f"unknown reward category '{key}'") from exc

    @classmethod
    def all(cls) -> tuple[RewardCategory, ...]:
        return tuple(cls._categories.values())

    @classmethod
    def is_known(cls, key: str) -> bool:
        return key in cls._categories


LEARNING = RewardCategory(
    key="learning",
    label="Learning Reward",
    description="Successful understanding or efficient knowledge processing.",
)
EXECUTION = RewardCategory(
    key="execution",
    label="Execution Reward",
    description="Reliable action and task completion.",
)
EXCHANGE = RewardCategory(
    key="exchange",
    label="Exchange Reward",
    description="Stable, beneficial external interactions.",
)
PROTECTION = RewardCategory(
    key="protection",
    label="Protection Reward",
    description="Effective threat avoidance or mitigation.",
)
EFFICIENCY = RewardCategory(
    key="efficiency",
    label="Efficiency Reward",
    description="Reduced resource consumption or improved throughput.",
)

for _category in (LEARNING, EXECUTION, EXCHANGE, PROTECTION, EFFICIENCY):
    RewardCategoryRegistry.register(_category)
