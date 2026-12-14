"""Explicit conversion of approved curated examples into training formats."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

from .datasets import DatasetExample


@dataclass(frozen=True)
class SFTExample:
    messages: tuple[dict[str, str], ...]
    provenance: dict


@dataclass(frozen=True)
class PreferenceExample:
    prompt: str
    chosen: str
    rejected: str
    provenance: dict


def build_sft(examples: Iterable[DatasetExample], *, system_prompt: str) -> list[SFTExample]:
    if not system_prompt.strip(): raise ValueError("SFT system prompt is required.")
    return [SFTExample(({"role": "system", "content": system_prompt}, {"role": "user", "content": item.instruction}, {"role": "assistant", "content": item.answer}), item.provenance) for item in examples]


def build_preferences(examples: Iterable[DatasetExample]) -> list[PreferenceExample]:
    records = []
    for item in examples:
        if not item.preference_rejected or item.preference_rejected.strip() == item.answer.strip():
            raise ValueError("Each preference record needs a distinct rejected answer.")
        records.append(PreferenceExample(item.instruction, item.answer, item.preference_rejected, item.provenance))
    return records
