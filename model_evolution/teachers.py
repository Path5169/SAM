"""Provider-neutral teacher collection with explicit provenance and disagreement.

Teacher implementations are adapters: this module never assumes an external
provider exists, and a failed teacher is recorded rather than silently treated
as an answer.
"""
from __future__ import annotations

import asyncio
import hashlib
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass(frozen=True)
class TeacherProfile:
    id: str
    capabilities: frozenset[str]
    provider: str = "local"
    model_id: str = "unknown"
    supports_structured_output: bool = False


@dataclass(frozen=True)
class TeacherResponse:
    teacher_id: str
    answer: str
    structured: dict[str, Any] | None = None
    usage: dict[str, float] = field(default_factory=dict)
    request_id: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def answer_hash(self) -> str:
        return hashlib.sha256(self.answer.encode("utf-8")).hexdigest()


class Teacher(ABC):
    @property
    @abstractmethod
    def profile(self) -> TeacherProfile: ...

    @abstractmethod
    async def generate(self, prompt: str, *, structured_schema: dict[str, Any] | None = None) -> TeacherResponse: ...


@dataclass(frozen=True)
class CollectedResponse:
    response: TeacherResponse | None
    error: str | None = None


@dataclass(frozen=True)
class CollectionResult:
    prompt_hash: str
    responses: tuple[CollectedResponse, ...]
    disagreement: float
    quality_score: float


class TeacherRegistry:
    def __init__(self) -> None:
        self._teachers: dict[str, Teacher] = {}

    def register(self, teacher: Teacher) -> None:
        teacher_id = teacher.profile.id
        if not teacher_id:
            raise ValueError("Teacher profile requires an id.")
        if teacher_id in self._teachers:
            raise ValueError(f"Teacher already registered: {teacher_id}")
        self._teachers[teacher_id] = teacher

    def available(self, capability: str | None = None) -> list[Teacher]:
        return [t for t in self._teachers.values() if capability is None or capability in t.profile.capabilities]


class ResponseCollector:
    def __init__(self, registry: TeacherRegistry, *, timeout_seconds: float = 30.0) -> None:
        self.registry = registry
        self.timeout_seconds = timeout_seconds

    async def collect(self, prompt: str, *, capability: str, structured_schema: dict[str, Any] | None = None) -> CollectionResult:
        teachers = self.registry.available(capability)
        if not teachers:
            raise ValueError(f"No available teacher supports '{capability}'.")

        async def one(teacher: Teacher) -> CollectedResponse:
            try:
                response = await asyncio.wait_for(teacher.generate(prompt, structured_schema=structured_schema), self.timeout_seconds)
                if response.teacher_id != teacher.profile.id or not response.answer.strip():
                    raise ValueError("Teacher returned an invalid response.")
                return CollectedResponse(response=response)
            except Exception as exc:  # Provider failure is data, never a fabricated answer.
                return CollectedResponse(response=None, error=f"{type(exc).__name__}: {exc}")

        collected = tuple(await asyncio.gather(*(one(teacher) for teacher in teachers)))
        good = [row.response for row in collected if row.response]
        disagreement = self._disagreement([row.answer for row in good])
        # Availability and agreement are measurable signals, not a claim of truth.
        quality = round((len(good) / len(collected)) * (1.0 - disagreement), 4)
        return CollectionResult(
            prompt_hash=hashlib.sha256(prompt.encode("utf-8")).hexdigest(), responses=collected,
            disagreement=disagreement, quality_score=quality,
        )

    @staticmethod
    def _disagreement(answers: list[str]) -> float:
        if len(answers) < 2:
            return 0.0
        def tokens(value: str) -> set[str]:
            return set(re.findall(r"\w+", value.lower()))
        similarities = []
        for index, answer in enumerate(answers):
            for other in answers[index + 1:]:
                left, right = tokens(answer), tokens(other)
                similarities.append(len(left & right) / len(left | right) if left | right else 1.0)
        return round(1.0 - (sum(similarities) / len(similarities)), 4)
