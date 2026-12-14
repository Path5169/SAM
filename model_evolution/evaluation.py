"""Reproducible, objective evaluation and regression gates for model candidates."""
from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable


@dataclass(frozen=True)
class BenchmarkCase:
    id: str
    dimension: str
    prompt: str
    required_terms: tuple[str, ...]


@dataclass(frozen=True)
class CaseResult:
    id: str
    dimension: str
    passed: bool
    latency_ms: float


@dataclass(frozen=True)
class EvaluationReport:
    benchmark_hash: str
    model_id: str
    temperature: float
    cases: tuple[CaseResult, ...]
    overall_pass_rate: float
    by_dimension: dict[str, float]
    mean_latency_ms: float

    def to_dict(self) -> dict:
        return asdict(self)


class Benchmark:
    def __init__(self, cases: list[BenchmarkCase]) -> None:
        if not cases or len({case.id for case in cases}) != len(cases):
            raise ValueError("Benchmark requires one or more uniquely identified cases.")
        self.cases = tuple(cases)

    @classmethod
    def from_jsonl(cls, path: Path | str) -> "Benchmark":
        cases = []
        for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip(): continue
            raw = json.loads(line)
            messages = raw.get("messages", [])
            prompt = next((message["content"] for message in messages if message.get("role") == "user"), "")
            answer = next((message["content"] for message in reversed(messages) if message.get("role") == "assistant"), "")
            terms = tuple(raw.get("required_terms") or cls._terms(answer))
            if not raw.get("dimension") or not prompt or not terms:
                raise ValueError(f"Invalid benchmark case at line {line_no}; use dimension, user prompt, and required_terms.")
            cases.append(BenchmarkCase(raw.get("id", f"line-{line_no}"), raw["dimension"], prompt, terms))
        return cls(cases)

    @staticmethod
    def _terms(answer: str) -> tuple[str, ...]:
        # Existing natural-language suites become deterministic only after terms are
        # reviewed into the source JSONL. This fallback keeps import support strict.
        return tuple(token.lower() for token in answer.split() if len(token) > 5)[:3]

    def digest(self) -> str:
        payload = json.dumps([asdict(case) for case in self.cases], sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()


class DeterministicEvaluator:
    """Runs a fixed benchmark at temperature 0 with explicit assertions."""
    def run(self, benchmark: Benchmark, model_id: str, generate: Callable[[str, float], str]) -> EvaluationReport:
        results: list[CaseResult] = []
        for case in benchmark.cases:
            started = time.perf_counter()
            output = generate(case.prompt, 0.0)
            latency = (time.perf_counter() - started) * 1000
            normalized = output.lower()
            results.append(CaseResult(case.id, case.dimension, all(term.lower() in normalized for term in case.required_terms), round(latency, 3)))
        by_dimension: dict[str, list[bool]] = defaultdict(list)
        for result in results: by_dimension[result.dimension].append(result.passed)
        rates = {key: round(sum(values) / len(values), 4) for key, values in by_dimension.items()}
        return EvaluationReport(
            benchmark.digest(), model_id, 0.0, tuple(results), round(sum(r.passed for r in results) / len(results), 4),
            rates, round(sum(r.latency_ms for r in results) / len(results), 3),
        )


@dataclass(frozen=True)
class RegressionGate:
    minimum_overall_delta: float = 0.0
    maximum_dimension_regression: float = 0.0
    maximum_latency_multiplier: float = 1.25

    def compare(self, baseline: EvaluationReport, candidate: EvaluationReport) -> tuple[bool, dict]:
        if baseline.benchmark_hash != candidate.benchmark_hash:
            raise ValueError("Cannot compare reports from different benchmark versions.")
        deltas = {dimension: round(candidate.by_dimension.get(dimension, 0.0) - score, 4) for dimension, score in baseline.by_dimension.items()}
        overall_delta = round(candidate.overall_pass_rate - baseline.overall_pass_rate, 4)
        latency_multiplier = candidate.mean_latency_ms / max(baseline.mean_latency_ms, 0.001)
        passed = (overall_delta >= self.minimum_overall_delta and
                  all(delta >= -self.maximum_dimension_regression for delta in deltas.values()) and
                  latency_multiplier <= self.maximum_latency_multiplier)
        return passed, {"overall_delta": overall_delta, "dimension_deltas": deltas,
                        "latency_multiplier": round(latency_multiplier, 4), "gate_passed": passed}

    @staticmethod
    def write_report(report: EvaluationReport, path: Path | str) -> None:
        Path(path).write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
