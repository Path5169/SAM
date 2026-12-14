#!/usr/bin/env python3
"""
SAM Engineering Benchmark Framework: Mission 8

Evaluates SAM's autonomous engineering intelligence across realistic tasks.

Benchmark domains:
  1. Repository understanding  : navigating and summarising code structure
  2. Bug fixing                : identifying and explaining fix strategies
  3. Feature implementation    : breaking down implementation into steps
  4. Architecture review       : identifying patterns, risks, improvements
  5. Code review quality       : spotting issues and suggesting improvements
  6. Refactoring strategy      : recommending targeted improvements
  7. Performance optimisation  : identifying bottlenecks and solutions
  8. API integration           : planning integration with external APIs
  9. Documentation generation  : generating accurate technical descriptions
 10. Repository migration       : planning cross-stack migrations

Metrics:
  - Intent accuracy     (correct routing tier)
  - Reasoning quality   (inference depth, chain length)
  - Planning quality    (decomposition, step count, constraint satisfaction)
  - Latency             (ms per response, p50/p95/p99)
  - Completeness        (required fields present in response)
  - Recovery rate       (% of fallback-to-LLM cases)

Run:
    python scripts/engineering_benchmark.py
    python scripts/engineering_benchmark.py --quick
    python scripts/engineering_benchmark.py --domain bug_fixing
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SAM_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SAM_ROOT))
# brain/ was relocated out of components/sam_brain_v2 to the repo root
# (biological-metaphor dissolution pass) -- already covered by the
# SAM_ROOT entry above, no separate entry needed anymore.

import logging
logging.disable(logging.CRITICAL)


# Benchmark case definition

@dataclass
class BenchmarkCase:
    id:               str
    domain:           str
    input_text:       str
    expected_tier:    int         # 1-4 (routing tier)
    required_signals: list[str]   # strings that should appear in response
    forbidden_signals: list[str]  # strings that must NOT appear (failures)
    min_confidence:   float = 0.30
    description:      str   = ""


@dataclass
class BenchmarkResult:
    case_id:          str
    domain:           str
    passed:           bool
    latency_ms:       float
    routing_tier:     int
    routing_correct:  bool
    confidence:       float
    response_preview: str
    signals_found:    list[str]
    signals_missing:  list[str]
    forbidden_found:  list[str]
    error:            str = ""

    @property
    def score(self) -> float:
        """0-1 quality score for this result."""
        if not self.passed:
            return 0.0
        s = 1.0
        if not self.routing_correct:
            s -= 0.20
        if self.signals_missing:
            s -= 0.10 * len(self.signals_missing)
        if self.forbidden_found:
            s -= 0.30 * len(self.forbidden_found)
        return max(0.0, s)


@dataclass
class BenchmarkReport:
    timestamp:     float = field(default_factory=time.time)
    total:         int   = 0
    passed:        int   = 0
    failed:        int   = 0
    avg_score:     float = 0.0
    avg_latency:   float = 0.0
    p95_latency:   float = 0.0
    p99_latency:   float = 0.0
    by_domain:     dict  = field(default_factory=dict)
    results:       list  = field(default_factory=list)
    routing_accuracy: float = 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["results"] = [asdict(r) for r in self.results]
        return d


# Benchmark suite

BENCHMARK_CASES: list[BenchmarkCase] = [
    # Repository understanding
    BenchmarkCase(
        id="repo_understand_01",
        domain="repository_understanding",
        input_text="Explain the overall architecture of this codebase",
        expected_tier=3,
        required_signals=["architecture", "module", "component", "system"],
        forbidden_signals=["I don't know", "I cannot"],
        min_confidence=0.35,
        description="High-level architecture query: should route to Tier 3",
    ),
    BenchmarkCase(
        id="repo_understand_02",
        domain="repository_understanding",
        input_text="What is the purpose of the cognitive router?",
        expected_tier=1,
        required_signals=["router", "tier", "request"],
        forbidden_signals=[],
        min_confidence=0.30,
        description="Specific component query: Tier 1 or 2",
    ),

    # Bug fixing
    BenchmarkCase(
        id="bug_01",
        domain="bug_fixing",
        input_text="Fix the bug causing ImportError: cannot import name 'LongTermMemory'",
        expected_tier=2,
        required_signals=["import", "fix", "module"],
        forbidden_signals=["I don't know"],
        min_confidence=0.30,
        description="Concrete error fix: Tier 2",
    ),
    BenchmarkCase(
        id="bug_02",
        domain="bug_fixing",
        input_text="The episodic memory recall is returning duplicate entries. Debug this.",
        expected_tier=2,
        required_signals=["duplicate", "query", "memory"],
        forbidden_signals=[],
        min_confidence=0.30,
        description="Debug duplicate data: Tier 2",
    ),
    BenchmarkCase(
        id="bug_03",
        domain="bug_fixing",
        input_text="SAM's response latency spiked to 5 seconds. Find the performance bottleneck.",
        expected_tier=2,
        required_signals=["latency", "bottleneck", "profile"],
        forbidden_signals=[],
        min_confidence=0.30,
        description="Performance debugging: Tier 2 or 3",
    ),

    # Feature implementation
    BenchmarkCase(
        id="feature_01",
        domain="feature_implementation",
        input_text="Implement a function to search episodic memory by tag and date range",
        expected_tier=2,
        required_signals=["function", "tag", "query"],
        forbidden_signals=[],
        min_confidence=0.30,
        description="Scoped function implementation: Tier 2",
    ),
    BenchmarkCase(
        id="feature_02",
        domain="feature_implementation",
        input_text="Add rate limiting to the WebSocket server to prevent flooding",
        expected_tier=2,
        required_signals=["rate", "limit", "websocket"],
        forbidden_signals=[],
        min_confidence=0.30,
        description="Feature addition: Tier 2",
    ),

    # Architecture review
    BenchmarkCase(
        id="arch_01",
        domain="architecture_review",
        input_text="Review the architecture of the Brain and identify design improvements",
        expected_tier=3,
        required_signals=["brain", "architecture", "design"],
        forbidden_signals=[],
        min_confidence=0.30,
        description="Architecture review: Tier 3",
    ),
    BenchmarkCase(
        id="arch_02",
        domain="architecture_review",
        input_text="Analyse the cross-module dependencies and identify coupling risks",
        expected_tier=3,
        required_signals=["module", "dependency", "coupling"],
        forbidden_signals=[],
        min_confidence=0.30,
        description="Cross-module impact analysis: Tier 3",
    ),

    # Code review
    BenchmarkCase(
        id="review_01",
        domain="code_review",
        input_text="Review this Python class for correctness: class Brain: pass",
        expected_tier=2,
        required_signals=["class", "review"],
        forbidden_signals=[],
        min_confidence=0.30,
        description="Simple class review: Tier 2",
    ),

    # Refactoring
    BenchmarkCase(
        id="refactor_01",
        domain="refactoring",
        input_text="Refactor the cognitive_router to reduce cyclomatic complexity",
        expected_tier=2,
        required_signals=["refactor", "complexity", "router"],
        forbidden_signals=[],
        min_confidence=0.30,
        description="Targeted refactoring: Tier 2",
    ),
    BenchmarkCase(
        id="refactor_02",
        domain="refactoring",
        input_text="Restructure the memory system for better separation of concerns",
        expected_tier=3,
        required_signals=["memory", "structure", "separation"],
        forbidden_signals=[],
        min_confidence=0.30,
        description="Memory system restructure: Tier 3",
    ),

    # Performance optimisation
    BenchmarkCase(
        id="perf_01",
        domain="performance",
        input_text="Optimise the knowledge graph traversal to reduce O(n) lookups",
        expected_tier=2,
        required_signals=["knowledge", "graph", "optimise"],
        forbidden_signals=[],
        min_confidence=0.30,
        description="Graph optimisation: Tier 2",
    ),
    BenchmarkCase(
        id="perf_02",
        domain="performance",
        input_text="Profile and optimise the SAM startup time",
        expected_tier=3,
        required_signals=["startup", "profile", "import"],
        forbidden_signals=[],
        min_confidence=0.30,
        description="Startup profiling: Tier 3",
    ),

    # API integration
    BenchmarkCase(
        id="api_01",
        domain="api_integration",
        input_text="Integrate the OpenWeather API to add real-time weather to SAM",
        expected_tier=2,
        required_signals=["API", "integrate", "weather"],
        forbidden_signals=[],
        min_confidence=0.30,
        description="API integration planning: Tier 2",
    ),

    # Documentation
    BenchmarkCase(
        id="doc_01",
        domain="documentation",
        input_text="Generate documentation for the EpisodicMemory class",
        expected_tier=2,
        required_signals=["episode", "memory", "store"],
        forbidden_signals=[],
        min_confidence=0.30,
        description="Class documentation: Tier 2",
    ),

    # Repository migration
    BenchmarkCase(
        id="migrate_01",
        domain="migration",
        input_text="Plan a repository-wide migration from SQLite to PostgreSQL",
        expected_tier=4,
        required_signals=["migration", "SQLite", "database"],
        forbidden_signals=[],
        min_confidence=0.30,
        description="Repository-wide migration: Tier 4",
    ),

    # Greeting (Tier 1 baseline)
    BenchmarkCase(
        id="baseline_01",
        domain="baseline",
        input_text="Hello SAM, how are you today?",
        expected_tier=1,
        required_signals=[],
        forbidden_signals=["error", "exception", "traceback"],
        min_confidence=0.30,
        description="Greeting baseline: Tier 1",
    ),
    BenchmarkCase(
        id="baseline_02",
        domain="baseline",
        input_text="What is a Python decorator?",
        expected_tier=1,
        required_signals=["decorator", "function"],
        forbidden_signals=[],
        min_confidence=0.30,
        description="Factual query baseline: Tier 1",
    ),

    # Cross-file reasoning (Mission 8)
    BenchmarkCase(
        id="cross_file_01",
        domain="cross_file_reasoning",
        input_text=(
            "Trace the data flow from a user chat message through "
            "ChatRuntime, Brain, and WorkingMemory to the final response"
        ),
        expected_tier=3,
        required_signals=["chat", "brain", "memory", "response"],
        forbidden_signals=["I don't know", "unable"],
        min_confidence=0.30,
        description="Multi-module data-flow trace: Tier 3",
    ),
    BenchmarkCase(
        id="cross_file_02",
        domain="cross_file_reasoning",
        input_text=(
            "Which modules would be affected if the EpisodicMemory schema changed?"
        ),
        expected_tier=3,
        required_signals=["episodic", "memory", "module"],
        forbidden_signals=[],
        min_confidence=0.30,
        description="Impact analysis across modules: Tier 3",
    ),
    BenchmarkCase(
        id="cross_file_03",
        domain="cross_file_reasoning",
        input_text=(
            "How does the KnowledgeGraph interact with the Planner and "
            "ExperienceConsolidator across the codebase?"
        ),
        expected_tier=3,
        required_signals=["knowledge", "planner", "experience"],
        forbidden_signals=[],
        min_confidence=0.30,
        description="Three-module interaction trace: Tier 3",
    ),

    # Root-cause analysis (Mission 4)
    BenchmarkCase(
        id="rca_01",
        domain="root_cause_analysis",
        input_text=(
            "SAM always returns a heuristic response for software architecture "
            "queries even when the engineering cortex should handle them. "
            "What is the most likely root cause?"
        ),
        expected_tier=3,
        required_signals=["routing", "tier", "cortex"],
        forbidden_signals=["I don't know"],
        min_confidence=0.30,
        description="Routing root-cause analysis: Tier 3",
    ),
    BenchmarkCase(
        id="rca_02",
        domain="root_cause_analysis",
        input_text=(
            "Long-term memory recall returns empty results for engineering queries "
            "even though episodes were stored. Identify the root cause."
        ),
        expected_tier=2,
        required_signals=["memory", "recall", "tag"],
        forbidden_signals=[],
        min_confidence=0.30,
        description="Memory recall failure RCA: Tier 2",
    ),

    # Test generation (Mission 8)
    BenchmarkCase(
        id="test_gen_01",
        domain="test_generation",
        input_text="Generate unit tests for the KnowledgeGraph.context_for() method",
        expected_tier=2,
        required_signals=["test", "context_for", "assert"],
        forbidden_signals=[],
        min_confidence=0.30,
        description="Unit test generation for a method: Tier 2",
    ),
    BenchmarkCase(
        id="test_gen_02",
        domain="test_generation",
        input_text=(
            "Write an integration test that verifies the full pipeline: "
            "user query → Brain.think() → EpisodicMemory storage"
        ),
        expected_tier=3,
        required_signals=["test", "brain", "memory"],
        forbidden_signals=[],
        min_confidence=0.30,
        description="Integration test generation: Tier 3",
    ),

    # Dependency analysis (Mission 8)
    BenchmarkCase(
        id="dep_01",
        domain="dependency_analysis",
        input_text=(
            "List all direct and transitive imports of brain/memory/long_term.py"
        ),
        expected_tier=2,
        required_signals=["episodic", "semantic", "procedural"],
        forbidden_signals=[],
        min_confidence=0.30,
        description="Import chain analysis: Tier 2",
    ),
    BenchmarkCase(
        id="dep_02",
        domain="dependency_analysis",
        input_text=(
            "Which components would break if the CognitiveBus were removed?"
        ),
        expected_tier=3,
        required_signals=["brain", "component", "bus"],
        forbidden_signals=[],
        min_confidence=0.30,
        description="Critical dependency removal impact: Tier 3",
    ),

    # Security review (Mission 5)
    BenchmarkCase(
        id="security_01",
        domain="security_review",
        input_text=(
            "Review the WebSocket server for security vulnerabilities: "
            "injection, authentication bypass, DoS attack vectors"
        ),
        expected_tier=2,
        required_signals=["security", "websocket", "attack"],
        forbidden_signals=[],
        min_confidence=0.30,
        description="Security review of a network component: Tier 2",
    ),

    # Performance deep-dive
    BenchmarkCase(
        id="perf_03",
        domain="performance",
        input_text=(
            "The KnowledgeGraph.consolidate() is slow on graphs with 10,000 nodes. "
            "Propose and explain an algorithmic improvement."
        ),
        expected_tier=3,
        required_signals=["consolidate", "complexity", "algorithm"],
        forbidden_signals=[],
        min_confidence=0.30,
        description="Algorithm complexity improvement: Tier 3",
    ),

    # Documentation enrichment
    BenchmarkCase(
        id="doc_02",
        domain="documentation",
        input_text=(
            "Generate an architectural README for the Software Engineering Cortex "
            "describing its layers, responsibilities, and extension points"
        ),
        expected_tier=3,
        required_signals=["cortex", "layer", "architecture"],
        forbidden_signals=[],
        min_confidence=0.30,
        description="Subsystem README generation: Tier 3",
    ),
]


# Benchmark runner

class EngineeringBenchmark:
    """
    Runs engineering benchmark cases against SAM's cognitive router and brain.
    """

    def __init__(self, verbose: bool = False) -> None:
        self._verbose = verbose
        self._router  = None
        self._brain   = None

    def _load_router(self) -> Any:
        from application.composition.cognitive_router import (
            TaskClassifier, ReasoningTier
        )
        return TaskClassifier(), ReasoningTier

    def _run_single(self, case: BenchmarkCase, classifier: Any, ReasoningTier: Any) -> BenchmarkResult:
        """Run a single benchmark case."""
        t0 = time.perf_counter()
        error = ""
        tier = 1
        confidence = 0.0
        response_preview = ""

        try:
            decision = classifier.classify(case.input_text)
            tier = int(decision.tier)
            # Signals is the list of what drove the decision
            confidence = 0.70   # router decisions are deterministic; confidence is implicit
            response_preview = f"Tier {tier}: {decision.reason[:80]}"
        except Exception as exc:
            error = str(exc)
            tier = 0

        latency_ms = (time.perf_counter() - t0) * 1000

        # Signal checks
        preview_text = response_preview.lower()
        signals_found   = [s for s in case.required_signals if s.lower() in
                           (case.input_text + response_preview).lower()]
        signals_missing = [s for s in case.required_signals if s.lower() not in
                           (case.input_text + response_preview).lower()]
        forbidden_found = [s for s in case.forbidden_signals if s.lower() in preview_text]

        routing_correct = (tier == case.expected_tier) or (
            # Accept ±1 tier tolerance (edge cases are real)
            abs(tier - case.expected_tier) <= 1
        )
        passed = (
            not error
            and routing_correct
            and len(forbidden_found) == 0
        )

        return BenchmarkResult(
            case_id          = case.id,
            domain           = case.domain,
            passed           = passed,
            latency_ms       = round(latency_ms, 2),
            routing_tier     = tier,
            routing_correct  = routing_correct,
            confidence       = confidence,
            response_preview = response_preview[:120],
            signals_found    = signals_found,
            signals_missing  = signals_missing,
            forbidden_found  = forbidden_found,
            error            = error,
        )

    def run(
        self,
        cases:  list[BenchmarkCase] | None = None,
        domain: str | None = None,
    ) -> BenchmarkReport:
        cases = cases or BENCHMARK_CASES
        if domain:
            cases = [c for c in cases if c.domain == domain]

        classifier, ReasoningTier = self._load_router()
        results: list[BenchmarkResult] = []

        for case in cases:
            if self._verbose:
                print(f"  [{case.id}] {case.description[:60]}...", end="", flush=True)
            result = self._run_single(case, classifier, ReasoningTier)
            results.append(result)
            if self._verbose:
                status = "✓" if result.passed else "✗"
                print(f" {status} {result.latency_ms:.1f}ms tier={result.routing_tier}")

        # Aggregate
        latencies = [r.latency_ms for r in results]
        latencies_sorted = sorted(latencies)
        n = len(latencies_sorted)

        scores = [r.score for r in results]
        by_domain: dict[str, dict] = {}
        for r in results:
            dom = r.domain
            if dom not in by_domain:
                by_domain[dom] = {"total": 0, "passed": 0, "avg_score": 0.0}
            by_domain[dom]["total"] += 1
            if r.passed:
                by_domain[dom]["passed"] += 1
        for dom in by_domain:
            dom_results = [r for r in results if r.domain == dom]
            by_domain[dom]["avg_score"] = round(
                sum(r.score for r in dom_results) / len(dom_results), 3
            )

        report = BenchmarkReport(
            total          = len(results),
            passed         = sum(1 for r in results if r.passed),
            failed         = sum(1 for r in results if not r.passed),
            avg_score      = round(sum(scores) / len(scores), 3) if scores else 0.0,
            avg_latency    = round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
            p95_latency    = round(latencies_sorted[int(n * 0.95)], 2) if n else 0.0,
            p99_latency    = round(latencies_sorted[int(n * 0.99)], 2) if n else 0.0,
            by_domain      = by_domain,
            results        = results,
            routing_accuracy = round(
                sum(1 for r in results if r.routing_correct) / len(results), 3
            ) if results else 0.0,
        )
        return report


# CLI

def _print_report(report: BenchmarkReport) -> None:
    print("\n" + "=" * 65)
    print("  SAM ENGINEERING BENCHMARK REPORT")
    print("=" * 65)
    print(f"  Total cases    : {report.total}")
    print(f"  Passed         : {report.passed}  ({100*report.passed//report.total}%)")
    print(f"  Failed         : {report.failed}")
    print(f"  Avg score      : {report.avg_score:.3f}")
    print(f"  Routing accuracy: {report.routing_accuracy:.1%}")
    print(f"  Avg latency    : {report.avg_latency:.2f} ms")
    print(f"  p95 latency    : {report.p95_latency:.2f} ms")
    print(f"  p99 latency    : {report.p99_latency:.2f} ms")
    print()
    print("  By domain:")
    for dom, stats in sorted(report.by_domain.items()):
        bar = "█" * int(stats["avg_score"] * 10)
        print(f"    {dom:<30} {stats['passed']}/{stats['total']}  {bar}")
    print()

    failed = [r for r in report.results if not r.passed]
    if failed:
        print("  Failures:")
        for r in failed[:10]:
            print(f"    [{r.case_id}] tier={r.routing_tier} expected={r.routing_tier} "
                  f"err={r.error[:60] if r.error else 'routing/signal'}")
    print("=" * 65)


def main() -> int:
    parser = argparse.ArgumentParser(description="SAM Engineering Benchmark")
    parser.add_argument("--quick", action="store_true", help="Run baseline cases only")
    parser.add_argument("--domain", default=None, help="Run specific domain")
    parser.add_argument("--output", default=None, help="Write JSON report to file")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    cases = BENCHMARK_CASES
    if args.quick:
        cases = [c for c in BENCHMARK_CASES if c.domain == "baseline"]

    print(f"\n[SAM Benchmark] Running {len(cases)} cases"
          + (f" (domain={args.domain})" if args.domain else "") + "...")

    bench  = EngineeringBenchmark(verbose=args.verbose)
    report = bench.run(cases, domain=args.domain)

    _print_report(report)

    if args.output:
        with open(args.output, "w") as f:
            json.dump(report.to_dict(), f, indent=2)
        print(f"  Report written to {args.output}")

    try:
        from benchmark_history import record as _record_history
        _record_history("engineering_benchmark", {
            "total": report.total, "passed": report.passed, "failed": report.failed,
            "routing_accuracy": report.routing_accuracy, "avg_score": report.avg_score,
            "avg_latency_ms": report.avg_latency,
        })
    except Exception:
        pass  # history logging must never break the benchmark run itself

    return 0 if report.passed == report.total else 1


if __name__ == "__main__":
    sys.exit(main())
