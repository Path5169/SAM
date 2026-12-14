"""
SAM Phase Upgrades: Benchmark & Health Report

Runs micro-benchmarks for the new subsystems and produces a
machine-readable health report for the upgraded application.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

SAM_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SAM_ROOT))
# brain/ was relocated out of components/sam_brain_v2 to the repo root
# (biological-metaphor dissolution pass) -- already covered by the
# SAM_ROOT entry above, no separate entry needed anymore.


def bench(label: str, fn, n: int = 1000) -> dict:
    start = time.perf_counter()
    for _ in range(n):
        fn()
    elapsed = time.perf_counter() - start
    return {
        "label":    label,
        "runs":     n,
        "total_ms": round(elapsed * 1000, 2),
        "avg_us":   round(elapsed * 1_000_000 / n, 2),
    }


def run_benchmarks():
    results = []

    # ContextTracker
    from brain.conversation.context_tracker import ContextTracker
    ct = ContextTracker()
    ct.push_user_input("Tell me about Python async and the asyncio event loop")

    results.append(bench(
        "ContextTracker.push_user_input",
        lambda: ct.push_user_input("What about error handling in it?"),
        n=500,
    ))
    results.append(bench(
        "ContextTracker.resolve (with entities)",
        lambda: ct.resolve("How does it handle exceptions?"),
        n=2000,
    ))
    results.append(bench(
        "ContextTracker.enrich_query",
        lambda: ct.enrich_query("How does it work?"),
        n=2000,
    ))
    results.append(bench(
        "ContextTracker.detect_ambiguity",
        lambda: ct.detect_ambiguity("What about it?"),
        n=2000,
    ))

    # WorkingMemory
    from brain.memory.working import WorkingMemory
    wm = WorkingMemory()

    results.append(bench(
        "WorkingMemory.add_turn (with context tracking)",
        lambda: wm.add_turn("user", "Explain Python decorators"),
        n=1000,
    ))
    results.append(bench(
        "WorkingMemory.snapshot",
        lambda: wm.snapshot(),
        n=1000,
    ))

    # ResponseCache
    from runtime.core.response_cache import ResponseCache
    cache = ResponseCache()
    cache.store("bench_sess", "What is Python?", "Python is a high-level language.")

    results.append(bench(
        "ResponseCache.lookup (hit)",
        lambda: cache.lookup("bench_sess", "What is Python?"),
        n=5000,
    ))
    results.append(bench(
        "ResponseCache.lookup (miss)",
        lambda: cache.lookup("bench_sess", "What is the meaning of life?"),
        n=5000,
    ))
    results.append(bench(
        "ResponseCache.store",
        lambda: cache.store("bench_sess", f"Q{time.time()}?", "Answer."),
        n=1000,
    ))

    # ExperienceConsolidator
    from brain.learning.experience_consolidator import ExperienceConsolidator
    ec = ExperienceConsolidator()
    ec.PERSIST_PATH = Path("/tmp/bench_experiences.jsonl")

    results.append(bench(
        "ExperienceConsolidator.classify_domain",
        lambda: ec._classify_domain("How do I fix this Python bug?"),
        n=2000,
    ))
    results.append(bench(
        "ExperienceConsolidator.assess_quality",
        lambda: ec._assess_quality(
            "What is Python?",
            "Python is specifically known for readability. For example, "
            "it uses indentation. Because of this, code is clean.",
            "intelligence",
        ),
        n=2000,
    ))

    # PerformanceMonitor
    from runtime.diagnostics.performance_monitor import PerformanceMonitor, RollingLatency
    monitor = PerformanceMonitor()

    results.append(bench(
        "PerformanceMonitor.record_latency",
        lambda: monitor.record_latency("brain.think", 150.0),
        n=5000,
    ))
    results.append(bench(
        "PerformanceMonitor.snapshot",
        lambda: monitor.snapshot(),
        n=500,
    ))

    rl = RollingLatency(window=100)
    for v in range(100):
        rl.record(float(v))

    results.append(bench(
        "RollingLatency.p95",
        lambda: rl.p95,
        n=5000,
    ))

    # CircuitBreaker
    from runtime.core.hardening import CircuitBreaker
    cb = CircuitBreaker("bench")

    results.append(bench(
        "CircuitBreaker.allow (closed state)",
        lambda: cb.allow(),
        n=10000,
    ))

    return results


def print_report(results: list[dict]) -> None:
    print()
    print("=" * 72)
    print("SAM PHASE UPGRADE: BENCHMARK REPORT")
    print("=" * 72)
    print(f"{'Operation':<45} {'Runs':>6} {'Total ms':>10} {'Avg µs':>10}")
    print("-" * 72)
    for r in results:
        print(f"{r['label']:<45} {r['runs']:>6,} {r['total_ms']:>10.1f} {r['avg_us']:>10.2f}")
    print("=" * 72)

    # Summary
    fast    = [r for r in results if r["avg_us"] < 10]
    medium  = [r for r in results if 10 <= r["avg_us"] < 100]
    slow    = [r for r in results if r["avg_us"] >= 100]

    print(f"\nSummary: {len(fast)} fast (<10µs)  "
          f"{len(medium)} medium (10-100µs)  "
          f"{len(slow)} slow (>100µs)")
    if slow:
        print("Slow operations:")
        for r in slow:
            print(f"  ⚠ {r['label']}: {r['avg_us']:.0f}µs avg")

    print()


def print_health_report() -> None:
    print("=" * 72)
    print("SAM PHASE UPGRADE: MODULE HEALTH REPORT")
    print("=" * 72)

    modules = [
        ("brain.conversation.context_tracker", "ContextTracker"),
        ("brain.memory.working",               "WorkingMemory"),
        ("brain.learning.experience_consolidator", "ExperienceConsolidator"),
        ("runtime.core.response_cache",        "ResponseCache"),
        ("runtime.core.hardening",             "retry_async, CircuitBreaker"),
        ("runtime.diagnostics.performance_monitor", "PerformanceMonitor"),
        ("runtime.diagnostics.tracer",         "PerformanceAwareTracer"),
    ]

    all_ok = True
    for module, components in modules:
        try:
            __import__(module)
            print(f"  ✓  {module} ({components})")
        except Exception as e:
            print(f"  ✗  {module}: FAILED: {e}")
            all_ok = False

    print()
    print("Overall health:", "✓ ALL MODULES OK" if all_ok else "✗ SOME MODULES FAILED")
    print()


if __name__ == "__main__":
    print_health_report()
    results = run_benchmarks()
    print_report(results)
