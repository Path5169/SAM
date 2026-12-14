"""
SAM Performance Benchmark Suite
================================
Standalone benchmarks with pass/fail thresholds for every major subsystem.

Run:
    python tests/test_performance.py
    python -m pytest tests/test_performance.py -v -s
"""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

SAM_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SAM_ROOT))
sys.path.insert(0, str(SAM_ROOT / "integration"))

import logging
logging.disable(logging.CRITICAL)


def _run(coro):
    return asyncio.run(coro)


_ctx = None

async def _get_ctx():
    global _ctx
    if _ctx is None:
        from runtime.orchestrator.bootstrap import start_runtime
        _ctx = await start_runtime(application_root=SAM_ROOT)
    return _ctx


# Benchmark helpers

def _bench(name: str, fn, n: int = 1, threshold_ms: float | None = None):
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    avg = sum(times) / len(times)
    mn, mx = min(times), max(times)
    passed = threshold_ms is None or avg < threshold_ms
    symbol = "✓" if passed else "✗"
    print(f"  {symbol} {name:<44} avg={avg:>7.1f}ms  min={mn:>7.1f}ms  max={mx:>7.1f}ms"
          + (f"  [threshold={threshold_ms:.0f}ms]" if threshold_ms else ""))
    return avg, passed


async def _abench(name: str, coro_fn, n: int = 1, threshold_ms: float | None = None):
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        await coro_fn()
        times.append((time.perf_counter() - t0) * 1000)
    avg = sum(times) / len(times)
    mn, mx = min(times), max(times)
    passed = threshold_ms is None or avg < threshold_ms
    symbol = "✓" if passed else "✗"
    print(f"  {symbol} {name:<44} avg={avg:>7.1f}ms  min={mn:>7.1f}ms  max={mx:>7.1f}ms"
          + (f"  [threshold={threshold_ms:.0f}ms]" if threshold_ms else ""))
    return avg, passed


# Benchmark groups

async def bench_startup():
    """Cold startup: how long does the whole application take to boot?"""
    print("\n── Startup ──────────────────────────────────────────────────────────")
    from runtime.orchestrator.bootstrap import start_runtime
    t0 = time.perf_counter()
    ctx = await start_runtime(application_root=SAM_ROOT)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    passed = elapsed_ms < 10_000
    symbol = "✓" if passed else "✗"
    print(f"  {symbol} {'Cold start (compose + birth + wire)':<44} {elapsed_ms:>7.1f}ms  [threshold=10000ms]")
    component_count = len(ctx.application.adapters)
    print(f"    Components admitted: {component_count}")
    return elapsed_ms, passed


async def bench_brain():
    """Brain routing and think() latency."""
    print("\n── Brain ─────────────────────────────────────────────────────────────")
    ctx = await _get_ctx()
    brain = ctx.application.adapters["brain"].instance

    results = []
    results.append(await _abench("think() greeting (Tier 1 FAST)",
        lambda: brain.think("Hello!"), n=3, threshold_ms=3_000))
    results.append(await _abench("think() factual (Tier 1)",
        lambda: brain.think("What is the capital of France?"), n=2, threshold_ms=4_000))
    results.append(await _abench("think() code request (Tier 2)",
        lambda: brain.think("Write a Python hello world"), n=2, threshold_ms=8_000))
    results.append(await _abench("think() with KG sync",
        lambda: brain.think_with_kg_sync("Explain Python decorators"), n=2, threshold_ms=8_000))
    return results


async def bench_knowledge_graph():
    """KG read/write performance."""
    print("\n── Knowledge Graph ───────────────────────────────────────────────────")
    ctx = await _get_ctx()
    kg = ctx.application.knowledge_graph

    results = []
    i = [0]

    def _store():
        i[0] += 1
        kg.store_concept_from_dict(f"BenchNode{i[0]}", topic="bench",
                                    mastery_score=0.5, metadata={"bench": True})

    def _query():
        kg.query_concepts("BenchNode", limit=5)

    def _query_concept():
        kg.query_concept(f"BenchNode{max(1, i[0]-1)}")

    results.append(_bench("store_concept_from_dict", _store, n=20, threshold_ms=10))
    results.append(_bench("query_concepts (keyword)", _query, n=20, threshold_ms=25))
    results.append(_bench("query_concept (exact)", _query_concept, n=20, threshold_ms=10))
    results.append(_bench("get_stats", kg.get_stats, n=10, threshold_ms=20))
    results.append(_bench("all_nodes", kg.all_nodes, n=5, threshold_ms=50))
    results.append(_bench("health_detail", kg.health_detail, n=10, threshold_ms=20))
    return results


async def bench_chat():
    """End-to-end chat pipeline latency."""
    print("\n── Chat Pipeline ─────────────────────────────────────────────────────")
    ctx = await _get_ctx()

    results = []

    inputs = [
        ("greeting",         "Hi there!",                                  5_000),
        ("factual question", "What is recursion in programming?",           8_000),
        ("code generation",  "Write a Python function to sort a list",      10_000),
        ("learning intent",  "Learn about Python data structures",          10_000),
    ]

    for label, text, threshold in inputs:
        s = ctx.sessions.create()
        results.append(await _abench(
            f"handle_text ({label})",
            lambda t=text, sid=s.id: ctx.chat.handle_text(sid, t),
            n=1, threshold_ms=threshold,
        ))
    return results


async def bench_health():
    """Health check overhead."""
    print("\n── Health Monitoring ─────────────────────────────────────────────────")
    ctx = await _get_ctx()
    from runtime.diagnostics.system_health import health_check

    results = []
    results.append(_bench("health_check() full report",
        lambda: health_check(ctx), n=5, threshold_ms=300))
    results.append(_bench("application_health_summary",
        lambda: __import__("runtime.diagnostics.health", fromlist=["application_health_summary"])
                .application_health_summary(ctx.application),
        n=5, threshold_ms=200))
    return results


async def bench_memory():
    """Memory system performance."""
    print("\n── Memory ────────────────────────────────────────────────────────────")
    ctx = await _get_ctx()
    brain = ctx.application.adapters["brain"].instance
    wm = brain.working_memory

    results = []
    results.append(_bench("working_memory.snapshot()",
        wm.snapshot, n=20, threshold_ms=5))

    mem = ctx.application.adapters["memory"].instance
    results.append(_bench("memory.health_snapshot()",
        mem.health_snapshot, n=10, threshold_ms=50))
    return results


async def bench_events():
    """Event routing performance."""
    print("\n── Event System ──────────────────────────────────────────────────────")
    ctx = await _get_ctx()
    router = ctx.router

    results = []
    results.append(_bench("router.recent(50)",
        lambda: router.recent(50), n=20, threshold_ms=5))

    received = []
    router.subscribe_all(received.append)
    s = ctx.sessions.create()
    t0 = time.perf_counter()
    await ctx.chat.handle_text(s.id, "event bench")
    await asyncio.sleep(0.05)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    router.unsubscribe_all(received.append)
    print(f"  {'✓' if len(received) >= 3 else '✗'} {'events fired per message':<44}"
          f" count={len(received)}  elapsed={elapsed_ms:.1f}ms  [expected≥3]")
    return results


# Runner

async def run_all():
    print("\n" + "═" * 72)
    print("  SAM PERFORMANCE BENCHMARK SUITE")
    print("═" * 72)

    # Boot once and use the warm ctx for most benchmarks
    await _get_ctx()

    all_results = []
    failures = 0

    # Startup: run separately with fresh context
    _, passed = await bench_startup()
    if not passed:
        failures += 1
    all_results.append(("startup", passed))

    for bench_fn in [bench_brain, bench_knowledge_graph, bench_chat,
                     bench_health, bench_memory, bench_events]:
        results = await bench_fn()
        if isinstance(results, list):
            for (_, p) in results:
                if not p:
                    failures += 1

    print("\n" + "═" * 72)
    print(f"  Benchmark complete. Threshold failures: {failures}")
    print("═" * 72 + "\n")
    return failures


if __name__ == "__main__":
    failures = asyncio.run(run_all())
    sys.exit(0 if failures == 0 else 1)
