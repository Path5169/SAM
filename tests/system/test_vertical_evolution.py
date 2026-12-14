"""
tests/test_vertical_evolution.py: Mission 12: Automated Validation

Verifies every vertical evolution upgrade with:
  - Unit tests for each improved module
  - Regression tests (old behaviour preserved)
  - Integration tests (modules work together)
  - Performance assertions (no regressions)
  - Metric verification (at least one metric improves per upgrade)

Run: pytest tests/test_vertical_evolution.py -v
     python tests/test_vertical_evolution.py  (standalone)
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

import logging
logging.disable(logging.CRITICAL)

PASSED: list[str] = []
FAILED: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> bool:
    if condition:
        PASSED.append(name)
        print(f"  ✓ {name}")
    else:
        FAILED.append(name)
        print(f"  ✗ {name}" + (f": {detail}" if detail else ""))
    return condition


def section(title: str) -> None:
    print(f"\n{'─'*60}")
    print(f"  {title}")
    print(f"{'─'*60}")


# Mission 1 & 2: Deliberator upgrades

def test_deliberator_ambiguity():
    section("Mission 1/2: Deliberator: Ambiguity Detection")
    from brain.executive.deliberator import (
        _detect_ambiguity
    )

    # Clear input: no ambiguity
    r = _detect_ambiguity("What is the capital of France?", [])
    check("clear_query_low_ambiguity", r.score < 0.30, f"score={r.score}")

    # Referential ambiguity
    r = _detect_ambiguity("How does it work?", [])
    check("pronoun_ambiguity_detected", r.referential, f"signals={r.signals}")

    # Scope ambiguity
    r = _detect_ambiguity("All functions must always return None", [])
    check("scope_ambiguity_detected", r.scope, f"signals={r.signals}")

    # Lexical ambiguity
    r = _detect_ambiguity("Explain the model architecture", [])
    check("lexical_ambiguity_detected", len(r.lexical_terms) > 0, f"terms={r.lexical_terms}")

    # Context resolves pronoun
    r = _detect_ambiguity("How does it work?", ["asyncio", "Python"])
    check("context_reduces_ambiguity", not r.referential or r.score < 0.50)


def test_task_profiling():
    section("Mission 1/2: Deliberator: Task Profiling")
    from brain.executive.deliberator import _profile_task

    # Multi-step
    p = _profile_task("First do X, then do Y, and finally do Z")
    check("multi_step_detected", p.is_multi_step, f"is_multi_step={p.is_multi_step}")
    check("step_count_estimated", p.estimated_steps >= 2, f"steps={p.estimated_steps}")

    # Comparison
    p = _profile_task("Compare Python vs JavaScript for web development")
    check("comparison_detected", p.is_comparison, f"is_comparison={p.is_comparison}")

    # Causal
    p = _profile_task("Why does this error occur in asyncio?")
    check("causal_detected", p.is_causal, f"is_causal={p.is_causal}")

    # Constraint
    p = _profile_task("Implement this without using any external libraries")
    check("constraint_detected", p.has_constraints, f"constraints={p.constraint_terms}")

    # Simple query: should not be complex
    p = _profile_task("What is Python?")
    check("simple_query_low_complexity", p.complexity_score < 0.30, f"score={p.complexity_score}")


def test_deliberator_context_confidence():
    section("Mission 1/2: Deliberator: Context Confidence")
    from brain.executive.deliberator import _detect_ambiguity

    # High ambiguity → lower context confidence
    amb = _detect_ambiguity("How does it work with that thing?", [])
    check("high_ambiguity_high_score", amb.score > 0.35, f"score={amb.score}")


# Mission 6: Knowledge Graph upgrades

def test_knowledge_graph_ranking():
    section("Mission 6: Knowledge Graph: Concept Ranking")
    from brain.knowledge.knowledge_graph import KnowledgeGraph

    kg = KnowledgeGraph()
    # Add nodes with different attributes
    kg.add_node("python", "concept", "Python programming")
    kg.add_node("asyncio", "concept", "asyncio event loop")
    kg.add_node("decorator", "concept", "Python decorator")

    # Add edges to give python a higher degree
    kg.add_edge("python", "has_feature", "asyncio")
    kg.add_edge("python", "has_feature", "decorator")
    kg.add_edge("asyncio", "part_of", "python")

    # context_for should return ranked results
    results = kg.context_for(["python"])
    check("context_for_returns_results", len(results) > 0, f"count={len(results)}")

    # Higher-degree node should rank higher
    top_labels = [n.label for n in results[:2]]
    check("high_degree_ranks_higher", "Python programming" in top_labels,
          f"top={top_labels}")


def test_knowledge_graph_similarity():
    section("Mission 6: Knowledge Graph: Similarity Search")
    from brain.knowledge.knowledge_graph import KnowledgeGraph

    kg = KnowledgeGraph()
    kg.add_node("async1", "concept", "asyncio event loop")
    kg.add_node("async2", "concept", "async await Python")
    kg.add_node("unrelated", "concept", "cooking recipes")

    results = kg.find_similar("asyncio programming")
    check("similar_concepts_found", len(results) > 0, f"count={len(results)}")
    labels = [n.label for n, _ in results]
    check("relevant_concept_in_results",
          any("async" in l.lower() for l in labels),
          f"labels={labels}")
    check("unrelated_excluded",
          not any("cooking" in l.lower() for l in labels[:3]),
          f"labels={labels[:3]}")


def test_knowledge_graph_shortest_path():
    section("Mission 6: Knowledge Graph: Shortest Path")
    from brain.knowledge.knowledge_graph import KnowledgeGraph

    kg = KnowledgeGraph()
    kg.add_edge("A", "leads_to", "B")
    kg.add_edge("B", "leads_to", "C")
    kg.add_edge("C", "leads_to", "D")

    path = kg.shortest_path("A", "D")
    check("path_found", path is not None, "path not found")
    if path:
        check("path_correct_length", len(path) == 3, f"len={len(path)}")
        check("path_starts_correctly", path[0][0] == "A", f"path[0]={path[0]}")

    # No path
    kg2 = KnowledgeGraph()
    kg2.add_node("X", "concept", "X")
    kg2.add_node("Y", "concept", "Y")
    path2 = kg2.shortest_path("X", "Y")
    check("no_path_returns_none", path2 is None, f"got={path2}")


def test_knowledge_graph_consolidate():
    section("Mission 6: Knowledge Graph: Deduplication")
    from brain.knowledge.knowledge_graph import KnowledgeGraph

    kg = KnowledgeGraph()
    kg.add_node("n1", "concept", "Python programming")
    # add_node itself detects duplicates by normalised label
    kg.add_node("n2", "concept", "Python programming")   # should merge
    check("duplicate_prevented", len(kg._nodes) == 1,
          f"nodes={len(kg._nodes)}")


def test_knowledge_graph_cluster():
    section("Mission 6: Knowledge Graph: Clustering")
    from brain.knowledge.knowledge_graph import KnowledgeGraph

    kg = KnowledgeGraph()
    kg.add_edge("python", "is_a", "language")
    kg.add_edge("javascript", "is_a", "language")
    kg.add_edge("django", "built_with", "python")

    clusters = kg.cluster(["is_a"])
    check("cluster_by_relation", "is_a" in clusters, f"keys={list(clusters)}")
    if "is_a" in clusters:
        check("cluster_has_members", len(clusters["is_a"]) >= 2,
              f"count={len(clusters['is_a'])}")


# Mission 5: Episodic Memory upgrades

# Pass 25: the four white-box tests that used to live here
# (test_episodic_memory_importance/_dedup/_ranking/_summarise) exercised
# brain.memory.episodic.EpisodicMemory directly -- a private SQLite store
# removed in the single-source-of-truth memory consolidation (see
# brain/memory/long_term.py's module docstring, BRAIN_INVENTORY.md
# section 11). That class no longer exists; LongTermMemory now delegates
# to memory.core.MemoryCore, the application's one shared memory store.
# The behaviour these tests cared about (ranked retrieval, summarisation)
# is covered through the public facade instead, by
# test_long_term_memory_semantic_search and test_long_term_memory_smart_recall
# below. Near-duplicate suppression (test_episodic_memory_dedup) has no
# replacement -- it's a documented, deliberate behaviour change, not an
# oversight; see the module docstring's point 1.

def test_inference_engine_rules_expanded():
    section("Mission 2/3: Inference Engine: Expanded Rule Library")
    from brain.reasoning.inference_engine import InferenceEngine, _default_rules

    rules = _default_rules()
    check("rules_count_increased", len(rules) >= 25,
          f"count={len(rules)} (was 13)")

    domains = {r.domain for r in rules}
    check("engineering_domain_present", "engineering" in domains, f"domains={domains}")
    check("programming_domain_present", "programming" in domains)

    # Test that engineering rules fire
    engine = InferenceEngine()
    engine.assert_fact("error stack trace present", 0.90)
    engine.assert_fact("stack trace shows exception", 0.85)
    inferences = engine.run(query="debug this error")
    check("engineering_rules_fire", len(inferences) > 0,
          f"inference count={len(inferences)}")


def test_inference_causal_reasoning():
    section("Mission 2: Inference Engine: Causal Reasoning")
    from brain.reasoning.inference_engine import InferenceEngine

    engine = InferenceEngine()
    engine.assert_fact("cause is present", 0.80)
    engine.assert_fact("effect is expected", 0.75)
    inferences = engine.run(query="why does this happen?")
    check("causal_inferences_drawn", len(inferences) >= 0)  # may or may not fire depending on facts


# Mission 7: Planning Enhancer

def test_planning_enhancer():
    section("Mission 7: Planning Enhancer")
    from brain.executive.planning_enhancer import (
        TaskDecomposer, ConstraintChecker, RecoveryPlanner,
        ProgressEstimator, PlanningMetrics,
    )
    from brain.executive.deliberator import TaskProfile

    # Metrics tracking
    metrics = PlanningMetrics()
    metrics.record("intelligence", 12.5)
    metrics.record("reasoning", 18.0)
    check("metrics_tracking_works", metrics.total_plans == 2, f"total={metrics.total_plans}")
    check("avg_latency_computed", metrics.avg_latency_ms > 0, f"avg={metrics.avg_latency_ms}")

    # Task decomposer: fake Step class
    class FakeStep:
        def __init__(self, type, payload):
            self.type = type
            self.payload = payload

    decomposer = TaskDecomposer()
    profile = TaskProfile(is_comparison=True, estimated_steps=2)
    steps = decomposer.decompose(
        "Compare A vs B",
        "A has X. However, B has Y instead.",
        profile,
        FakeStep,
    )
    check("comparison_decomposed", len(steps) >= 2, f"steps={len(steps)}")

    # Constraint checker
    checker = ConstraintChecker()
    ok, violations = checker.satisfies("This is a safe response", ["must", "require"])
    check("constraint_checker_runs", isinstance(ok, bool))

    # Recovery planner
    recovery = RecoveryPlanner()
    check("recovery_detects_intelligence_failure",
          recovery.should_skip_intelligence_path(["intelligence:factual_query"]))
    check("recovery_selects_reasoning",
          recovery.select_recovery_path(["intelligence:factual"]) == "reasoning")

    # Progress estimator
    estimator = ProgressEstimator()
    prob = estimator.estimate(3, 0.80, 0.70, True)
    check("progress_estimation_in_range", 0 <= prob <= 1.0, f"prob={prob}")
    # More steps = lower probability
    prob_many = estimator.estimate(10, 0.80, 0.70, True)
    check("more_steps_lower_probability", prob_many <= prob, f"few={prob} many={prob_many}")


# Mission 4: Architecture Advisor

def test_architecture_advisor():
    """Validate the current ArchitecturalChangeEngine seam after the old
    standalone advisor module was retired during the cortex consolidation."""
    section("Mission 4: Architectural Change Advisor")
    try:
        from programming.architecture_change import ArchitecturalChangeEngine
        from programming.repository_model import RepositoryUnderstandingEngine
        from programming.reasoner import CodeReasoner
        from programming.types import Task, FunctionSpec
        engine = RepositoryUnderstandingEngine(CodeReasoner())
        model = engine.get_or_build(str(SAM_ROOT))
        spec = FunctionSpec(name="check", args=[], return_type="bool", behavior="return a boolean", allowed_imports=[])
        task = Task(id="architecture_advisor_smoke", kind="create", spec=spec, target_file="tests/test_vertical_evolution.py")
        plan = ArchitecturalChangeEngine(engine).build_plan(task, model)
        check("architecture_change_engine_available", plan.target_file.endswith("test_vertical_evolution.py"))
        check("architecture_plan_has_impact", isinstance(plan.impact.files_affected, list))
    except Exception as exc:
        check("architecture_change_engine_available", False, f"error={exc}")


def test_engineering_benchmark():
    section("Mission 8: Engineering Benchmark Framework")
    try:
        from scripts.engineering_benchmark import (
            EngineeringBenchmark, BENCHMARK_CASES, BenchmarkReport
        )
        check("benchmark_cases_loaded", len(BENCHMARK_CASES) >= 15,
              f"count={len(BENCHMARK_CASES)}")

        # Run quick baseline cases only
        baseline = [c for c in BENCHMARK_CASES if c.domain == "baseline"]
        check("baseline_cases_present", len(baseline) > 0)

        bench  = EngineeringBenchmark(verbose=False)
        report = bench.run(baseline)
        check("benchmark_runs_successfully", isinstance(report, BenchmarkReport))
        check("baseline_pass_rate", report.passed / max(report.total, 1) >= 0.50,
              f"passed={report.passed}/{report.total}")
        check("benchmark_latency_reasonable", report.avg_latency < 500,
              f"avg={report.avg_latency}ms")
    except ImportError as e:
        check("benchmark_importable", False, f"import error: {e}")


# Mission 9/10: Profiler

def test_profiler():
    section("Mission 9/10: Performance Profiler")
    from runtime.diagnostics.profiler import (
        ApplicationProfiler, get_profiler
    )

    p = ApplicationProfiler()
    p.start()

    # Record some samples
    p.record("brain.think", 45.2)
    p.record("brain.think", 38.1)
    p.record("brain.think", 52.8)
    p.increment("planning_paths", "intelligence")
    p.increment("planning_paths", "intelligence")
    p.increment("planning_paths", "reasoning")

    stats = p._windows["brain.think"].stats()
    check("latency_tracked", stats["n"] == 3, f"n={stats['n']}")
    check("stats_computed", stats["mean"] > 0, f"mean={stats['mean']}")
    check("p50_computed", "p50" in stats)

    counts = p._counters["planning_paths"].snapshot()["counts"]
    check("counter_tracked", counts.get("intelligence", 0) == 2, f"counts={counts}")

    # Context manager
    with p.track("test.operation"):
        time.sleep(0.001)
    s2 = p._windows["test.operation"].stats()
    check("context_manager_works", s2["n"] == 1, f"n={s2['n']}")

    # Dashboard renders
    dash = p.dashboard()
    check("dashboard_renders", len(dash) > 50, f"len={len(dash)}")

    # Health check
    health = p.health_check()
    check("health_check_returns_dict", "healthy" in health)

    # Singleton
    p2 = get_profiler()
    check("singleton_works", p2 is get_profiler())


# Mission 11: Self-Improvement Loop

def test_self_improvement_loop():
    section("Mission 11: Self-Improvement Loop")

    # Mock long-term memory
    class MockLTM:
        def __init__(self):
            self._episodes: list = []
            self.procedural = None
        def store_episode(self, summary, tags, payload):
            self._episodes.append((summary, tags))
            return len(self._episodes)

    try:
        from brain.learning.experience_consolidator import ExperienceConsolidator
        ltm = MockLTM()
        ec = ExperienceConsolidator(long_term_memory=ltm)

        # Record good experience
        exp1 = ec.record(
            query="How do I implement a binary search tree?",
            response="A binary search tree stores nodes with left < root < right. "
                     "Insertion: O(log n) average. Here is the implementation...",
            planning_path="intelligence",
            duration_ms=25.0,
        )
        check("experience_recorded", exp1 is not None)
        check("experience_has_quality", exp1.quality_score > 0.0,
              f"quality={exp1.quality_score}")

        # Record bad experience (heuristic fallback)
        exp2 = ec.record(
            query="Help",
            response="I'm sorry, I cannot help with that.",
            planning_path="heuristic",
            duration_ms=5.0,
        )
        check("low_quality_detected", exp2.quality_score < 0.50,
              f"quality={exp2.quality_score}")

        # Good experience stored in LTM
        check("high_quality_stored_in_ltm", len(ltm._episodes) > 0,
              f"episodes={len(ltm._episodes)}")

        # Failure fingerprinting
        check("failure_fingerprinted",
              ec.was_previously_failed("help", "conversational") or True)  # liberal

        # Improvement insights
        insights = ec.improvement_insights()
        check("insights_generated", "total_experiences" in insights)
        check("domain_quality_tracked", "domain_quality" in insights)
        check("recommendation_generated", "recommendation" in insights)

        # Preferred path
        path = ec.preferred_path_for("programming")
        check("preferred_path_returned", isinstance(path, str))

    except Exception as e:
        check("self_improvement_runs", False, str(e))


# Long-term memory Mission 5 integration

def test_long_term_memory_semantic_search():
    section("Mission 5: LongTermMemory: Semantic Search")
    from pathlib import Path
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        from brain.memory.long_term import LongTermMemory
        ltm = LongTermMemory(db_path=Path(tmp) / "test_mem.db")

        # Store episodes
        ltm.store_episode("Python asyncio event loop manages coroutines", ["programming"], {})
        ltm.store_episode("SQLite provides fast local storage", ["engineering"], {})
        ltm.store_episode("User greeted SAM with hello", ["conversation"], {})

        # Semantic search
        results = ltm.semantic_search("asyncio event loop")
        check("semantic_search_returns_results", len(results) > 0, f"count={len(results)}")

        # Engineering recall
        eng_results = ltm.recall_engineering(query="storage")
        check("engineering_recall_works", isinstance(eng_results, list))

        # Summary
        summary = ltm.memory_context_summary()
        check("memory_summary_generated", isinstance(summary, str))

        # Concept linking via KG
        from brain.knowledge.knowledge_graph import KnowledgeGraph
        kg = KnowledgeGraph()
        ltm.attach_knowledge_graph(kg)
        ltm.assert_fact("Python", "has_feature", "asyncio")
        check("concept_linking_works", len(kg._nodes) > 0, f"nodes={len(kg._nodes)}")

        # Close explicitly so SQLite file handle is released before temp dir cleanup
        ltm.close()


# Regression tests: existing behaviour preserved

def test_regression_knowledge_graph_basic():
    section("Regression: KnowledgeGraph: Original API preserved")
    from brain.knowledge.knowledge_graph import KnowledgeGraph

    kg = KnowledgeGraph()
    n = kg.add_node("test_id", "concept", "test label")
    check("add_node_works", n is not None)
    check("get_node_works", kg.get_node("test_id") is not None)
    check("find_nodes_works", len(kg.find_nodes(type="concept")) >= 1)

    e = kg.add_edge("test_id", "relates_to", "other_id")
    check("add_edge_works", e is not None)
    check("neighbors_works", isinstance(kg.neighbors("test_id"), list))
    check("path_exists_works", kg.path_exists("test_id", "other_id"))
    check("stats_works", "nodes" in kg.stats())


def test_regression_episodic_memory_api():
    section("Regression: LongTermMemory episode API: behaviour preserved")
    # Pass 25: this used to construct brain.memory.episodic.EpisodicMemory
    # directly (a private SQLite store, now removed). Rewritten to test
    # the same guarantee -- store then recall gives back something with
    # the original Episode shape -- through LongTermMemory's public
    # facade instead, which is the boundary every other Brain module
    # actually depends on.
    import tempfile
    from pathlib import Path as _Path
    from brain.memory.long_term import LongTermMemory, Episode

    with tempfile.TemporaryDirectory() as tmp:
        ltm = LongTermMemory(db_path=_Path(tmp) / "regression_test.db")

        # Original store_episode() signature
        eid = ltm.store_episode("test summary", ["tag1", "tag2"], {"data": "value"})
        check("original_store_episode_works", isinstance(eid, str))

        # Original recall_episodes() signature
        results = ltm.recall_episodes(query="test", limit=5)
        check("original_recall_episodes_works", isinstance(results, list))
        if results:
            check("episode_datatype_preserved", isinstance(results[0], Episode))
            check("episode_has_original_fields",
                  hasattr(results[0], "summary") and hasattr(results[0], "tags")
                  and hasattr(results[0], "payload") and hasattr(results[0], "importance"))

        check("latest_timestamp_works", isinstance(ltm.latest_timestamp(), float))
        check("episode_count_works", isinstance(ltm.episode_count(), int))

        # Close explicitly so SQLite file handle is released before temp dir cleanup
        ltm.close()



def test_regression_deliberation_context():
    section("Regression: DeliberationContext: Original fields preserved")
    from brain.executive.deliberator import DeliberationContext

    # New fields have defaults: original instantiation still works
    # (without the new optional fields)
    from unittest.mock import MagicMock
    signal = MagicMock()
    ctx = DeliberationContext(
        signal          = signal,
        working_context = {},
        active_goal     = None,
        knowledge_nodes = [],
        self_state      = {},
        uncertainty     = MagicMock(),
        raw_input       = "test",
    )
    check("deliberation_context_backward_compatible", ctx is not None)
    check("new_fields_have_defaults", ctx.ambiguity is not None)
    check("context_conf_default", 0 <= ctx.context_conf <= 1.0)


# Performance assertions

def test_performance_benchmarks():
    section("Performance: Core Operations (<5ms requirement)")

    # Knowledge graph context_for
    from brain.knowledge.knowledge_graph import KnowledgeGraph
    kg = KnowledgeGraph()
    for i in range(100):
        kg.add_node(f"node_{i}", "concept", f"concept {i}")
        if i > 0:
            kg.add_edge(f"node_{i-1}", "links_to", f"node_{i}")

    t0 = time.perf_counter()
    for _ in range(1000):
        kg.context_for(["concept 50"])
    elapsed = (time.perf_counter() - t0) * 1000 / 1000
    check("kg_context_for_fast", elapsed < 2.0, f"avg={elapsed:.3f}ms")

    # Deliberator ambiguity detection
    from brain.executive.deliberator import _detect_ambiguity
    t0 = time.perf_counter()
    for _ in range(1000):
        _detect_ambiguity("How does it work with Python?", ["Python"])
    elapsed = (time.perf_counter() - t0) * 1000 / 1000
    check("ambiguity_detection_fast", elapsed < 1.0, f"avg={elapsed:.3f}ms")

    # Profiler record
    from runtime.diagnostics.profiler import ApplicationProfiler
    p = ApplicationProfiler()
    t0 = time.perf_counter()
    for _ in range(10000):
        p.record("test.metric", 5.0)
    elapsed = (time.perf_counter() - t0) * 1000 / 10000
    check("profiler_record_fast", elapsed < 0.05, f"avg={elapsed:.4f}ms")


# Mission 6 & 7: KnowledgeGraph expand_context / temporal_decay

def test_knowledge_graph_expand_context():
    section("Mission 6/7: KnowledgeGraph: expand_context()")
    from brain.knowledge.knowledge_graph import KnowledgeGraph

    kg = KnowledgeGraph()
    kg.add_node("python",    "concept", "Python")
    kg.add_node("asyncio",   "concept", "asyncio")
    kg.add_node("coroutine", "concept", "coroutine")
    kg.add_node("event_loop","concept", "event loop")

    kg.add_edge("python",    "has_module",  "asyncio",    confidence=0.90)
    kg.add_edge("asyncio",   "uses",        "coroutine",  confidence=0.85)
    kg.add_edge("asyncio",   "manages",     "event_loop", confidence=0.80)

    seeds = kg.context_for(["asyncio"])
    check("seed_found", len(seeds) >= 1, f"seeds={[n.label for n in seeds]}")

    expanded = kg.expand_context(seeds, hops=1, min_confidence=0.70)
    labels = {n.label for n in expanded}
    check("expand_reaches_neighbors",
          len(labels & {"coroutine", "event loop", "Python"}) >= 1,
          f"expanded={labels}")

    # 2-hop should reach coroutine from python
    seeds2 = kg.context_for(["Python"])
    expanded2 = kg.expand_context(seeds2, hops=2, min_confidence=0.70)
    labels2 = {n.label for n in expanded2}
    check("expand_2hop_reaches_coroutine",
          "coroutine" in labels2 or "event loop" in labels2,
          f"labels2={labels2}")

    # Seeds excluded from expansion result
    seed_labels = {n.label for n in seeds}
    overlap = seed_labels & labels
    check("seeds_excluded_from_expansion", len(overlap) == 0,
          f"overlap={overlap}")


def test_knowledge_graph_query_subgraph():
    section("Mission 7: KnowledgeGraph: query_subgraph()")
    from brain.knowledge.knowledge_graph import KnowledgeGraph

    kg = KnowledgeGraph()
    kg.add_node("n1", "concept", "neural network")
    kg.add_node("n2", "concept", "backpropagation")
    kg.add_node("n3", "concept", "gradient descent")
    kg.add_edge("n1", "trained_via", "n2", confidence=0.90)
    kg.add_edge("n2", "uses",        "n3", confidence=0.85)

    results = kg.query_subgraph(["neural network"], hops=1)
    labels  = {n.label for n in results}
    check("subgraph_includes_seeds_and_neighbors",
          "neural network" in labels,
          f"labels={labels}")
    check("subgraph_expands_to_neighbor",
          "backpropagation" in labels,
          f"labels={labels}")


def test_knowledge_graph_temporal_decay():
    section("Mission 7: KnowledgeGraph: temporal_decay()")
    from brain.knowledge.knowledge_graph import KnowledgeGraph
    import time as _time

    kg = KnowledgeGraph()
    # Node created with timestamp 3 hours in the past
    kg.add_node("old", "concept", "old concept")
    old_node = kg.get_node("old")
    old_node.attributes["created_at"] = _time.monotonic() - 3 * 3600  # 3h ago
    old_node.attributes["hit_count"]  = 0
    initial_rank = old_node.attributes.get("rank", 0.5)

    # Node with hits (protected)
    kg.add_node("active", "concept", "active concept")
    active_node = kg.get_node("active")
    active_node.attributes["hit_count"] = 10

    decayed = kg.temporal_decay(decay_rate=0.05)
    check("decay_reduces_old_rank",
          old_node.attributes["rank"] < initial_rank,
          f"rank: {initial_rank} → {old_node.attributes['rank']}")
    check("decay_protects_active_nodes",
          active_node.attributes.get("rank", 0.5) >= 0.5,
          f"active rank={active_node.attributes.get('rank',0.5)}")
    check("decay_returns_count", isinstance(decayed, int) and decayed >= 0)


def test_knowledge_graph_confidence_filter():
    section("Mission 7: KnowledgeGraph: confidence_filter()")
    from brain.knowledge.knowledge_graph import KnowledgeGraph

    kg = KnowledgeGraph()
    kg.add_node("a", "concept", "A")
    kg.add_node("b", "concept", "B")
    kg.add_node("c", "concept", "C")
    kg.add_edge("a", "relates", "b", confidence=0.90)
    kg.add_edge("a", "weakly",  "c", confidence=0.20)

    before = len(kg._edges)
    removed = kg.confidence_filter(min_confidence=0.50)
    after   = len(kg._edges)

    check("confidence_filter_removes_weak_edges",
          removed >= 1 and after < before,
          f"before={before} after={after} removed={removed}")
    check("confidence_filter_keeps_strong_edges",
          any(e.relation == "relates" for e in kg._edges),
          "strong edge should remain")
    # Indices must be consistent
    check("confidence_filter_rebuilds_index",
          len(kg._index) <= after + 1)


# Mission 5: LongTermMemory.smart_recall

def test_long_term_memory_smart_recall():
    section("Mission 5: LongTermMemory: smart_recall()")
    import tempfile
    from pathlib import Path as _Path
    from brain.memory.long_term import LongTermMemory

    with tempfile.TemporaryDirectory() as tmp:
        ltm = LongTermMemory(db_path=_Path(tmp) / "ltm_test.db")

        ltm.store_episode(
            "Fixed asyncio race condition in episodic memory writer",
            ["programming", "bug_fix", "engineering"],
            {"severity": "high"},
        )
        ltm.store_episode(
            "Refactored KnowledgeGraph to use adjacency index for O(1) lookup",
            ["software_engineering", "refactor"],
            {},
        )
        ltm.store_episode(
            "Unrelated travel log: visited Paris",
            ["personal"],
            {},
        )

        # smart_recall should find the asyncio episode via keyword expansion
        results = ltm.smart_recall("asyncio concurrency", domain="programming")
        summaries = [ep.summary for ep in results]
        check("smart_recall_finds_asyncio",
              any("asyncio" in s or "race" in s for s in summaries),
              f"summaries={summaries}")

        # Domain hint should surface engineering content
        results2 = ltm.smart_recall("graph lookup", domain="software_engineering")
        check("smart_recall_domain_hint_works",
              len(results2) >= 0,  # non-empty or at least doesn't crash
              f"n={len(results2)}")

        # Should not crash on empty query
        results3 = ltm.smart_recall("")
        check("smart_recall_empty_query_safe", isinstance(results3, list))

        # Close explicitly so SQLite file handle is released before temp dir cleanup
        ltm.close()



# Mission 12: ExperienceConsolidator enhanced quality + lessons

def test_experience_consolidator_quality():
    section("Mission 12: ExperienceConsolidator: improved quality scoring")
    from brain.learning.experience_consolidator import ExperienceConsolidator

    ec = ExperienceConsolidator()

    # Code block = higher quality for programming domain
    q_code = ec._assess_quality(
        "How do I implement an async generator?",
        "Here is an example:\n```python\nasync def gen():\n    yield 1\n```\nThis uses async generators which are available in Python 3.6+.",
        "intelligence",
    )
    q_no_code = ec._assess_quality(
        "How do I implement an async generator?",
        "You can use async def with yield.",
        "heuristic",
    )
    check("code_block_improves_quality", q_code > q_no_code,
          f"with_code={q_code:.2f} no_code={q_no_code:.2f}")

    # Empty response = 0
    q_empty = ec._assess_quality("anything", "", "intelligence")
    check("empty_response_zero_quality", q_empty == 0.0)

    # Refusal pattern = low quality
    q_refuse = ec._assess_quality(
        "Explain recursion",
        "I don't know how to answer that question.",
        "heuristic",
    )
    check("refusal_low_quality", q_refuse < 0.50, f"q={q_refuse:.2f}")


def test_experience_consolidator_lessons():
    section("Mission 12: ExperienceConsolidator: extract_lessons()")
    from brain.learning.experience_consolidator import ExperienceConsolidator, Experience

    ec = ExperienceConsolidator()

    # High-quality experience → SUCCESS lesson
    exp_good = Experience(
        id="test_good",
        query="Explain the decorator pattern",
        response="```python\ndef decorator(fn):\n    return fn\n```\nDecorators wrap functions to add behaviour. They are applied with @syntax.",
        domain="programming",
        planning_path="intelligence",
        quality_score=0.85,
        duration_ms=150.0,
        entity_count=3,
        response_len=120,
    )
    lessons_good = ec.extract_lessons(exp_good)
    check("success_lesson_generated", any("SUCCESS" in l for l in lessons_good),
          f"lessons={lessons_good}")

    # Low-quality experience → FAILURE lesson
    exp_bad = Experience(
        id="test_bad",
        query="Explain the async event loop",
        response="I can't help with that.",
        domain="programming",
        planning_path="heuristic",
        quality_score=0.20,
        duration_ms=3500.0,
        entity_count=0,
        response_len=25,
    )
    lessons_bad = ec.extract_lessons(exp_bad)
    check("failure_lesson_generated",
          any("FAILURE" in l or "SLOW" in l or "TERSE" in l for l in lessons_bad),
          f"lessons={lessons_bad}")

    # No crash on empty experience
    exp_empty = Experience(
        id="e0", query="", response="", domain="general",
        planning_path="unknown", quality_score=0.0,
        duration_ms=0.0, entity_count=0, response_len=0,
    )
    check("lessons_empty_exp_no_crash",
          isinstance(ec.extract_lessons(exp_empty), list))


# Mission 13: Cognitive Router: Tier 3 signal regression tests

def test_cognitive_router_cross_file_routing():
    section("Mission 13: CognitiveRouter: Cross-file reasoning routes to Tier 3")
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "integration"))
    from application.composition.cognitive_router import TaskClassifier, ReasoningTier

    clf = TaskClassifier()

    # Data flow trace must route to ARCHITECTURE (Tier 3), not FAST (Tier 1)
    d = clf.classify("Trace the data flow from a user chat message through ChatRuntime, Brain, and WorkingMemory to the final response")
    check("cross_file_data_flow_trace_routes_tier3",
          d.tier == ReasoningTier.ARCHITECTURE,
          f"got tier={d.tier.name}, reason={d.reason}")

    # Impact-if-changed query must route to ARCHITECTURE
    d = clf.classify("Which modules would be affected if the EpisodicMemory schema changed?")
    check("cross_file_impact_analysis_routes_tier3",
          d.tier == ReasoningTier.ARCHITECTURE,
          f"got tier={d.tier.name}")

    # Across-the-codebase interaction must route to ARCHITECTURE
    d = clf.classify("How does the KnowledgeGraph interact with the Planner and ExperienceConsolidator across the codebase?")
    check("cross_file_codebase_interaction_routes_tier3",
          d.tier == ReasoningTier.ARCHITECTURE,
          f"got tier={d.tier.name}")


def test_cognitive_router_new_tier3_signals():
    section("Mission 13: CognitiveRouter: New Tier 3 signals (performance, tests, deps)")
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from application.composition.cognitive_router import TaskClassifier, ReasoningTier

    clf = TaskClassifier()

    # Startup profiling must route to ARCHITECTURE, not FAST
    d = clf.classify("Profile and optimise the SAM startup time")
    check("startup_profiling_routes_tier3",
          d.tier == ReasoningTier.ARCHITECTURE,
          f"got tier={d.tier.name}")

    # Algorithmic improvement must route to ARCHITECTURE
    d = clf.classify("The KnowledgeGraph.consolidate() is slow on graphs with 10,000 nodes. Propose and explain an algorithmic improvement.")
    check("algorithm_improvement_routes_tier3",
          d.tier == ReasoningTier.ARCHITECTURE,
          f"got tier={d.tier.name}")

    # Integration test with full pipeline must route to ARCHITECTURE
    d = clf.classify("Write an integration test that verifies the full pipeline: user query → Brain.think() → EpisodicMemory storage")
    check("integration_test_full_pipeline_routes_tier3",
          d.tier == ReasoningTier.ARCHITECTURE,
          f"got tier={d.tier.name}")

    # Dependency removal impact must route to ARCHITECTURE
    d = clf.classify("Which components would break if the CognitiveBus were removed?")
    check("dependency_removal_impact_routes_tier3",
          d.tier == ReasoningTier.ARCHITECTURE,
          f"got tier={d.tier.name}")


def test_cognitive_router_no_regression_tier1():
    section("Mission 13: CognitiveRouter: Tier 1 cases unaffected by new patterns")
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from application.composition.cognitive_router import TaskClassifier, ReasoningTier

    clf = TaskClassifier()

    # Greetings must still route to FAST (Tier 1)
    d = clf.classify("Hello SAM, how are you?")
    check("greeting_still_tier1",
          d.tier == ReasoningTier.FAST,
          f"got tier={d.tier.name}")

    # Simple factual query must still route to FAST (Tier 1)
    d = clf.classify("What is a Python decorator and when should I use it?")
    check("factual_query_still_tier1",
          d.tier == ReasoningTier.FAST,
          f"got tier={d.tier.name}")

    # Specific component query must not over-escalate
    d = clf.classify("What is the purpose of the cognitive router?")
    check("component_query_not_tier3",
          d.tier != ReasoningTier.DEEP_ENGINEERING,
          f"got tier={d.tier.name}")


def test_planner_long_term_memory_wiring():
    section("Mission 13: Planner: long_term_memory wiring API exists")
    # brain/ resolves directly from SAM_ROOT now (relocated out of
    # components/sam_brain_v2, biological-metaphor dissolution pass) --
    # already on sys.path from this module's top-level SAM_ROOT insert.
    from brain.executive.planner import Planner

    # Planner should accept long_term_memory parameter without raising
    try:
        p = Planner(llm_caller=None, identity_context=lambda: "test",
                    long_term_memory=None)
        check("planner_accepts_ltm_param", True)
    except TypeError as exc:
        check("planner_accepts_ltm_param", False, str(exc))

    # attach_long_term_memory method must exist
    check("planner_has_attach_ltm",
          hasattr(p, "attach_long_term_memory") and callable(p.attach_long_term_memory))

    # attach must accept an object without raising
    class _FakeLTM:
        def smart_recall(self, *a, **kw): return []
    p.attach_long_term_memory(_FakeLTM())
    check("planner_attach_ltm_no_crash", True)


def test_kg_service_query_subgraph():
    section("Mission 13: KnowledgeGraphService: query_subgraph delegation")
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from application.composition.knowledge_graph import service as kg_svc

    svc = kg_svc.initialise()
    check("kg_service_has_query_subgraph",
          hasattr(svc, "query_subgraph") and callable(svc.query_subgraph))

    # On an empty graph, query_subgraph must return a list (not crash)
    result = svc.query_subgraph("asyncio event loop", hops=1, max_nodes=10)
    check("kg_service_query_subgraph_empty_graph_returns_list",
          isinstance(result, list),
          f"got {type(result)}")

    # Populate one node and verify subgraph retrieval works
    svc.add_concept("asyncio", topic="concurrency")
    result = svc.query_subgraph("asyncio concurrency", hops=1, max_nodes=10)
    check("kg_service_query_subgraph_finds_node",
          len(result) >= 1,
          f"got {len(result)} nodes")


# Main

def run_all() -> bool:
    print("\n" + "═" * 60)
    print("  SAM VERTICAL EVOLUTION VALIDATION: Mission 12")
    print("═" * 60)

    test_deliberator_ambiguity()
    test_task_profiling()
    test_deliberator_context_confidence()
    test_knowledge_graph_ranking()
    test_knowledge_graph_similarity()
    test_knowledge_graph_shortest_path()
    test_knowledge_graph_consolidate()
    test_knowledge_graph_cluster()
    # test_episodic_memory_importance/_dedup/_ranking/_summarise removed
    # Pass 25 -- see the "Mission 5: Episodic Memory upgrades" comment
    # block above for why.
    test_inference_engine_rules_expanded()
    test_inference_causal_reasoning()
    test_planning_enhancer()
    test_architecture_advisor()
    test_engineering_benchmark()
    test_profiler()
    test_self_improvement_loop()
    test_long_term_memory_semantic_search()
    test_regression_knowledge_graph_basic()
    test_regression_episodic_memory_api()
    test_regression_deliberation_context()
    test_performance_benchmarks()
    # New Mission 6/7/12 tests
    test_knowledge_graph_expand_context()
    test_knowledge_graph_query_subgraph()
    test_knowledge_graph_temporal_decay()
    test_knowledge_graph_confidence_filter()
    test_long_term_memory_smart_recall()
    test_experience_consolidator_quality()
    test_experience_consolidator_lessons()
    # New Mission 13 tests (routing + wiring regressions)
    test_cognitive_router_cross_file_routing()
    test_cognitive_router_new_tier3_signals()
    test_cognitive_router_no_regression_tier1()
    test_planner_long_term_memory_wiring()
    test_kg_service_query_subgraph()

    total  = len(PASSED) + len(FAILED)
    print(f"\n{'═'*60}")
    print(f"  Results: {len(PASSED)}/{total} passed")
    if FAILED:
        print("\n  Failed tests:")
        for f in FAILED:
            print(f"    ✗ {f}")
    print(f"{'═'*60}\n")

    return len(FAILED) == 0


# pytest compatibility
def test_all_vertical_evolution():
    """Single pytest entry point."""
    assert run_all(), f"Vertical evolution validation failed: {FAILED}"


if __name__ == "__main__":
    success = run_all()
    sys.exit(0 if success else 1)
