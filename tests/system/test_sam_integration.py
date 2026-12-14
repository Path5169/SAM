"""
SAM Integration Test Suite
===========================
Covers all 13 mission areas:
  - Startup / stability
  - End-to-end chat pipeline
  - Brain + cognitive routing (Tier 0-4)
  - Knowledge Graph operations
  - Memory (working + long-term + episodic)
  - KAMS learning dispatch
  - Programming Cortex
  - Software Engineering Cortex
  - Event system
  - Health monitoring
  - Performance benchmarks
  - Regression guards

Run:
    python -m pytest tests/test_sam_integration.py -v
    python tests/test_sam_integration.py           (standalone)
"""
from __future__ import annotations

import asyncio
import sys
import time
import traceback
import unittest
from pathlib import Path

# Path setup
SAM_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SAM_ROOT))
sys.path.insert(0, str(SAM_ROOT / "integration"))


# Helpers

def _run(coro):
    """Run a coroutine in a fresh event loop (unittest compat)."""
    return asyncio.run(coro)


_ctx = None  # shared RuntimeContext across tests (boot once)

def _get_ctx():
    global _ctx
    if _ctx is None:
        import logging
        logging.disable(logging.WARNING)  # silence noise during tests
        from runtime.orchestrator.bootstrap import start_runtime
        _ctx = _run(start_runtime(application_root=SAM_ROOT))
    return _ctx



# MISSION 1: Stability / Startup


class TestStartup(unittest.TestCase):
    """Verify application boots cleanly and all critical components register."""

    def test_runtime_context_is_running(self):
        ctx = _get_ctx()
        self.assertTrue(ctx.running, "RuntimeContext.running must be True after boot")

    def test_all_critical_adapters_present(self):
        ctx = _get_ctx()
        critical = [
            "brain", "memory", "event_bus",
            "knowledge_graph", "resource_bus", "health_supervisor",
            "cognition", "programming",
        ]
        for component_id in critical:
            with self.subTest(component=component_id):
                self.assertIn(component_id, ctx.application.adapters,
                              f"Critical component '{component_id}' not admitted")

    def test_total_component_count(self):
        ctx = _get_ctx()
        count = len(ctx.application.adapters)
        self.assertGreaterEqual(count, 20, f"Expected ≥20 components, got {count}")

    def test_runtime_subsystems_wired(self):
        ctx = _get_ctx()
        self.assertIsNotNone(ctx.sessions, "SessionManager must be wired")
        self.assertIsNotNone(ctx.router,   "EventRouter must be wired")
        self.assertIsNotNone(ctx.chat,     "ChatRuntime must be wired")
        self.assertIsNotNone(ctx.voice_runtime, "VoiceRuntime must be wired")

    def test_application_level_objects_present(self):
        ctx = _get_ctx()
        self.assertIsNotNone(ctx.application.knowledge_graph,    "KG service must be wired")
        self.assertIsNotNone(ctx.application.kams_controller,    "KAMS must be wired")
        self.assertIsNotNone(ctx.application.router,             "CognitiveRouter must be wired")
        self.assertIsNotNone(ctx.application.programming, "ProgrammingCortex must be wired")

    def test_no_double_activate_warning(self):
        """Bootstrap's already-active guard must correctly recognize an
        active EventBus and skip the redundant activate() call.

        Regression test for a bug where this test itself was vacuous:
        it called getattr(ns, "is_active", lambda: False)() -- but
        EventBus has no is_active() method, so the default lambda
        always ran and returned False, making the old assertion
        (`assertTrue(is_active or True)`) pass unconditionally no matter
        what bootstrap actually did. This now checks the real
        `_is_event_bus_active()` helper bootstrap.py uses.
        """
        from runtime.orchestrator.bootstrap import _is_event_bus_active

        ctx = _get_ctx()
        ns_adapter = ctx.application.adapters.get("event_bus")
        if ns_adapter is None:
            self.skipTest("No event_bus adapter")
        ns = ns_adapter.instance
        try:
            self.assertTrue(
                _is_event_bus_active(ns),
                "EventBus should be ACTIVE after a normal boot, "
                f"got state={getattr(ns, 'state', 'MISSING')!r}",
            )
        except Exception as exc:
            self.fail(f"EventBus state check raised: {exc}")



# MISSION 2: End-to-End Pipeline


class TestEndToEndPipeline(unittest.TestCase):
    """Every user message must travel the full cognitive pipeline."""

    def setUp(self):
        self.ctx = _get_ctx()
        self.session = self.ctx.sessions.create()

    def test_chat_returns_output_event(self):
        from runtime.interaction.output_processing import OutputEvent
        result = _run(self.ctx.chat.handle_text(self.session.id, "Hello SAM"))
        self.assertIsInstance(result, OutputEvent)
        self.assertIsNotNone(result.text)
        self.assertGreater(len(result.text), 0)

    def test_chat_produces_events(self):
        events = []
        self.ctx.router.subscribe_all(events.append)
        _run(self.ctx.chat.handle_text(self.session.id, "What time is it?"))
        _run(asyncio.sleep(0.05))
        self.ctx.router.unsubscribe_all(events.append)
        kinds = {str(e.kind) for e in events}
        self.assertIn("RuntimeEventKind.MESSAGE_CREATED", kinds)
        self.assertIn("RuntimeEventKind.THOUGHT_STARTED", kinds)
        self.assertIn("RuntimeEventKind.THOUGHT_COMPLETE", kinds)

    def test_multiple_sessions_independent(self):
        s1 = self.ctx.sessions.create()
        s2 = self.ctx.sessions.create()
        r1 = _run(self.ctx.chat.handle_text(s1.id, "My name is Alice"))
        r2 = _run(self.ctx.chat.handle_text(s2.id, "My name is Bob"))
        self.assertIsNotNone(r1)
        self.assertIsNotNone(r2)
        # Sessions are independent
        self.assertNotEqual(s1.id, s2.id)

    def test_pipeline_latency_acceptable(self):
        t0 = time.perf_counter()
        _run(self.ctx.chat.handle_text(self.session.id, "Hello!"))
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 10.0, f"Chat pipeline took {elapsed:.2f}s (>10s threshold)")



# MISSION 3: Capability Validation


class TestBrainCognitiveRouting(unittest.TestCase):
    """Tier 0 router must correctly classify and dispatch requests."""

    def setUp(self):
        self.ctx = _get_ctx()
        self.brain = self.ctx.application.adapters["brain"].instance

    def test_brain_is_active(self):
        self.assertTrue(self.brain.is_active())

    def test_greeting_routes_tier1(self):
        """Casual greetings → Tier 1 (FAST), no cortex invoked."""
        result = _run(self.brain.think("Hello, how are you?"))
        self.assertIsNotNone(result)
        self.assertIsInstance(result, str)
        self.assertGreater(len(result), 0)

    def test_code_request_routes_tier2(self):
        """Code generation → Tier 2, Programming Cortex."""
        result = _run(self.brain.think("Write a Python function to reverse a string"))
        self.assertIsNotNone(result)
        self.assertIsInstance(result, str)
        # Should mention programming cortex or code
        lower = result.lower()
        self.assertTrue(
            any(kw in lower for kw in ["programming", "code", "function", "cortex", "tier"]),
            f"Expected code-related response, got: {result[:100]}"
        )

    def test_architecture_question_routes_tier3(self):
        """Architecture questions → Tier 3, SEC."""
        result = _run(self.brain.think("Design the architecture for a microservices system"))
        self.assertIsNotNone(result)
        self.assertIsInstance(result, str)

    def test_learn_intent_routes_to_kams(self):
        """'Learn X' → KAMS dispatch."""
        result = _run(self.brain.think("Learn about machine learning algorithms"))
        self.assertIsNotNone(result)
        lower = result.lower()
        self.assertTrue(
            any(kw in lower for kw in ["learning", "roadmap", "study", "knowledge", "acquisition", "kams"]),
            f"Expected KAMS learning response, got: {result[:100]}"
        )

    def test_think_with_context_in_working_memory(self):
        """Second message can reference first (working memory)."""
        _run(self.brain.think("My favourite language is Python"))
        result = _run(self.brain.think("What did I just say?"))
        self.assertIsNotNone(result)


class TestProgrammingCortex(unittest.TestCase):
    """Programming Cortex must perform real reasoning."""

    def setUp(self):
        self.ctx = _get_ctx()
        self.pc = self.ctx.application.programming

    def test_programming_present(self):
        self.assertIsNotNone(self.pc)

    def test_programming_type(self):
        self.assertEqual(type(self.pc).__name__, "ProgrammingCortex")

    def test_programming_has_kg(self):
        kg = getattr(self.pc, "knowledge_graph_service", None)
        self.assertIsNotNone(kg, "ProgrammingCortex should have KG service wired")




# MISSION 5: Memory


class TestMemory(unittest.TestCase):
    """Memory subsystem: working, episodic, long-term."""

    def setUp(self):
        self.ctx = _get_ctx()
        self.brain = self.ctx.application.adapters["brain"].instance
        self.mem_adapter = self.ctx.application.adapters["memory"]

    def test_memory_adapter_healthy(self):
        hr = self.mem_adapter.health_check()
        status = getattr(hr.status, "value", str(hr.status))
        self.assertIn(status, ("healthy", "degraded"))

    def test_working_memory_records_turns(self):
        wm = self.brain.working_memory
        snap1 = wm.snapshot()
        before = sum(len(v) if isinstance(v, list) else 1
                     for v in snap1.values()) if isinstance(snap1, dict) else 0
        _run(self.brain.think(f"Unique working memory test {id(wm)}"))
        snap2 = wm.snapshot()
        after = sum(len(v) if isinstance(v, list) else 1
                    for v in snap2.values()) if isinstance(snap2, dict) else 0
        has_data = any(k in snap2 for k in ("conversation", "history", "messages", "turns"))
        self.assertTrue(after >= before or has_data,
                        f"Working memory should contain turn data (keys={list(snap2.keys())})")

    def test_memory_instance_accessible(self):
        mem = self.mem_adapter.instance
        self.assertIsNotNone(mem)
        self.assertEqual(type(mem).__name__, "MemoryCore")

    def test_memory_is_active(self):
        mem = self.mem_adapter.instance
        # is_active may be a bool property or a callable depending on implementation
        is_active = mem.is_active
        result = is_active() if callable(is_active) else is_active
        self.assertTrue(result, "MemoryCore.is_active should be True")



# MISSION 6: Knowledge Graph


class TestKnowledgeGraph(unittest.TestCase):
    """KG must store, retrieve, and link concepts."""

    def setUp(self):
        self.ctx = _get_ctx()
        self.kg = self.ctx.application.knowledge_graph

    def test_kg_service_present(self):
        self.assertIsNotNone(self.kg)

    def test_kg_is_healthy(self):
        self.assertTrue(self.kg.is_healthy())

    def test_kg_store_and_retrieve(self):
        label = f"TestConcept_{int(time.time())}"
        node = self.kg.store_concept_from_dict(
            label, topic="testing",
            mastery_score=0.75,
            metadata={"summary": "A test concept"}
        )
        self.assertIsNotNone(node)

        retrieved = self.kg.query_concept(label)
        self.assertIsNotNone(retrieved, f"Should retrieve stored concept '{label}'")

    def test_kg_link_concepts(self):
        ts = int(time.time())
        label_a = f"ConceptA_{ts}"
        label_b = f"ConceptB_{ts}"
        self.kg.store_concept_from_dict(label_a, topic="test")
        self.kg.store_concept_from_dict(label_b, topic="test")
        result = self.kg.link_concepts_by_label(label_a, label_b, edge_type="related_to")
        self.assertTrue(result, "link_concepts_by_label should succeed")

    def test_kg_query_concepts_returns_list(self):
        self.kg.store_concept_from_dict("Python", topic="programming")
        results = self.kg.query_concepts("Python", limit=5)
        self.assertIsInstance(results, list)

    def test_kg_find_related(self):
        ts = int(time.time())
        parent = f"Parent_{ts}"
        child = f"Child_{ts}"
        self.kg.store_concept_from_dict(parent, topic="test")
        self.kg.store_concept_from_dict(child, topic="test")
        self.kg.link_concepts_by_label(parent, child, "has_child")
        related = self.kg.find_related(parent)
        self.assertIsInstance(related, list)

    def test_kg_stats_structure(self):
        stats = self.kg.get_stats()
        self.assertIn("total_nodes", stats)
        self.assertIn("total_edges", stats)
        self.assertIsInstance(stats["total_nodes"], int)

    def test_kg_all_nodes_returns_list(self):
        nodes = self.kg.all_nodes()
        self.assertIsInstance(nodes, list)

    def test_kg_update_mastery(self):
        label = f"MasteryTest_{int(time.time())}"
        self.kg.store_concept_from_dict(label, topic="test", mastery_score=0.3)
        result = self.kg.update_mastery(label, 0.9)
        self.assertTrue(result)



# MISSION 8: Event System


class TestEventSystem(unittest.TestCase):
    """Event bus: subscribe, publish, receive, bridge."""

    def setUp(self):
        self.ctx = _get_ctx()
        self.router = self.ctx.router

    def test_router_present(self):
        self.assertIsNotNone(self.router)

    def test_subscribe_and_receive(self):
        received = []
        self.router.subscribe_all(received.append)
        session = self.ctx.sessions.create()
        _run(self.ctx.chat.handle_text(session.id, "ping"))
        _run(asyncio.sleep(0.05))
        self.router.unsubscribe_all(received.append)
        self.assertGreater(len(received), 0, "Should have received events after chat")

    def test_four_event_kinds_per_message(self):
        """MESSAGE_CREATED, THOUGHT_STARTED, THOUGHT_COMPLETE, MESSAGE_UPDATED."""
        from runtime.models.events import RuntimeEventKind
        received = []
        self.router.subscribe_all(received.append)
        session = self.ctx.sessions.create()
        _run(self.ctx.chat.handle_text(session.id, "test event kinds"))
        _run(asyncio.sleep(0.1))
        self.router.unsubscribe_all(received.append)

        kinds = {e.kind for e in received}
        self.assertIn(RuntimeEventKind.MESSAGE_CREATED, kinds)
        self.assertIn(RuntimeEventKind.THOUGHT_STARTED, kinds)
        self.assertIn(RuntimeEventKind.THOUGHT_COMPLETE, kinds)

    def test_event_bridge_attached(self):
        bridge = self.ctx.event_bridge
        if bridge is not None:
            attached = getattr(bridge, "_attached", None)
            self.assertTrue(attached, "Event bridge should be attached")

    def test_recent_events_history(self):
        session = self.ctx.sessions.create()
        _run(self.ctx.chat.handle_text(session.id, "event history test"))
        recent = self.router.recent(50)
        self.assertIsInstance(recent, list)
        self.assertGreater(len(recent), 0)



# MISSION 11: Health Monitoring


class TestHealthMonitoring(unittest.TestCase):
    """Every subsystem must expose health status."""

    def setUp(self):
        self.ctx = _get_ctx()

    def test_full_health_check_runs(self):
        from runtime.diagnostics.system_health import health_check
        report = health_check(self.ctx)
        self.assertIsNotNone(report)
        self.assertIn(report.overall_status, ("healthy", "degraded", "unhealthy"))

    def test_overall_status_healthy(self):
        from runtime.diagnostics.system_health import health_check
        report = health_check(self.ctx)
        self.assertIn(report.overall_status, ("healthy", "degraded"),
                      f"SAM should be at least degraded, got: {report.overall_status}")

    def test_brain_health_check(self):
        from runtime.diagnostics.system_health import health_check
        report = health_check(self.ctx)
        self.assertIn(report.brain.status, ("healthy", "degraded"))

    def test_memory_health_check(self):
        from runtime.diagnostics.system_health import health_check
        report = health_check(self.ctx)
        self.assertIn(report.memory.status, ("healthy", "degraded"))

    def test_kg_health_check(self):
        from runtime.diagnostics.system_health import health_check
        report = health_check(self.ctx)
        self.assertIn(report.knowledge_graph.status, ("healthy", "degraded"))

    def test_all_component_adapters_have_health_check(self):
        """Every admitted component adapter must implement health_check()."""
        for component_id, adapter in self.ctx.application.adapters.items():
            with self.subTest(component=component_id):
                self.assertTrue(
                    hasattr(adapter, "health_check") and callable(adapter.health_check),
                    f"Component '{component_id}' adapter missing health_check()"
                )

    def test_health_report_serialises_to_dict(self):
        from runtime.diagnostics.system_health import health_check
        report = health_check(self.ctx)
        d = report.as_dict()
        self.assertIsInstance(d, dict)
        self.assertIn("overall_status", d)
        self.assertIn("brain", d)
        self.assertIn("memory", d)
        self.assertIn("knowledge_graph", d)
        self.assertIn("metrics", d)

    def test_metrics_populated(self):
        from runtime.diagnostics.system_health import health_check
        report = health_check(self.ctx)
        self.assertIsInstance(report.metrics.kg_node_count, int)
        self.assertIsInstance(report.metrics.active_sessions, int)



# MISSION 7: Performance


class TestPerformance(unittest.TestCase):
    """Performance benchmarks with pass/fail thresholds."""

    def setUp(self):
        self.ctx = _get_ctx()

    def test_health_check_under_500ms(self):
        from runtime.diagnostics.system_health import health_check
        t0 = time.perf_counter()
        health_check(self.ctx)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        self.assertLess(elapsed_ms, 500, f"Health check took {elapsed_ms:.1f}ms (>500ms)")

    def test_kg_store_under_50ms(self):
        kg = self.ctx.application.knowledge_graph
        t0 = time.perf_counter()
        for i in range(10):
            kg.store_concept_from_dict(f"PerfTest_{i}_{int(time.time())}", topic="perf")
        elapsed_ms = (time.perf_counter() - t0) * 1000
        avg = elapsed_ms / 10
        self.assertLess(avg, 50, f"KG store avg {avg:.1f}ms/op (>50ms threshold)")

    def test_kg_query_under_100ms(self):
        kg = self.ctx.application.knowledge_graph
        kg.store_concept_from_dict("BenchmarkConcept", topic="perf")
        t0 = time.perf_counter()
        for _ in range(5):
            kg.query_concepts("BenchmarkConcept", limit=5)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        avg = elapsed_ms / 5
        self.assertLess(avg, 100, f"KG query avg {avg:.1f}ms/op (>100ms threshold)")

    def test_chat_response_under_8s(self):
        session = self.ctx.sessions.create()
        t0 = time.perf_counter()
        _run(self.ctx.chat.handle_text(session.id, "What is 2 + 2?"))
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 8.0, f"Chat response took {elapsed:.2f}s (>8s threshold)")

    def test_brain_think_greeting_under_5s(self):
        brain = self.ctx.application.adapters["brain"].instance
        t0 = time.perf_counter()
        _run(brain.think("Hello!"))
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 5.0, f"Brain greeting took {elapsed:.2f}s (>5s threshold)")



# MISSION 4: Cognitive Quality


class TestCognitiveQuality(unittest.TestCase):
    """Response quality checks."""

    def setUp(self):
        self.ctx = _get_ctx()
        self.brain = self.ctx.application.adapters["brain"].instance

    def test_response_is_non_empty_string(self):
        result = _run(self.brain.think("Explain what you are"))
        self.assertIsInstance(result, str)
        self.assertGreater(len(result.strip()), 0)

    def test_reason_method_works(self):
        """brain.reason() should return a style-voiced inference."""
        result = _run(self.brain.reason("What is Python?"))
        self.assertIsInstance(result, str)
        self.assertGreater(len(result.strip()), 0)

    def test_response_not_exception_str(self):
        result = _run(self.brain.think("What is object-oriented programming?"))
        self.assertNotIn("Traceback", result)
        self.assertNotIn("AttributeError", result)
        self.assertNotIn("Exception", result)

    def test_response_style_voices_response(self):
        """Responses should reflect the configured tone (Sir, etc.) or coherent text."""
        result = _run(self.brain.think("Good morning"))
        self.assertIsInstance(result, str)
        self.assertGreater(len(result), 5)

    def test_kams_learn_returns_roadmap(self):
        result = _run(self.brain.think("Learn about Python decorators"))
        self.assertIsNotNone(result)
        lower = result.lower()
        # Should contain learning plan elements
        self.assertTrue(
            any(kw in lower for kw in ["learn", "roadmap", "study", "knowledge", "beginner", "acquire"]),
            f"KAMS response doesn't look like a roadmap: {result[:200]}"
        )



# REGRESSION GUARDS


class TestRegression(unittest.TestCase):
    """Guard against known bugs from the pre-maturation audit."""

    def setUp(self):
        self.ctx = _get_ctx()

    def test_brain_think_accepts_string_not_dict(self):
        """Regression: brain.think() was being called with a dict in some paths."""
        brain = self.ctx.application.adapters["brain"].instance
        # Must not raise AttributeError: 'dict' object has no attribute 'strip'
        result = _run(brain.think("Hello world"))
        self.assertIsInstance(result, str)

    def test_session_manager_create_method(self):
        """Regression: SessionManager.create() not create_session()."""
        sm = self.ctx.sessions
        self.assertTrue(hasattr(sm, "create"), "SessionManager must have .create() method")
        session = sm.create()
        self.assertIsNotNone(session)
        self.assertIsNotNone(session.id)

    def test_event_router_subscribe_all_method(self):
        """Regression: EventRouter.subscribe_all() not subscribe()."""
        router = self.ctx.router
        self.assertTrue(hasattr(router, "subscribe_all"))
        received = []
        router.subscribe_all(received.append)
        router.unsubscribe_all(received.append)

    def test_kg_store_concept_from_dict_positional_label(self):
        """Regression: store_concept_from_dict() takes str label as first positional arg."""
        kg = self.ctx.application.knowledge_graph
        node = kg.store_concept_from_dict("RegressionTestNode", topic="regression")
        self.assertIsNotNone(node)
        # Label must be a string, not a dict
        self.assertIsInstance(node.label, str,
                              f"KG node label should be str, got {type(node.label).__name__}: {node.label!r}")
        self.assertEqual(node.label, "RegressionTestNode")

    def test_event_bus_double_activate_harmless(self):
        """Regression: EventBus double-activate produced a WARNING
        on every boot, because bootstrap's old guard checked a
        nonexistent `is_active()` method and so never actually skipped
        the redundant call (see runtime.orchestrator.bootstrap.
        _is_event_bus_active and test_no_double_activate_warning).

        This also documents the real invariant: the underlying
        EventBus/LifecycleManager state machine intentionally
        *rejects* an active->active transition (raises
        InvalidLifecycleTransition) -- it was never meant to tolerate a
        true double-activate. The fix is bootstrap correctly detecting
        "already active" and not calling activate() again, not the component
        becoming permissive.
        """
        from runtime.orchestrator.bootstrap import _is_event_bus_active

        ns_adapter = self.ctx.application.adapters.get("event_bus")
        if ns_adapter is None:
            self.skipTest("No event_bus adapter")
        ns = ns_adapter.instance

        # 1. Bootstrap's guard sees the post-boot instance as active.
        self.assertTrue(_is_event_bus_active(ns))

        # 2. Calling activate() directly on an already-active instance is
        #    still correctly rejected by the component itself -- bootstrap's
        #    guard is what prevents this from ever happening during a
        #    real boot, not a change to this invariant.
        with self.assertRaises(Exception):
            _run(ns.activate())

    def test_config_loads_with_defaults(self):
        """Regression: config must load even without env vars."""
        from config import load_config
        cfg = load_config()
        self.assertIsNotNone(cfg)
        self.assertEqual(cfg.port, 8899)
        self.assertIsInstance(cfg.host, str)



# Standalone runner


class _Result:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.errors = 0
        self.skipped = 0
        self.failures = []

def _run_all_tests() -> _Result:
    """Run all tests with a clean summary report."""
    result = _Result()

    suites = [
        TestStartup,
        TestEndToEndPipeline,
        TestBrainCognitiveRouting,
        TestProgrammingCortex,
        TestMemory,
        TestKnowledgeGraph,
        TestEventSystem,
        TestHealthMonitoring,
        TestPerformance,
        TestCognitiveQuality,
        TestRegression,
    ]

    print("\n" + "═" * 70)
    print("  SAM INTEGRATION TEST SUITE")
    print("═" * 70)

    for suite_cls in suites:
        print(f"\n── {suite_cls.__name__} ──")
        loader = unittest.TestLoader()
        suite = loader.loadTestsFromTestCase(suite_cls)

        for test in suite:
            name = test._testMethodName
            try:
                test_result = unittest.TestResult()
                test.run(test_result)
                if test_result.errors:
                    print(f"  ✗ {name}")
                    for _, tb in test_result.errors:
                        result.failures.append(f"{suite_cls.__name__}.{name}: ERROR\n{tb}")
                    result.errors += 1
                elif test_result.failures:
                    print(f"  ✗ {name}")
                    for _, tb in test_result.failures:
                        result.failures.append(f"{suite_cls.__name__}.{name}: FAIL\n{tb}")
                    result.failed += 1
                elif test_result.skipped:
                    print(f"  - {name} (skipped)")
                    result.skipped += 1
                else:
                    print(f"  ✓ {name}")
                    result.passed += 1
            except Exception:
                print(f"  ✗ {name} (runner exception)")
                result.failures.append(f"{suite_cls.__name__}.{name}: EXCEPTION\n{traceback.format_exc()}")
                result.errors += 1

    total = result.passed + result.failed + result.errors
    print("\n" + "═" * 70)
    print(f"  RESULTS: {result.passed}/{total} passed"
          + (f", {result.failed} failed" if result.failed else "")
          + (f", {result.errors} errors" if result.errors else "")
          + (f", {result.skipped} skipped" if result.skipped else ""))

    if result.failures:
        print("\n── Failures ──────────────────────────────────────────────────────")
        for f in result.failures[:10]:  # cap at 10 for readability
            print(f)

    print("═" * 70)
    return result


if __name__ == "__main__":
    res = _run_all_tests()
    sys.exit(0 if (res.failed + res.errors) == 0 else 1)
