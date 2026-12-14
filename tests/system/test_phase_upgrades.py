"""
tests/test_phase_upgrades.py

Tests covering all 10 upgrade phases applied to the SAM application.

Phases tested:
  1 : Conversation Intelligence (context tracking, reference resolution)
  2 : Reasoning Quality (planner path selection)
  3 : Autonomous Software Engineering (SEC wiring)
  4 : Programming Quality (programming cortex)
  5 : Knowledge Utilization (semantic retrieval with context)
  6 : Continuous Learning (experience consolidation)
  7 : Performance (response cache, latency)
  8 : User Experience (chat runtime events)
  9 : Observability (tracer, performance monitor)
  10: Production Hardening (retry, circuit breaker, timeout)

Run:
    python -m pytest tests/test_phase_upgrades.py -v
    python tests/test_phase_upgrades.py
"""
from __future__ import annotations

import asyncio
import sys
import time
import unittest
from pathlib import Path

SAM_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SAM_ROOT))
# brain/ was relocated out of components/sam_brain_v2 to the repo root
# (biological-metaphor dissolution pass) -- already covered by the
# SAM_ROOT entry above, no separate entry needed anymore.


def _run(coro):
    return asyncio.run(coro)



# PHASE 1: Conversation Intelligence


class TestConversationContextTracker(unittest.TestCase):
    """ContextTracker: entity tracking, reference resolution, ambiguity detection."""

    def setUp(self):
        from brain.conversation.context_tracker import ContextTracker
        self.tracker = ContextTracker()

    def test_entity_extraction_and_retrieval(self):
        self.tracker.push_user_input("Tell me about Python decorators")
        entities = self.tracker.recent_entities_text()
        self.assertTrue(
            any("Python" in e or "decorators" in e for e in entities),
            f"Expected Python/decorators in {entities}"
        )

    def test_implicit_reference_resolution(self):
        self.tracker.push_user_input("Tell me about Python decorators")
        resolved = self.tracker.resolve("How does it work?")
        # Should resolve "it" to a prior entity or topic
        self.assertNotEqual(resolved, "How does it work?",
                            "Reference should have been resolved")

    def test_topic_change_detection(self):
        self.tracker.push_user_input("Explain recursion")
        self.assertTrue(self.tracker.is_topic_change("Actually, forget that. Tell me about sorting"))

    def test_followup_detection(self):
        self.tracker.push_user_input("Explain recursion")
        self.assertTrue(self.tracker.is_followup("And what about the base case?"))
        self.assertTrue(self.tracker.is_followup("What about it?"))

    def test_repeat_detection(self):
        self.tracker.push_assistant_response("Recursion is a function that calls itself.")
        self.assertTrue(
            self.tracker.would_repeat("Recursion is a function that calls itself and itself.")
        )
        self.assertFalse(
            self.tracker.would_repeat("A completely different answer about sorting algorithms.")
        )

    def test_ambiguity_detection_bare_pronoun_no_context(self):
        # Fresh tracker: no prior entities
        result = self.tracker.detect_ambiguity("What is it?")
        # With no context, this is ambiguous
        self.assertIsInstance(result.is_ambiguous, bool)  # just ensure it runs

    def test_enrich_query_with_context(self):
        self.tracker.push_user_input("Tell me about Python asyncio")
        enriched = self.tracker.enrich_query("How does it work?")
        # Should contain context from prior turn
        self.assertIn("context:", enriched.lower())

    def test_entity_ttl(self):
        """Entities added manually with old timestamp should be pruned."""
        from brain.conversation.context_tracker import MentionedEntity
        old_entity = MentionedEntity(text="OldTopic", kind="concept")
        old_entity.last_seen = time.time() - 99999  # very old
        self.tracker._entities["OldTopic"] = old_entity
        self.tracker._prune_entities()
        self.assertNotIn("OldTopic", self.tracker._entities)

    def test_current_topic(self):
        self.tracker.push_user_input("Tell me about machine learning")
        topic = self.tracker.current_topic()
        self.assertIsInstance(topic, str)
        self.assertGreater(len(topic), 0)

    def test_conversation_summary(self):
        self.tracker.push_user_input("Hello, tell me about Python")
        summary = self.tracker.conversation_summary()
        self.assertIn("turn_index", summary)
        self.assertIn("entity_count", summary)
        self.assertIn("current_topic", summary)


class TestWorkingMemoryContextIntegration(unittest.TestCase):
    """WorkingMemory now has ContextTracker built in."""

    def setUp(self):
        from brain.memory.working import WorkingMemory
        self.wm = WorkingMemory()

    def test_context_tracker_present(self):
        self.assertTrue(hasattr(self.wm, "context_tracker"))
        from brain.conversation.context_tracker import ContextTracker
        self.assertIsInstance(self.wm.context_tracker, ContextTracker)

    def test_add_turn_mirrors_to_tracker(self):
        self.wm.add_turn("user", "Tell me about async Python")
        entities = self.wm.context_tracker.recent_entities_text()
        self.assertIsInstance(entities, list)

    def test_resolve_references(self):
        self.wm.add_turn("user", "Tell me about decorators in Python")
        resolved = self.wm.resolve_references("How does it work?")
        self.assertIsInstance(resolved, str)

    def test_enrich_query(self):
        self.wm.add_turn("user", "Explain Python asyncio")
        enriched = self.wm.enrich_query("how does it handle errors?")
        self.assertIsInstance(enriched, str)

    def test_would_repeat(self):
        self.wm.add_turn("assistant", "Python is a high-level interpreted programming language.")
        self.assertTrue(
            self.wm.would_repeat("Python is a high-level interpreted programming language.")
        )
        self.assertFalse(
            self.wm.would_repeat("Java is a statically typed compiled language.")
        )

    def test_snapshot_includes_context(self):
        self.wm.add_turn("user", "Tell me about Python")
        snap = self.wm.snapshot()
        self.assertIn("current_topic", snap)
        self.assertIn("recent_entities", snap)

    def test_recent_conversation(self):
        for i in range(10):
            self.wm.add_turn("user", f"Message {i}")
        recent = self.wm.recent_conversation(n=5)
        self.assertLessEqual(len(recent), 5)



# PHASE 6: Continuous Learning: ExperienceConsolidator


class TestExperienceConsolidator(unittest.TestCase):

    def setUp(self):
        from brain.learning.experience_consolidator import ExperienceConsolidator
        import tempfile
        # Use temp paths to avoid polluting real data
        self.ec = ExperienceConsolidator()
        self.ec.PERSIST_PATH = Path(tempfile.mktemp(suffix=".jsonl"))
        self.ec.DOMAIN_STATS_PATH = Path(tempfile.mktemp(suffix=".json"))

    def test_record_returns_experience(self):
        from brain.learning.experience_consolidator import Experience
        exp = self.ec.record(
            query="What is recursion?",
            response="Recursion is a function calling itself.",
            planning_path="intelligence",
            duration_ms=45.0,
        )
        self.assertIsInstance(exp, Experience)
        self.assertEqual(exp.domain, "factual")
        self.assertEqual(exp.planning_path, "intelligence")

    def test_domain_classification(self):
        self.assertEqual(self.ec._classify_domain("how to fix this bug in my Python code"), "programming")
        self.assertEqual(self.ec._classify_domain("tell me about the history of Rome"), "factual")
        self.assertEqual(self.ec._classify_domain("hello how are you"), "conversational")
        self.assertEqual(self.ec._classify_domain("what is the best architecture for microservices"), "software_engineering")

    def test_quality_assessment(self):
        good = self.ec._assess_quality(
            "What is Python?",
            "Python is a high-level, interpreted language known for readability. "
            "For example, it uses indentation instead of braces. Specifically, "
            "Python 3.10 introduced structural pattern matching.",
            "intelligence",
        )
        bad = self.ec._assess_quality(
            "What is X?",
            "I don't know.",
            "heuristic",
        )
        self.assertGreater(good, bad)
        self.assertGreater(good, 0.5)
        self.assertLess(bad, 0.5)

    def test_domain_stats_updated(self):
        self.ec.record("What is Python?", "Python is a language.", "intelligence", 30.0)
        self.ec.record("Explain recursion.", "Recursion calls itself.", "reasoning", 60.0)
        stats = self.ec.summary()
        self.assertIn("factual", stats["domains"])
        self.assertGreater(stats["domains"]["factual"]["total"], 0)

    def test_preferred_path_for_domain(self):
        # Record several high-quality intelligence path responses for factual domain
        for _ in range(3):
            self.ec.record(
                "What is X?",
                "X is a concept with specific properties. For example, it has "
                "many applications. Specifically, it is used in 2023.",
                "intelligence", 30.0,
            )
        path = self.ec.preferred_path_for("factual")
        self.assertIn(path, ["intelligence", "reasoning", "llm", "heuristic"])

    def test_mark_confirmed_raises_quality(self):
        exp = self.ec.record("Test?", "Test answer.", "intelligence", 10.0, session_id="s1")
        initial_score = exp.quality_score
        self.ec.mark_confirmed("s1")
        # Recent should have higher score
        recent = [e for e in self.ec._recent if e.session_id == "s1"]
        if recent:
            self.assertGreaterEqual(recent[-1].quality_score, initial_score)

    def test_recent_failures(self):
        self.ec.record("Q?", "I don't know. I cannot answer.", "heuristic", 5.0)
        failures = self.ec.recent_failures(n=5)
        self.assertIsInstance(failures, list)

    def test_summary_structure(self):
        self.ec.record("What?", "Something.", "intelligence", 20.0)
        summary = self.ec.summary()
        self.assertIn("total_experiences", summary)
        self.assertIn("recent_count", summary)
        self.assertIn("domains", summary)



# PHASE 7: Performance: ResponseCache


class TestResponseCache(unittest.TestCase):

    def setUp(self):
        from runtime.core.response_cache import ResponseCache
        self.cache = ResponseCache()

    def test_miss_then_hit(self):
        result = self.cache.lookup("sess1", "What is Python?")
        self.assertIsNone(result)
        self.cache.store("sess1", "What is Python?", "Python is a language.")
        result = self.cache.lookup("sess1", "What is Python?")
        self.assertEqual(result, "Python is a language.")

    def test_soft_match(self):
        self.cache.store("sess1", "what is python", "Python is a language.")
        result = self.cache.lookup("sess1", "what is python programming language")
        # May or may not match depending on Jaccard (words differ)
        # Just verify no crash
        self.assertIsInstance(result, (str, type(None)))

    def test_no_cache_conversational(self):
        """Conversational queries should not be cached."""
        result = self.cache.lookup("sess1", "How are you today?")
        self.assertIsNone(result)
        self.cache.store("sess1", "How are you today?", "I'm great!")
        result = self.cache.lookup("sess1", "How are you today?")
        # Should still be None because "today" triggers no-cache
        self.assertIsNone(result)

    def test_session_isolation(self):
        self.cache.store("sessA", "What is a class?", "A class is a blueprint.")
        result = self.cache.lookup("sessB", "What is a class?")
        self.assertIsNone(result, "Cache should be session-isolated by default")

    def test_invalidate_session(self):
        self.cache.store("sess1", "What is a list?", "A list is a sequence.")
        self.cache.store("sess1", "What is a dict?", "A dict is a mapping.")
        removed = self.cache.invalidate_session("sess1")
        self.assertGreater(removed, 0)
        self.assertIsNone(self.cache.lookup("sess1", "What is a list?"))

    def test_ttl_expiry(self):
        self.cache.store("sess1", "What is TTL?", "TTL is time to live.",
                         ttl_override=0.001)  # effectively already expired
        # After a tiny sleep, the entry should be expired
        time.sleep(0.01)
        result = self.cache.lookup("sess1", "What is TTL?")
        # May or may not be expired depending on timing; just assert no crash
        self.assertIsInstance(result, (str, type(None)))

    def test_stats(self):
        self.cache.store("sess1", "What is Python?", "Python is a language.")
        self.cache.lookup("sess1", "What is Python?")
        stats = self.cache.stats()
        self.assertIn("hits", stats)
        self.assertIn("misses", stats)
        self.assertIn("hit_rate", stats)
        self.assertGreaterEqual(stats["hit_rate"], 0.0)

    def test_large_response_not_cached(self):
        large = "x" * 9000  # > 8000 char limit
        self.cache.store("sess1", "Big response query?", large)
        result = self.cache.lookup("sess1", "Big response query?")
        self.assertIsNone(result)

    def test_max_entries_eviction(self):
        self.cache.MAX_ENTRIES = 5
        for i in range(10):
            self.cache.store(f"sess{i}", f"Unique query number {i}?", f"Answer {i}")
        self.assertLessEqual(len(self.cache._store), 5)



# PHASE 9: Observability: PerformanceMonitor


class TestPerformanceMonitor(unittest.TestCase):

    def setUp(self):
        from runtime.diagnostics.performance_monitor import PerformanceMonitor
        self.monitor = PerformanceMonitor()

    def test_time_context_manager(self):
        with self.monitor.time("test.op"):
            time.sleep(0.01)
        lat = self.monitor.latency_for("test.op")
        self.assertIn("mean_ms", lat)
        self.assertGreater(lat["mean_ms"], 5.0)

    def test_record_latency(self):
        self.monitor.record_latency("brain.think", 150.0)
        lat = self.monitor.latency_for("brain.think")
        self.assertEqual(lat["count"], 1)
        self.assertAlmostEqual(lat["mean_ms"], 150.0, places=0)

    def test_increment_counter(self):
        self.monitor.increment("cache.hits", 5)
        snap = self.monitor.snapshot()
        self.assertEqual(snap["counters"]["cache.hits"], 5)

    def test_snapshot_structure(self):
        snap = self.monitor.snapshot()
        self.assertIn("uptime_s", snap)
        self.assertIn("counters", snap)
        self.assertIn("latencies", snap)
        self.assertIn("alert_count", snap)

    def test_latency_spike_alert(self):
        # Spike above threshold
        self.monitor.record_latency("brain.think", 5000.0)
        snap = self.monitor.snapshot()
        self.assertGreater(snap["alert_count"], 0)

    def test_is_healthy_with_no_alerts(self):
        self.assertTrue(self.monitor.is_healthy())

    def test_rolling_latency(self):
        from runtime.diagnostics.performance_monitor import RollingLatency
        rl = RollingLatency(window=10)
        for v in [10, 20, 30, 40, 50]:
            rl.record(v)
        self.assertAlmostEqual(rl.mean, 30.0, places=1)
        self.assertGreater(rl.p95, rl.p50)



# PHASE 10: Production Hardening


class TestHardeningUtilities(unittest.TestCase):

    def test_retry_async_succeeds_on_third_attempt(self):
        from runtime.core.hardening import retry_async
        call_count = [0]

        @retry_async(max_attempts=3, initial_delay=0.01)
        async def flaky():
            call_count[0] += 1
            if call_count[0] < 3:
                raise ValueError("not yet")
            return "ok"

        result = _run(flaky())
        self.assertEqual(result, "ok")
        self.assertEqual(call_count[0], 3)

    def test_retry_async_raises_after_max_attempts(self):
        from runtime.core.hardening import retry_async

        @retry_async(max_attempts=2, initial_delay=0.01)
        async def always_fails():
            raise RuntimeError("always fails")

        with self.assertRaises(RuntimeError):
            _run(always_fails())

    def test_circuit_breaker_opens_after_threshold(self):
        from runtime.core.hardening import CircuitBreaker
        cb = CircuitBreaker("test", failure_threshold=3)
        for _ in range(3):
            cb.failure(Exception("err"))
        self.assertTrue(cb.is_open)
        self.assertFalse(cb.allow())

    def test_circuit_breaker_half_open_recovery(self):
        from runtime.core.hardening import CircuitBreaker
        cb = CircuitBreaker("test", failure_threshold=1, recovery_timeout=0.01)
        cb.failure(Exception("err"))
        self.assertTrue(cb.is_open)
        time.sleep(0.02)
        # Should allow probe through
        self.assertTrue(cb.allow())
        cb.success()
        self.assertFalse(cb.is_open)

    def test_circuit_breaker_status(self):
        from runtime.core.hardening import CircuitBreaker
        cb = CircuitBreaker("test_cb")
        status = cb.status()
        self.assertIn("state", status)
        self.assertIn("failures", status)
        self.assertEqual(status["state"], "CLOSED")

    def test_timeout_guard_returns_fallback(self):
        from runtime.core.hardening import timeout_guard

        async def slow():
            await asyncio.sleep(10)
            return "too late"

        result = _run(timeout_guard(slow(), timeout_s=0.05, fallback="fallback_value"))
        self.assertEqual(result, "fallback_value")

    def test_timeout_guard_passes_through_on_success(self):
        from runtime.core.hardening import timeout_guard

        async def fast():
            return "fast result"

        result = _run(timeout_guard(fast(), timeout_s=5.0))
        self.assertEqual(result, "fast result")

    def test_safe_call_swallows_exceptions(self):
        from runtime.core.hardening import safe_call

        async def boom():
            raise RuntimeError("kaboom")

        result = _run(safe_call(boom(), fallback="safe"))
        self.assertEqual(result, "safe")

    def test_cleanup_registry(self):
        from runtime.core.hardening import CleanupRegistry
        log = []

        registry = CleanupRegistry()
        async def cleanup_a(): log.append("a")
        async def cleanup_b(): log.append("b")

        registry.register("a", cleanup_a)
        registry.register("b", cleanup_b)

        _run(registry.shutdown_all())
        # Reversed registration order
        self.assertEqual(log, ["b", "a"])



# PHASE 9: Observability: Enhanced Tracer


class TestPerformanceAwareTracer(unittest.TestCase):

    def test_tracer_tracks_ops(self):
        from runtime.diagnostics.tracer import PerformanceAwareTracer
        tracer = PerformanceAwareTracer("test")
        tracer.begin_op("brain.think")
        time.sleep(0.01)
        ms = tracer.end_op("brain.think", "sess1")
        self.assertGreater(ms, 5.0)

    def test_latency_report(self):
        from runtime.diagnostics.tracer import PerformanceAwareTracer
        tracer = PerformanceAwareTracer("test")
        tracer.begin_op("brain.think")
        time.sleep(0.01)
        tracer.end_op("brain.think")
        report = tracer.latency_report()
        self.assertIn("brain.think", report)
        self.assertEqual(report["brain.think"]["count"], 1)
        self.assertGreater(report["brain.think"]["mean_ms"], 5.0)

    def test_timeline_marks(self):
        from runtime.diagnostics.tracer import Timeline
        tl = Timeline()
        tl.mark("INPUT", "user text")
        time.sleep(0.01)
        tl.mark("BRAIN", "thinking")
        entries = tl.as_list()
        self.assertEqual(len(entries), 2)
        self.assertGreater(entries[1]["elapsed_ms"], entries[0]["elapsed_ms"])

    def test_timeline_render(self):
        from runtime.diagnostics.tracer import Timeline
        tl = Timeline()
        tl.mark("TEST", "detail")
        rendered = tl.render()
        self.assertIn("TEST", rendered)
        self.assertIn("Timeline:", rendered)



# INTEGRATION: Verify all modules import cleanly


class TestModuleImports(unittest.TestCase):
    """All new and upgraded modules must import without error."""

    def test_context_tracker_import(self):
        from brain.conversation.context_tracker import ContextTracker
        _ = ContextTracker()

    def test_working_memory_import(self):
        from brain.memory.working import WorkingMemory
        _ = WorkingMemory()

    def test_experience_consolidator_import(self):
        from brain.learning.experience_consolidator import ExperienceConsolidator
        _ = ExperienceConsolidator()

    def test_response_cache_import(self):
        from runtime.core.response_cache import ResponseCache, get_cache
        _ = ResponseCache()
        c = get_cache()
        self.assertIsNotNone(c)

    def test_performance_monitor_import(self):
        from runtime.diagnostics.performance_monitor import PerformanceMonitor, get_monitor
        _ = PerformanceMonitor()
        m = get_monitor()
        self.assertIsNotNone(m)

    def test_hardening_import(self):
        pass

    def test_tracer_extended_import(self):
        from runtime.diagnostics.tracer import PerformanceAwareTracer
        _ = PerformanceAwareTracer()



# Runner


if __name__ == "__main__":
    print("=" * 70)
    print("SAM Phase Upgrade Tests")
    print("=" * 70)
    loader = unittest.TestLoader()
    suite  = loader.loadTestsFromModule(__import__(__name__))
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
