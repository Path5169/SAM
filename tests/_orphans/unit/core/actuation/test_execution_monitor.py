"""Tests for ExecutionMonitor: thread-safe execution tracking."""

import threading
import time
from datetime import datetime, timezone

import pytest

from actuation.core.action import Action, ActionStatus, ActionType
from actuation.core.result import ExecutionResult
from actuation.monitoring.execution_monitor import ExecutionMonitor


@pytest.fixture
def monitor() -> ExecutionMonitor:
    return ExecutionMonitor(max_history=200)


def _action(action_type: ActionType = ActionType.CREATE_FILE) -> Action:
    return Action(action_type=action_type, params={"path": "/tmp/test.txt"})


def _success(action: Action) -> ExecutionResult:
    return ExecutionResult.success(
        action_id=action.action_id,
        output="done",
        started_at=datetime.now(timezone.utc),
    )


def _failure(action: Action, error: str = "boom") -> ExecutionResult:
    return ExecutionResult.failure(
        action_id=action.action_id,
        error=error,
        error_type="RuntimeError",
        started_at=datetime.now(timezone.utc),
    )


class TestBasicRecording:
    def test_empty_monitor_has_zero_total(self, monitor):
        assert monitor.total_executed() == 0

    def test_record_start_adds_to_in_flight(self, monitor):
        a = _action()
        monitor.record_start(a)
        in_flight = monitor.in_flight()
        assert any(r.action_id == a.action_id for r in in_flight)

    def test_record_result_removes_from_in_flight(self, monitor):
        a = _action()
        monitor.record_start(a)
        monitor.record_result(_success(a))
        in_flight = monitor.in_flight()
        assert not any(r.action_id == a.action_id for r in in_flight)

    def test_record_result_increments_total(self, monitor):
        a = _action()
        monitor.record_start(a)
        monitor.record_result(_success(a))
        assert monitor.total_executed() == 1

    def test_multiple_results_counted(self, monitor):
        for _ in range(5):
            a = _action()
            monitor.record_start(a)
            monitor.record_result(_success(a))
        assert monitor.total_executed() == 5

    def test_recent_returns_last_n(self, monitor):
        for _ in range(10):
            a = _action()
            monitor.record_start(a)
            monitor.record_result(_success(a))
        assert len(monitor.recent(3)) == 3

    def test_recent_default_100(self, monitor):
        for _ in range(10):
            a = _action()
            monitor.record_start(a)
            monitor.record_result(_success(a))
        assert len(monitor.recent()) == 10


class TestSuccessRateAndDuration:
    def test_all_success_rate_is_1(self, monitor):
        for _ in range(5):
            a = _action()
            monitor.record_start(a)
            monitor.record_result(_success(a))
        assert monitor.success_rate() == 1.0

    def test_all_failure_rate_is_0(self, monitor):
        for _ in range(3):
            a = _action()
            monitor.record_start(a)
            monitor.record_result(_failure(a))
        assert monitor.success_rate() == 0.0

    def test_mixed_rate(self, monitor):
        for _ in range(2):
            a = _action()
            monitor.record_start(a)
            monitor.record_result(_success(a))
        for _ in range(2):
            a = _action()
            monitor.record_start(a)
            monitor.record_result(_failure(a))
        assert monitor.success_rate() == 0.5

    def test_empty_success_rate_is_0(self, monitor):
        assert monitor.success_rate() == 0.0

    def test_average_duration_none_when_empty(self, monitor):
        assert monitor.average_duration_ms() is None

    def test_average_duration_positive(self, monitor):
        a = _action()
        monitor.record_start(a)
        time.sleep(0.01)
        monitor.record_result(_success(a))
        avg = monitor.average_duration_ms()
        assert avg is not None
        assert avg > 0


class TestFailuresQuery:
    def test_failures_only_returns_failed(self, monitor):
        a1 = _action()
        monitor.record_start(a1)
        monitor.record_result(_success(a1))

        a2 = _action()
        monitor.record_start(a2)
        monitor.record_result(_failure(a2))

        failures = monitor.failures()
        assert len(failures) == 1
        assert failures[0].action_id == a2.action_id

    def test_failures_limit_respected(self, monitor):
        for _ in range(10):
            a = _action()
            monitor.record_start(a)
            monitor.record_result(_failure(a))
        assert len(monitor.failures(limit=5)) == 5


class TestCountsAggregates:
    def test_counts_by_status(self, monitor):
        for _ in range(3):
            a = _action()
            monitor.record_start(a)
            monitor.record_result(_success(a))
        for _ in range(2):
            a = _action()
            monitor.record_start(a)
            monitor.record_result(_failure(a))
        counts = monitor.counts_by_status()
        assert counts.get(ActionStatus.SUCCEEDED) == 3
        assert counts.get(ActionStatus.FAILED) == 2

    def test_counts_by_action_type(self, monitor):
        for _ in range(4):
            a = _action(ActionType.CREATE_FILE)
            monitor.record_start(a)
            monitor.record_result(_success(a))
        a = _action(ActionType.DELETE_FILE)
        monitor.record_start(a)
        monitor.record_result(_success(a))
        counts = monitor.counts_by_action_type()
        assert counts.get(ActionType.CREATE_FILE) == 4
        assert counts.get(ActionType.DELETE_FILE) == 1


class TestClear:
    def test_clear_resets_all(self, monitor):
        a = _action()
        monitor.record_start(a)
        monitor.record_result(_success(a))
        monitor.clear()
        assert monitor.total_executed() == 0
        assert monitor.in_flight() == []


class TestConcurrency:
    def test_concurrent_writes_are_safe(self):
        # Needs its own monitor: the shared `monitor` fixture caps history
        # at 200, but this test writes 500 records (10 threads x 50) to
        # prove concurrent writes aren't lost/corrupted -- a 200-slot ring
        # buffer would legitimately evict 300 of them regardless of thread
        # safety, which isn't what this test is checking.
        monitor = ExecutionMonitor(max_history=500)
        results: list[Exception] = []

        def worker():
            try:
                for _ in range(50):
                    a = _action()
                    monitor.record_start(a)
                    monitor.record_result(_success(a))
            except Exception as e:
                results.append(e)

        threads = [threading.Thread(target=worker) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert results == [], f"Thread errors: {results}"
        assert monitor.total_executed() == 500
