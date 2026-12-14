from __future__ import annotations

import asyncio
import time

from scheduler.runner import BackgroundResearchScheduler, SchedulerConfig


class FakeKAMS:
    """Stand-in for KAMSController.learn -- records calls, never touches
    the network. Mirrors how the KAMS audit isolated extraction/memory
    from the unreachable web-fetch layer: prove the Scheduler's own logic
    independent of what it eventually calls.
    """

    def __init__(self, fail_on: set[str] | None = None) -> None:
        self.calls: list[str] = []
        self._fail_on = fail_on or set()

    async def learn(self, topic: str) -> str:
        self.calls.append(topic)
        if topic in self._fail_on:
            raise RuntimeError(f"simulated failure researching {topic}")
        return f"Learned about {topic}"


def _run(coro):
    return asyncio.run(coro)


# tick_once: the core unit under test, no real loop/sleep involved

def test_tick_once_runs_when_all_conditions_favorable():
    """CPU/battery are pinned via the injectable getters, not read from
    this machine's real ambient state -- cpu_percent(interval=None)
    reflects whatever this test process has been doing since the last
    call, which is real signal in production but noise for a test that
    wants to assert on a specific favorable condition.
    """
    fake = FakeKAMS()
    scheduler = BackgroundResearchScheduler(
        learn_callable=fake.learn,
        config=SchedulerConfig(topics=["Rust", "Three.js"]),
        last_active_at_getter=lambda: time.time() - 999,  # long idle
        cpu_percent_getter=lambda: 5.0,
        battery_getter=lambda: (None, None),
    )
    result = _run(scheduler.tick_once())
    assert result["ran"] is True
    assert result["topic"] in ("Rust", "Three.js")
    assert fake.calls == [result["topic"]]


def test_tick_once_suppressed_when_user_recently_active():
    fake = FakeKAMS()
    scheduler = BackgroundResearchScheduler(
        learn_callable=fake.learn,
        config=SchedulerConfig(topics=["Rust"]),
        last_active_at_getter=lambda: time.time(),  # active right now
    )
    result = _run(scheduler.tick_once())
    assert result["ran"] is False
    assert fake.calls == []


def test_tick_once_no_topics_configured():
    fake = FakeKAMS()
    scheduler = BackgroundResearchScheduler(
        learn_callable=fake.learn,
        config=SchedulerConfig(topics=()),
        last_active_at_getter=lambda: time.time() - 999,
    )
    result = _run(scheduler.tick_once())
    assert result["ran"] is False
    assert fake.calls == []


def test_tick_once_suppressed_while_application_sleeping():
    fake = FakeKAMS()
    scheduler = BackgroundResearchScheduler(
        learn_callable=fake.learn,
        config=SchedulerConfig(topics=["Rust"]),
        last_active_at_getter=lambda: time.time() - 999,
        is_sleeping_getter=lambda: True,
    )
    result = _run(scheduler.tick_once())
    assert result["ran"] is False
    assert fake.calls == []


def test_tick_once_a_failed_learn_call_does_not_raise():
    """A failed learn() must be reported in the result dict, not raised --
    the whole point of tick_once() returning a structured result instead
    of None/exception. CPU/battery pinned favorable so the veto under
    test is unambiguously the learn() failure, not an unrelated policy
    veto from this machine's real ambient load."""
    fake = FakeKAMS(fail_on={"Rust"})
    scheduler = BackgroundResearchScheduler(
        learn_callable=fake.learn,
        config=SchedulerConfig(topics=["Rust"]),
        last_active_at_getter=lambda: time.time() - 999,
        cpu_percent_getter=lambda: 5.0,
        battery_getter=lambda: (None, None),
    )
    result = _run(scheduler.tick_once())
    assert result["ran"] is False
    assert "raised" in result["reason"]
    assert fake.calls == ["Rust"]  # it was attempted


def test_tick_once_round_robins_and_does_not_repeat_within_process():
    fake = FakeKAMS()
    scheduler = BackgroundResearchScheduler(
        learn_callable=fake.learn,
        config=SchedulerConfig(topics=["A", "B", "C"]),
        last_active_at_getter=lambda: time.time() - 999,
        cpu_percent_getter=lambda: 5.0,
        battery_getter=lambda: (None, None),
    )
    seen = []
    for _ in range(3):
        result = _run(scheduler.tick_once())
        assert result["ran"] is True
        seen.append(result["topic"])
    assert sorted(seen) == ["A", "B", "C"]  # each attempted exactly once

    # A 4th tick has nothing left to attempt this process.
    result4 = _run(scheduler.tick_once())
    assert result4["ran"] is False
    assert "already attempted" in result4["reason"]


# psutil integration: the real signal-assembly path, not a fake

def test_assemble_signals_uses_real_psutil_and_handles_no_battery():
    """Runs the ACTUAL _assemble_signals(), touching real psutil, in
    whatever environment this test executes in. Verifies the None-battery
    case end-to-end (this sandbox has no battery sensor, which makes it a
    genuine, not simulated, exercise of that path) rather than only
    unit-testing BatteryPolicy in isolation against a hand-built signals
    object.
    """
    fake = FakeKAMS()
    scheduler = BackgroundResearchScheduler(
        learn_callable=fake.learn,
        config=SchedulerConfig(topics=["Rust"]),
    )
    signals = scheduler._assemble_signals()
    assert signals.cpu_percent >= 0.0
    # Whatever this machine reports, it must be a valid type -- the point
    # is that _assemble_signals() doesn't raise and doesn't fabricate a
    # fake 100.0/True when no sensor exists.
    assert signals.battery_percent is None or isinstance(signals.battery_percent, float)


def test_tick_once_end_to_end_with_real_psutil_signals():
    """No injected battery/cpu -- only idle_seconds is faked (there is no
    real 'user activity' signal to source yet in this slice; see
    runner.py's constructor docstring). Everything else flows through the
    real _assemble_signals() -> real psutil -> real policy evaluation.
    """
    fake = FakeKAMS()
    scheduler = BackgroundResearchScheduler(
        learn_callable=fake.learn,
        config=SchedulerConfig(topics=["Rust"], cpu_ceiling_percent=99.9),
        last_active_at_getter=lambda: time.time() - 999,
    )
    result = _run(scheduler.tick_once())
    # This sandbox has no battery and (usually) low CPU, so this should
    # run -- but if it doesn't, the reason must be legible, not a crash.
    assert "ran" in result and "reason" in result


# start()/stop() lifecycle: the real asyncio.create_task loop

def test_start_and_stop_lifecycle_runs_at_least_once():
    fake = FakeKAMS()

    async def main():
        scheduler = BackgroundResearchScheduler(
            learn_callable=fake.learn,
            config=SchedulerConfig(
                topics=["Rust"],
                interval_seconds=0.05,  # fast for testing
            ),
            last_active_at_getter=lambda: time.time() - 999,
            cpu_percent_getter=lambda: 5.0,
            battery_getter=lambda: (None, None),
        )
        scheduler.start()
        await asyncio.sleep(0.2)  # let at least one tick fire
        await scheduler.stop()

    _run(main())
    assert "Rust" in fake.calls


def test_stop_is_safe_to_call_when_never_started():
    fake = FakeKAMS()

    async def main():
        scheduler = BackgroundResearchScheduler(
            learn_callable=fake.learn,
            config=SchedulerConfig(topics=["Rust"]),
        )
        await scheduler.stop()  # must not raise

    _run(main())


def test_double_start_is_idempotent():
    fake = FakeKAMS()

    async def main():
        scheduler = BackgroundResearchScheduler(
            learn_callable=fake.learn,
            config=SchedulerConfig(topics=["Rust"], interval_seconds=10),
            last_active_at_getter=lambda: time.time() - 999,
        )
        scheduler.start()
        first_task = scheduler._task
        scheduler.start()  # should be a no-op, not spawn a second task
        assert scheduler._task is first_task
        await scheduler.stop()

    _run(main())


# Dedicated-thread mode: start() called from GENUINELY synchronous
# code, with no asyncio.run() wrapping the call at all. This is the
# scenario that originally broke outright ("no running event loop") when
# start() unconditionally called asyncio.create_task() -- it matters
# because compose_application()/birth() (this module's real intended caller)
# are themselves plain `def`, not `async def`, and are not guaranteed to
# be invoked from inside an already-running loop.

# These tests deliberately do NOT wrap start() in asyncio.run() or any
# other coroutine -- that absence IS the test. stop() still needs to be
# awaited from somewhere, since it's `async def`, matching a realistic
# shutdown path (e.g. an async cleanup handler) rather than requiring the
# whole calling application to avoid asyncio entirely.

def test_start_from_synchronous_code_with_no_running_loop():
    fake = FakeKAMS()
    scheduler = BackgroundResearchScheduler(
        learn_callable=fake.learn,
        config=SchedulerConfig(topics=["Rust"], interval_seconds=0.05),
        last_active_at_getter=lambda: time.time() - 999,
        cpu_percent_getter=lambda: 5.0,
        battery_getter=lambda: (None, None),
    )

    assert scheduler._running is False
    scheduler.start()  # <-- no asyncio.run() anywhere around this call
    try:
        assert scheduler._running is True
        assert scheduler._owns_thread is True
        assert scheduler._thread is not None
        assert scheduler._thread.is_alive()

        time.sleep(0.2)  # let the dedicated thread's own loop tick
        assert "Rust" in fake.calls
        assert scheduler._thread.is_alive(), "thread should still be running"
    finally:
        _run(scheduler.stop())


def test_dedicated_thread_stop_tears_down_cleanly():
    fake = FakeKAMS()
    scheduler = BackgroundResearchScheduler(
        learn_callable=fake.learn,
        config=SchedulerConfig(topics=["Rust"], interval_seconds=0.05),
        last_active_at_getter=lambda: time.time() - 999,
        cpu_percent_getter=lambda: 5.0,
        battery_getter=lambda: (None, None),
    )
    scheduler.start()
    time.sleep(0.15)

    calls_before_stop = len(fake.calls)
    _run(scheduler.stop())

    assert scheduler._running is False
    assert scheduler._thread.is_alive() is False
    assert scheduler._loop.is_closed() is True

    # No further ticks should fire after stop() returns -- if the thread
    # or loop were somehow still alive, this would catch it.
    time.sleep(0.2)
    assert len(fake.calls) == calls_before_stop


def test_dedicated_thread_double_start_is_idempotent():
    fake = FakeKAMS()
    scheduler = BackgroundResearchScheduler(
        learn_callable=fake.learn,
        config=SchedulerConfig(topics=["Rust"], interval_seconds=10),
        last_active_at_getter=lambda: time.time() - 999,
    )
    scheduler.start()
    first_thread = scheduler._thread
    first_task = scheduler._task
    scheduler.start()  # should be a no-op, not spawn a second thread
    assert scheduler._thread is first_thread
    assert scheduler._task is first_task
    _run(scheduler.stop())
