"""Event health should follow recent delivery state, not lifetime counters."""
import time

from core.event_bus.monitoring.health_monitor import HealthMonitor
from core.event_bus.monitoring.metrics import MetricsStore


def test_quiet_channel_is_not_stalled_and_old_failures_expire():
    metrics = MetricsStore()
    monitor = HealthMonitor(metrics, stall_threshold=0)
    metrics.record_publish("quiet")
    assert not monitor.snapshot().stalled_channels

    for _ in range(3):
        metrics.record_failure("active", "subscriber")
    report = monitor.snapshot()
    assert report.degraded_channels == ["active"]
    assert report.failing_subscribers == ["subscriber"]

    # Preserve lifetime totals for diagnostics, while recent health recovers.
    for samples in (metrics.snapshot()["active"].recent_deliveries,):
        for index, (_, ok) in enumerate(samples):
            samples[index] = (time.time() - 121, ok)
    for samples in metrics._recent_subscriber_failures.values():
        for index, _ in enumerate(samples):
            samples[index] = time.time() - 121
    assert not monitor.snapshot().degraded_channels
    assert not monitor.snapshot().failing_subscribers
