from maintenance.hygiene_monitor import HygieneMonitor
from maintenance.types import HygieneRiskLevel


def test_zero_problem_metrics_score_perfect():
    monitor = HygieneMonitor()
    snapshot = monitor.score({"waste_backlog": 0.0, "storage_growth": 0.0})

    assert snapshot.score == 100.0
    assert snapshot.risk_level is HygieneRiskLevel.HEALTHY


def test_high_problem_metrics_lower_score_and_raise_alert():
    monitor = HygieneMonitor()
    snapshot = monitor.score(
        {"waste_backlog": 1.0, "storage_growth": 1.0, "fragmentation": 1.0}
    )

    assert snapshot.score < 60.0
    assert monitor.active_alerts()


def test_trend_returns_recent_snapshots_in_order():
    monitor = HygieneMonitor()
    monitor.score({"waste_backlog": 0.1})
    monitor.score({"waste_backlog": 0.2})

    trend = monitor.trend(last_n=1)

    assert len(trend) == 1
    assert trend[0].metrics["waste_backlog"] == 0.2


def test_clear_alerts_empties_active_alerts():
    monitor = HygieneMonitor()
    monitor.score({"waste_backlog": 1.0, "storage_growth": 1.0, "fragmentation": 1.0})
    assert monitor.active_alerts()

    monitor.clear_alerts()

    assert monitor.active_alerts() == []
