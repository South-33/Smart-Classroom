from pipeline.runtime.runtime_metrics import RollingMetric, RollingRate


def test_rolling_rate_reuses_pruned_window_without_changing_rates() -> None:
    rate = RollingRate(window_seconds=30.0, started_at=100.0)
    for marked_at in (100.5, 108.0, 128.0, 129.0, 130.0):
        rate.mark(now=marked_at)

    assert rate.snapshot(now=130.0) == {
        "current_2s": 1.5,
        "current_30s": 0.167,
        "lifetime": 0.167,
        "lifetime_count": 5,
    }

    assert rate.snapshot(now=131.0) == {
        "current_2s": 1.0,
        "current_30s": 0.133,
        "lifetime": 0.161,
        "lifetime_count": 5,
    }


def test_rolling_rate_short_lifetime_keeps_original_denominator() -> None:
    rate = RollingRate(window_seconds=30.0, started_at=200.0)
    rate.mark(now=200.1)
    rate.mark(now=200.5)

    assert rate.snapshot(now=201.0) == {
        "current_2s": 2.0,
        "current_30s": 2.0,
        "lifetime": 2.0,
        "lifetime_count": 2,
    }


def test_rolling_metric_handles_ring_wraparound_and_growth() -> None:
    metric = RollingMetric(window_seconds=30.0)
    for i in range(1500):
        metric.add(float(i % 100), now=100.0 + i * 0.01)
    snap = metric.snapshot(now=100.0 + 1499 * 0.01, include_percentiles=True)
    assert snap["count_30s"] == 1500
    assert snap["lifetime_count"] == 1500
    assert snap["p50_30s"] == 49.0
    assert snap["p95_30s"] == 94.0
    assert snap["max_30s"] == 99.0
    assert snap["lifetime_min"] == 0.0
    assert snap["lifetime_max"] == 99.0

    for i in range(1500, 2600):
        metric.add(float(50.0), now=100.0 + i * 0.03)
    snap2 = metric.snapshot(now=100.0 + 2599 * 0.03, include_percentiles=True)
    assert snap2["count_30s"] <= 1001
    assert snap2["p50_30s"] == 50.0
    assert snap2["p95_30s"] == 50.0
    assert snap2["max_30s"] == 50.0
    assert snap2["current_2s"] == 50.0
    assert snap2["lifetime_count"] == 2600
