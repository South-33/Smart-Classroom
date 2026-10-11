from pipeline.production.runtime_metrics import RollingRate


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
