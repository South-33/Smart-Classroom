"""Real source diagnostics never infer or claim physical crossing accuracy."""

import pytest

from pipeline.passage.benchmark.real_motion_domain import summarize


def test_domain_stats_are_distribution_only():
    assert summarize([0., 1., 2.]) == {
        "count": 3, "mean": 1.0, "p50": 1.0,
        "p90": 1.8, "p99": 1.98,
    }


def test_empty_or_nonfinite_flow_cannot_be_reported():
    with pytest.raises(ValueError, match="missing or nonfinite"):
        summarize([])
    with pytest.raises(ValueError, match="missing or nonfinite"):
        summarize([float("nan")])
