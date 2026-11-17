from __future__ import annotations

import pytest

from pipeline.passage.benchmark.synthetic_source_adequacy import (
    summarize_close_rows,
)


def test_summarize_close_rows_reports_family_direction_and_gap_support() -> None:
    rows = [
        {
            "family": "a",
            "target_direction": "exit",
            "peer_gap_ms": 800.0,
        },
        {
            "family": "a",
            "target_direction": "entry",
            "peer_gap_ms": 1_200.0,
        },
        {
            "family": "b",
            "target_direction": "exit",
            "peer_gap_ms": 2_500.0,
        },
    ]

    assert summarize_close_rows(rows, worlds=7) == {
        "worlds": 7,
        "close_fn": 3,
        "close_fn_over_900_ms": 2,
        "families_with_two_close_fn": 1,
        "by_family": {"a": 2, "b": 1},
        "by_direction": {"entry": 1, "exit": 2},
        "gap_bins": {
            "750-900": 1,
            "900-1600": 1,
            "1600-2200": 0,
            "2200-3000": 1,
        },
    }


def test_summarize_close_rows_keeps_boundary_bins_disjoint() -> None:
    rows = [
        {"family": "a", "target_direction": "exit", "peer_gap_ms": 900.0},
        {"family": "a", "target_direction": "exit", "peer_gap_ms": 1_600.0},
        {"family": "a", "target_direction": "exit", "peer_gap_ms": 2_200.0},
        {"family": "a", "target_direction": "exit", "peer_gap_ms": 3_000.0},
    ]

    summary = summarize_close_rows(rows, worlds=4)

    assert summary["gap_bins"] == {
        "750-900": 1,
        "900-1600": 1,
        "1600-2200": 1,
        "2200-3000": 1,
    }
    assert sum(summary["gap_bins"].values()) == len(rows)


def test_score_rejects_invalid_progress_interval() -> None:
    from pipeline.passage.benchmark.synthetic_source_adequacy import (
        score_p065_close_source,
    )

    with pytest.raises(ValueError, match="progress_every"):
        score_p065_close_source(
            (),
            source=None,  # type: ignore[arg-type]
            action="test",
            progress_every=0,
        )
