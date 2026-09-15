from __future__ import annotations

import pytest

from pipeline.validation.experiments.passage_research.spent_real_shared_body_relation_replay import (
    _event_relation_windows,
    _relation_summary,
)


def test_relation_summary_is_descriptive_not_a_match_decision() -> None:
    samples = [
        {"review_seconds": 1.0, "relations": []},
        {
            "review_seconds": 2.0,
            "relations": [
                {"similarity": 0.2},
                {"similarity": 0.8},
            ],
        },
    ]
    summary = _relation_summary(samples)

    assert summary["ticks"] == 2
    assert summary["ticks_with_relations"] == 1
    assert summary["relation_count"] == 2
    assert summary["similarity_max"] == pytest.approx(0.8)
    assert "matched" not in summary
    assert "threshold" not in summary


def test_truth_event_window_uses_physical_occurrence_tolerance() -> None:
    samples = [
        {"review_seconds": 8.4, "relations": [{"similarity": 0.3}]},
        {"review_seconds": 9.0, "relations": [{"similarity": 0.7}]},
        {"review_seconds": 12.6, "relations": [{"similarity": 0.9}]},
    ]
    reviewed = {
        "events": [
            {
                "event_id": "crossing-1",
                "direction": "exit",
                "start_seconds": 10.0,
                "end_seconds": 11.0,
            }
        ]
    }

    rows = _event_relation_windows(samples, reviewed)

    assert len(rows) == 1
    assert rows[0]["relation_window"]["relation_count"] == 1
    assert rows[0]["maximum_similarity_relation"]["similarity"] == pytest.approx(0.7)
    assert rows[0]["occurrence_tolerance_seconds"] == pytest.approx(1.5)
