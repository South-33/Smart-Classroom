from __future__ import annotations

from pipeline.validation.experiments.passage_research.synthetic_appearance_witness_failure_diagnostics import (
    _match_details,
)


def test_failure_diagnostic_classifies_wrong_direction_duplicate_and_invented() -> None:
    truth = [
        {"timestamp_ms": 1000.0, "direction": "entry"},
        {"timestamp_ms": 5000.0, "direction": "exit"},
    ]
    predicted = [
        {"timestamp_ms": 1000.0, "direction": "entry"},
        {"timestamp_ms": 1100.0, "direction": "entry"},
        {"timestamp_ms": 5000.0, "direction": "entry"},
        {"timestamp_ms": 9000.0, "direction": "exit"},
    ]

    false_predictions, misses = _match_details(truth, predicted, tolerance_ms=1500.0)

    assert [row["classification"] for row in false_predictions] == [
        "duplicate",
        "wrong_direction",
        "invented",
    ]
    assert misses == [{"timestamp_ms": 5000.0, "direction": "exit"}]
