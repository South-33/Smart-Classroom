from __future__ import annotations

import numpy as np

from smartcampus.passage.model import STATE_TO_INDEX
from pipeline.validation.experiments.passage_research.spent_real_passage_finetune import (
    build_reviewed_targets,
)


def test_reviewed_targets_keep_noncrossing_sequence_initial() -> None:
    timestamps = np.arange(0.0, 5_000.0, 1_000.0)

    targets = build_reviewed_targets(
        timestamps,
        {"events": []},
        decision_delay_ms=1_000.0,
    )

    assert targets.tolist() == [STATE_TO_INDEX["initial"]] * len(timestamps)


def test_reviewed_targets_toggle_at_interval_midpoint_plus_decision_delay() -> None:
    timestamps = np.arange(0.0, 7_000.0, 1_000.0)

    targets = build_reviewed_targets(
        timestamps,
        {
            "events": [
                {
                    "direction": "entry",
                    "start_seconds": 1.5,
                    "end_seconds": 2.5,
                }
            ]
        },
        decision_delay_ms=1_000.0,
    )

    assert targets[:3].tolist() == [STATE_TO_INDEX["initial"]] * 3
    assert targets[3:].tolist() == [STATE_TO_INDEX["odd_entry"]] * 4


def test_reviewed_targets_preserve_same_direction_second_toggle() -> None:
    timestamps = np.arange(0.0, 9_000.0, 1_000.0)

    targets = build_reviewed_targets(
        timestamps,
        {
            "events": [
                {"direction": "entry", "start_seconds": 1.0, "end_seconds": 1.0},
                {"direction": "entry", "start_seconds": 4.0, "end_seconds": 4.0},
            ]
        },
        decision_delay_ms=1_000.0,
    )

    assert targets[2:5].tolist() == [STATE_TO_INDEX["odd_entry"]] * 3
    assert targets[5:].tolist() == [STATE_TO_INDEX["even_entry"]] * 4
