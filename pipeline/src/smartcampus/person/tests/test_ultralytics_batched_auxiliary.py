from __future__ import annotations

import numpy as np

from smartcampus.person.ultralytics_batched import split_prepared_end2end_rows


def test_prepared_detector_keeps_display_evidence_out_of_person_tracker() -> None:
    rows = np.asarray(
        [
            [10, 10, 100, 200, 0.90, 0],
            [15, 20, 90, 130, 0.88, 67],
            [20, 30, 110, 140, 0.75, 63],
            [30, 40, 120, 150, 0.70, 62],
            [40, 50, 130, 160, 0.99, 2],
            [50, 60, 140, 170, 0.10, 67],
        ],
        dtype=np.float32,
    )

    people, auxiliary = split_prepared_end2end_rows(rows, confidence=0.18)

    assert people.shape == (1, 6)
    assert int(people[0, 5]) == 0
    assert auxiliary.shape == (3, 6)
    assert {int(value) for value in auxiliary[:, 5]} == {62, 63, 67}
