import numpy as np
import pytest

from pipeline.passage.experiment.transfer_feasibility.split_union_capacity import split_frame


def mask(*indices):
    x = np.zeros((1, 8), bool)
    x[0, list(indices)] = True
    return x


def test_split_preserves_detected_pixels_without_restoring_hidden_or_missed_pixels():
    got = split_frame([mask(0, 1, 3, 6), mask(1, 4, 6)], [mask(0, 1, 2), mask(3, 4, 5)])
    assert np.array_equal(got[0], mask(0, 1))
    assert np.array_equal(got[1], mask(3, 4))
    assert not np.any(got[0] & got[1])


def test_empty_detection_and_overlapping_truth():
    assert not split_frame([], [mask(0)])[0].any()
    assert split_frame([mask(0)], []) == []
    with pytest.raises(ValueError, match='overlap'):
        split_frame([mask(0)], [mask(0), mask(0)])
