import numpy as np
import pytest

from pipeline.passage.experiment.edge_tiling.run import added_distinct_proposals


def _boxes(*rows):
    return np.array(rows, dtype=np.float32).reshape(-1, 6)


def test_roi_adds_new_partial_person_without_replacing_original():
    original = _boxes([150, 70, 270, 340, .82, 0])
    tiles = [
        ("left", _boxes([1, 140, 94, 378, .57, 0]), 0, 384),
        ("right", _boxes(), 256, 384),
    ]
    result, added = added_distinct_proposals(original, tiles, full_width=640)
    assert added == 1
    assert len(result) == 2
    np.testing.assert_array_equal(result[0], original[0])


def test_clipped_inner_seam_must_not_count_a_new_person():
    original = _boxes()
    result, added = added_distinct_proposals(original, [
        ("left", _boxes([280, 80, 382, 300, .8, 0]), 0, 384),
        ("right", _boxes([0, 80, 102, 300, .8, 0]), 256, 384),
    ], full_width=640)
    assert len(result) == added == 0


def test_smaller_box_coverage_prevents_crop_duplicate_even_at_low_iou():
    original = _boxes([0, 0, 340, 380, .9, 0])
    result, added = added_distinct_proposals(original, [
        ("left", _boxes([0, 90, 80, 250, .6, 0]), 0, 384),
    ], full_width=640)
    assert added == 0
    np.testing.assert_array_equal(result, original)


def test_crop_does_not_duplicate_overlapping_tile_detections():
    original = _boxes()
    result, added = added_distinct_proposals(original, [
        ("left", _boxes([280, 100, 330, 290, .73, 0]), 0, 384),
        ("right", _boxes([25, 102, 75, 288, .8, 0]), 256, 384),
    ], full_width=640)
    assert len(result) == added == 1
    assert abs(float(result[0][0]) - 280) <= 1


def test_non_person_and_invalid_crop_rejected():
    output, added = added_distinct_proposals(_boxes(), [
        ("left", _boxes([1, 1, 60, 90, .8, 62]), 0, 384),
    ], full_width=640)
    assert len(output) == added == 0
    with pytest.raises(ValueError):
        added_distinct_proposals(_boxes(), [("left", _boxes(), 0, 641)],
                                 full_width=640)
