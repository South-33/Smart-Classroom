import numpy as np
import pytest

from pipeline.passage.experiment.visible_actor_detector.oracle import mask_person_rows


def test_mask_oracle_scales_and_sorts_boxes_without_exposing_actor_ids():
    left = np.zeros((10, 20), np.uint8)
    left[1:9, 0:9] = 255
    right = np.zeros((10, 20), np.uint8)
    right[1:9, 11:20] = 255
    output = mask_person_rows([right, left], prepared_shape=(20, 40),
                              source_shape=(10, 20))
    assert output.shape == (2, 6)
    np.testing.assert_array_equal(output[:, :4],
                                  [[0, 2, 18, 18], [22, 2, 40, 18]])
    np.testing.assert_allclose(output[:, 4:], [[0.99, 0], [0.99, 0]], atol=1e-7)


def test_mask_oracle_ignores_fragments_but_not_edge_clipped_actors():
    empty = np.zeros((20, 20), np.uint8)
    small = empty.copy()
    small[1:5, 1:5] = 255
    visible = empty.copy()
    visible[0:10, 0:10] = 255
    rows = mask_person_rows([small, visible, empty], prepared_shape=(20, 20),
                            source_shape=(20, 20))
    assert len(rows) == 1
    np.testing.assert_array_equal(rows[0, :4], [0, 0, 10, 10])


def test_mask_oracle_rejects_mismatched_source_size():
    mask = np.zeros((10, 10), np.uint8)
    with pytest.raises(ValueError, match="source-size"):
        mask_person_rows([mask], prepared_shape=(20, 40), source_shape=(10, 20))
