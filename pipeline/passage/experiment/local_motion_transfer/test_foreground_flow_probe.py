import numpy as np
import pytest

from pipeline.passage.experiment.local_motion_transfer.foreground_flow_probe import (
    visible_union_grid,
)


def test_foreground_union_discards_instance_order_and_preserves_support():
    a = np.zeros((240, 320), dtype=np.uint8)
    b = np.zeros_like(a)
    a[40:90, 40:80] = 255
    b[130:170, 180:215] = 255
    result = visible_union_grid([a, b])
    assert result.shape == (12, 16)
    assert np.array_equal(result, visible_union_grid([b, a]))
    assert result[3, 3] == 1.0
    assert result[7, 10] == 1.0


def test_missing_or_incompatible_masks_fail_closed():
    with pytest.raises(ValueError, match="missing frozen"):
        visible_union_grid([])
    with pytest.raises(ValueError, match="format"):
        visible_union_grid([np.zeros((120, 160), dtype=np.uint8)])
