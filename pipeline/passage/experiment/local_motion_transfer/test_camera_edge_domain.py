import numpy as np
import pytest

from pipeline.passage.experiment.local_motion_transfer.camera_edge_domain import (
    median_by_role, summary,
)


def test_left_and_right_camera_flow_localization_remains_anonymous():
    field = np.zeros((5, 2, 12, 16, 6), dtype=np.float32)
    field[:, 0, :, 15, 4:6] = 1
    field[:, 1, :, 0, 4:6] = 1
    observed = summary(field)
    assert observed["outside"]["horizontal_centroid"] == 1
    assert observed["inside"]["horizontal_centroid"] == 0
    assert observed["outside"]["right_quarter_motion_share"] == 1
    assert observed["inside"]["left_quarter_motion_share"] == 1
    assert median_by_role([{"motion": observed}])["inside"] == observed["inside"]


def test_missing_motion_is_not_a_fake_camera_position():
    with pytest.raises(ValueError, match="no optical motion"):
        summary(np.zeros((1, 2, 12, 16, 6), dtype=np.float32))
