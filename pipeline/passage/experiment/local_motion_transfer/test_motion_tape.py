"""RGB source-motion features are signed, anonymous, causal and camera-local."""

import cv2
import numpy as np
import pytest

from pipeline.passage.experiment.local_motion_transfer.motion_tape import (
    camera_tape, pair_flow_features,
)


def _frame(left):
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    frame[65:170, left:left + 75] = (215, 215, 215)
    return frame


def test_signed_motion_does_not_cancel_opposite_directions():
    first, second = _frame(105), _frame(113)
    right = pair_flow_features(first, second)
    left = pair_flow_features(second, first)
    assert right.shape == (8, 8, 6)
    assert right[..., 0].sum() > right[..., 1].sum() * 2
    assert left[..., 1].sum() > left[..., 0].sum() * 2
    assert right[..., 4].sum() > 0
    assert right[..., 5].sum() > 0
    assert np.all(pair_flow_features(first, first) == 0)


def test_camera_prefix_stays_unchanged_when_later_frames_are_added(tmp_path):
    image_rows = []
    for role in ("outside", "inside"):
        for index in range(3):
            name = f"{role}-{index}.png"
            image_rows.append(dict(role=role, source_frame=index, path=name))
            assert cv2.imwrite(str(tmp_path / name), _frame(105 + 8 * index))
    complete = camera_tape(tmp_path, {"source_frames": 3, "images": image_rows})
    early = camera_tape(tmp_path, {
        "source_frames": 2,
        "images": [row for row in image_rows if row["source_frame"] < 2],
    })
    assert complete.shape == (3, 2, 8, 8, 6)
    # OpenCV's threaded reduction can differ by a few float32 ULPs.
    np.testing.assert_allclose(complete[:2], early, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(complete[:, 0], complete[:, 1], rtol=1e-6, atol=1e-7)


def test_path_escape_is_rejected(tmp_path):
    rows = [dict(role=role, source_frame=frame, path="../bad.png")
            for role in ("outside", "inside") for frame in range(2)]
    with pytest.raises(ValueError, match="unsafe"):
        camera_tape(tmp_path, {"source_frames": 2, "images": rows})
