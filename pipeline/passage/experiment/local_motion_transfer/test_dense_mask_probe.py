import numpy as np
import pytest
import torch

from pipeline.passage.experiment.local_motion_transfer.dense_mask_probe import (
    CausalMaskNet, anonymous_occupancy, targets, MaskScene,
)


def test_actor_order_is_discarded_before_model_features(tmp_path):
    from cv2 import imwrite

    a = np.zeros((240, 320), np.uint8)
    b = np.zeros_like(a)
    a[30:60, 55:95] = 255
    b[42:78, 100:143] = 255
    imwrite(str(tmp_path / "first.png"), a)
    imwrite(str(tmp_path / "second.png"), b)
    paths = [tmp_path / "first.png", tmp_path / "second.png"]
    assert np.array_equal(
        anonymous_occupancy(paths, a.shape),
        anonymous_occupancy(paths[::-1], a.shape),
    )
    assert float(anonymous_occupancy(paths, a.shape).sum()) > 0.


def test_oracle_model_is_camera_local_and_causal():
    model = CausalMaskNet()
    output = model(torch.zeros((2, 2, 32, 12, 16)))
    assert output.shape == (2,)
    with pytest.raises(ValueError, match="missing source masks"):
        anonymous_occupancy([], (240, 320))


def test_physical_direction_is_label_only():
    scene = MaskScene(
        "test", "positive", 15.,
        [{"actor_id": "private", "direction": "entry", "timestamp_ms": 4400.}],
        np.zeros((3, 2, 32, 12, 16), np.float32),
        np.asarray((4250., 4400., 4800.)), "a", "b", "c",
    )
    assert targets(scene, "entry").tolist() == [1., 1., 0.]
    assert targets(scene, "exit").tolist() == [0., 0., 0.]
