import numpy as np
import pytest
import torch

from pipeline.passage.experiment.local_motion_transfer.tracklet_information import (
    LocalTrackSetNet, associate_frame, encode_tracklets,
    event_labels, observation,
)


def test_camera_local_tracks_ignore_order_of_unidentified_instances():
    a = np.array([.2, .4, .10, .20, .40], np.float32)
    b = np.array([.8, .4, .12, .22, .50], np.float32)
    tracks, swapped = [], []
    for tick in range(5):
        first = [a.copy(), b.copy()]
        for det in first:
            det[0] += tick * .02
        associate_frame(tracks, tick, first)
        associate_frame(swapped, tick, first[::-1])
    assert np.array_equal(encode_tracklets([tracks, tracks], 33),
                          encode_tracklets([swapped, swapped], 33))


def test_permutation_invariance_and_role_differentiation():
    torch.manual_seed(24)
    model = LocalTrackSetNet().eval()
    x = torch.randn(1, 2, 4, 9, 32)
    x[..., 0, :] = 1
    with torch.no_grad():
        score = model(x)
        assert torch.allclose(score, model(x[:, :, [3, 0, 2, 1]]), atol=1e-6)
        assert not torch.allclose(score, model(x.flip(1)))
    with pytest.raises(ValueError, match="32-tick"):
        model(torch.zeros(1, 2, 4, 9, 30))


def test_observation_and_direction_targets():
    mask = np.zeros((240, 320), dtype=np.uint8)
    mask[20:70, 30:80] = 255
    detection = observation(mask)
    assert detection is not None and .1 < detection[0] < .2
    assert observation(np.zeros_like(mask)) is None
    t = np.array([4220., 4400., 4800.])
    truth = [{"direction": "entry", "timestamp_ms": 4400.}]
    assert event_labels(t, truth, "entry").tolist() == [1., 1., 0.]
    assert not event_labels(t, truth, "exit").any()
