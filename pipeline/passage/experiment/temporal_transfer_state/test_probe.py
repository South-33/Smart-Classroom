import numpy as np
import torch

from pipeline.passage.experiment.temporal_transfer_state.probe import decode, features, mask_row, role_events


def test_clipping_and_camera_ray_features():
    camera = dict(forward=[0., 1., 0.], hfov_deg=90.)
    row = dict(features=torch.tensor([.25, .5, .5, 1., 1., .5]+[0.]*12), confidence=.9)
    x = mask_row(row, camera, (100, 200))
    assert x.shape == (39,)
    assert x[-4:].tolist() == [1., 0., 1., 1.]
    assert np.allclose(np.linalg.norm(x[20:35].reshape(5,3), axis=1), 1)


def test_temporal_features_preserve_absence_and_clock():
    x = np.zeros((1, 89, 2, 39), np.float32)
    x[0, 4, 1, 0] = 1
    frame, valid = features(dict(x=x), False)
    window, support = features(dict(x=x), True)
    assert frame.shape == (1, 89, 78)
    assert window.shape == (1, 89, 390)
    assert np.flatnonzero(valid[0]).tolist() == [4]
    assert np.flatnonzero(support[0]).tolist() == [0, 2, 4, 6, 8]
    assert not window[0, -1].any()


def test_role_and_signed_distance_decode_keep_rapid_reversal():
    x = np.zeros((5, 2, 39), np.float32)
    x[0, 1, 0] = 1; x[2, 0, 0] = 1; x[4, 1, 0] = 1
    assert role_events(x) == [('entry',125.), ('exit',375.)]
    assert decode([-1., 0., 1., 0., -1.], [True]*5) == [('entry',125.), ('exit',375.)]
