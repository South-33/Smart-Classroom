import numpy as np
import torch

from pipeline.passage.experiment.temporal_transfer_state.probe import mask_row


def test_clipping_and_camera_ray_features():
    camera = dict(forward=[0., 1., 0.], hfov_deg=90.)
    row = dict(features=torch.tensor([.25, .5, .5, 1., 1., .5]+[0.]*12), confidence=.9)
    x = mask_row(row, camera, (100, 200))
    assert x.shape == (39,)
    assert x[-4:].tolist() == [1., 0., 1., 1.]
    assert np.allclose(np.linalg.norm(x[20:35].reshape(5,3), axis=1), 1)
