import torch

from pipeline.passage.experiment.local_motion_transfer.geometry_invariant_fit import (
    _shift_no_wrap, augment_flow, transform_camera_flow,
)


def test_horizontal_reflection_swaps_right_and_left_but_not_direction():
    camera = torch.zeros((1, 6, 32, 12, 16))
    camera[:, 0, :, :, 3] = 2.
    camera[:, 1, :, :, 12] = 4.
    camera[:, 2] = 3.
    camera[:, 4] = 5.
    result = transform_camera_flow(camera, flip=True, dx=0, dy=0)
    assert torch.equal(result[:, 0, :, :, 3], camera[:, 1, :, :, 12])
    assert torch.equal(result[:, 1, :, :, 12], camera[:, 0, :, :, 3])
    assert torch.equal(result[:, 2], camera[:, 2].flip(-1))
    assert torch.equal(result[:, 4], camera[:, 4].flip(-1))
    assert torch.equal(camera[:, 0, :, :, 3], torch.full((1, 32, 12), 2.))


def test_small_frame_shift_does_not_wrap_pixels_or_change_clock():
    camera = torch.zeros((1, 6, 32, 12, 16))
    camera[:, 0, :, :, -1] = 7.
    shifted = _shift_no_wrap(camera, dx=1, dy=0)
    assert shifted.shape == camera.shape
    assert shifted.sum() == 0
    camera[:, 1, :, 4, 4] = 2.
    shifted = _shift_no_wrap(camera, dx=-1, dy=1)
    assert torch.all(shifted[:, 1, :, 5, 3] == 2.)
    assert torch.all(shifted[:, 0, :, 1:, 14] == 7.)
    assert torch.all(shifted[:, 0, :, :, 15] == 0)


def test_stochastic_augmentation_preserves_input_and_camera_boundary():
    torch.manual_seed(81)
    x = torch.rand(4, 12, 32, 12, 16)
    original = x.clone()
    augmented = augment_flow(x)
    assert augmented.shape == x.shape
    assert torch.isfinite(augmented).all()
    assert torch.equal(x, original)
    assert augmented.min() >= 0
