import numpy as np
import pytest
import torch

from pipeline.passage.experiment.local_motion_transfer.flow_robustness_fit import (
    augment, sample_refs,
)


def test_augmentation_keeps_camera_role_temporal_order_and_nonnegative_flow():
    torch.manual_seed(19)
    data = torch.zeros((2, 12, 32, 12, 16))
    data[:, :6, :, 4:8, 5:10] = 1.0
    altered = augment(data)
    assert altered.shape == data.shape
    assert torch.isfinite(altered).all() and (altered >= 0).all()
    assert altered[:, :6].mean() > 0.05
    assert altered[:, 6:].mean() < .05


def test_repetitions_reference_source_without_copying_large_features():
    class Scene:
        pass
    scene = Scene()
    scene.window = np.ones((5, 12, 32, 12, 16), dtype=np.float32)
    refs = sample_refs([(scene, np.array([0, 3]), 3)])
    assert refs.tolist() == [[0, 0], [0, 3], [0, 0],
                             [0, 3], [0, 0], [0, 3]]
    with pytest.raises(ValueError, match="empty physical"):
        sample_refs([(scene, np.array([]), 3)])
