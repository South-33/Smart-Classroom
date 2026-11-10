import pytest
import torch

from pipeline.passage.experiment.local_motion_transfer.position_tolerant_trial import (
    RolePooledFlowHead, passes, split_family_disjoint,
)


def test_role_pooled_model_does_not_use_cross_camera_identity():
    model = RolePooledFlowHead()
    assert model(torch.zeros(2, 12, 32, 12, 16)).shape == (2,)
    with pytest.raises(ValueError, match="synchronized"):
        model(torch.zeros(2, 12, 30, 12, 16))


def test_camera_evidence_order_is_meaningful():
    torch.manual_seed(24)
    model = RolePooledFlowHead().eval()
    # Outside/inside role must remain distinguishable after shared encoding.
    a = torch.zeros(1, 12, 32, 12, 16)
    a[:, :6, :, 2:6, 3:8] = 1
    b = a.roll(6, dims=1)
    with torch.no_grad():
        assert not torch.allclose(model(a), model(b))


def test_strict_zero_fp_gate_and_incomplete_pair_rejection():
    assert passes({"tp": 5, "fp": 0}, {"min_tp": 5, "max_fp": 0})
    assert not passes({"tp": 6, "fp": 1}, {"min_tp": 5, "max_fp": 0})
    with pytest.raises(ValueError, match="complete physical pairs"):
        split_family_disjoint([], [], [])
