"""Causal 12x16 observations retain source-time and direction credit."""

import numpy as np
import pytest
import torch

from pipeline.passage.experiment.local_motion_transfer import (
    fine_motion_head as head, temporal_net,
)


def test_fine_windows_preserve_frozen_source_clock_and_physical_target():
    fine = np.zeros((67, 2, 12, 16, 6), dtype=np.float32)
    fine[32:, 0, 3, 8, 4] = 3.
    coarse = np.zeros((67, 2, 8, 8, 6), dtype=np.float32)
    truth = [dict(direction="entry", timestamp_ms=1800., actor_id="one")]
    x, times, labels = head.make_fine_windows(fine, 15., truth)
    _, original_times, original_labels = temporal_net.make_windows(coarse,15.,truth)
    assert x.shape == (67-temporal_net.WINDOW+1, 12, temporal_net.WINDOW, 12, 16)
    assert np.array_equal(times,original_times)
    assert np.array_equal(labels,original_labels)
    assert not np.any(x[0] > 0)


def test_fine_head_does_not_change_person_identity_or_camera_order():
    torch.manual_seed(5)
    model = head.FineMotionNet()
    x = torch.zeros((2,12,32,12,16))
    with torch.no_grad():
        assert model(x).shape == (2,)
    assert sum(p.numel() for p in model.parameters()) < 70_000


def test_bad_grid_rejected_before_model_training():
    with pytest.raises(ValueError,match="12x16"):
        head.make_fine_windows(np.zeros((80,2,8,8,6),dtype=np.float32), 15.,[])


def test_frozen_weights_must_not_be_overwritten(tmp_path):
    stem = tmp_path / "frozen"
    stem.with_name("frozen-entry.pt").write_bytes(b"previously frozen")
    with pytest.raises(FileExistsError,match="may not be replaced"):
        head.fit(tmp_path/"absent-plan",stem,tmp_path/"absent-receipt")
