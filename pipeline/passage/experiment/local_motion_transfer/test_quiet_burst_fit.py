"""Source-clock idle augmentation preserves independent physical truth."""

from pathlib import Path

import numpy as np

from pipeline.passage.experiment.local_motion_transfer import (
    quiet_burst_fit, temporal_net,
)


def test_stationary_padding_shifts_truth_and_foreground_bursts_are_label_free():
    source = np.zeros((60, 2, 8, 8, 6), dtype=np.float32)
    source[20:40, 0, 2:5, 3:6, 4] = 2.
    donor = np.zeros_like(source)
    donor[:, 1, 4:6, 1:6, 4] = 1.
    donor[:, 1, 4:6, 1:6, 5] = .75
    windows, times, labels = temporal_net.make_windows(source, 15.,
        [dict(actor_id="a", direction="entry", timestamp_ms=1800.)])
    scene = temporal_net.Scene("test", "positive", "fixed-sha", "consumed", 15.,
                               [dict(actor_id="a", direction="entry", timestamp_ms=1800.)],
                               windows, times, labels)
    augmented = quiet_burst_fit.augmented_scene(scene, source, [donor])
    assert augmented.truth[0]["timestamp_ms"] > scene.truth[0]["timestamp_ms"] + 1000.
    assert augmented.window.shape[0] > scene.window.shape[0] + 60
    assert augmented.targets.sum() > 0
    assert augmented.source_sha256 == scene.source_sha256
    assert np.any(augmented.window[:, 6:, ...] > 0)
    # Fixed schema: the sixth channel is a per-cell moving-pixel fraction.
    assert np.max(augmented.window[:, [5, 11], ...]) <= np.log(2.)+1e-6


def test_no_holdout_can_be_fitted_without_a_valid_reserved_plan(tmp_path):
    import pytest
    stem = tmp_path / "candidate"
    with pytest.raises(FileNotFoundError):
        quiet_burst_fit.fit(Path("missing-physical-plan"), stem, tmp_path/"result.json")
