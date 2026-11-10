"""Spatial regridding must reproduce the frozen 8x8 source signal."""

from unittest.mock import patch

import cv2
import numpy as np
import pytest

from pipeline.passage.experiment.local_motion_transfer import motion_tape, spatial_tape


def test_finer_grid_matches_original_coarse_flow_with_one_optical_flow_call():
    rng = np.random.default_rng(11)
    prev = rng.integers(0, 255, size=(240, 320, 3), dtype=np.uint8)
    now = np.roll(prev, shift=5, axis=1)
    with patch.object(spatial_tape.cv2, "calcOpticalFlowFarneback",
                      wraps=spatial_tape.cv2.calcOpticalFlowFarneback) as flow:
        coarse, fine = spatial_tape.fields_on_grids(prev, now)
        assert flow.call_count == 1
    assert coarse.shape == (8, 8, 6)
    assert fine.shape == (12, 16, 6)
    assert np.allclose(coarse, motion_tape.pair_flow_features(prev, now), atol=1e-6)
    assert fine[..., 5].max() <= 1


def test_mismatched_original_coarse_tape_fails_before_source_read(tmp_path):
    with pytest.raises(ValueError, match="wrong shape"):
        spatial_tape.extract_scene(tmp_path, {"source_frames": 45},
                                   np.zeros((45, 2, 8, 9, 6), dtype=np.float32))


def test_source_frame_drift_is_rejected_before_finer_tape_is_used(tmp_path):
    rng = np.random.default_rng(7)
    images = {}
    for role in motion_tape.ROLES:
        for frame in range(3):
            image = rng.integers(0, 255, size=(240, 320, 3), dtype=np.uint8)
            name = f"{role}-{frame}.png"
            cv2.imwrite(str(tmp_path / name), image)
            images[role, frame] = image
    manifest = {"source_frames": 3, "images": [
        {"role": role, "source_frame": frame, "path": f"{role}-{frame}.png"}
        for role in motion_tape.ROLES for frame in range(3)
    ]}
    original = np.zeros((3, 2, 8, 8, 6), dtype=np.float32)
    for camera, role in enumerate(motion_tape.ROLES):
        for frame in (1, 2):
            original[frame, camera] = motion_tape.pair_flow_features(
                images[role, frame-1], images[role, frame])
    candidate, drift = spatial_tape.extract_scene(tmp_path, manifest, original)
    assert candidate.shape == (3, 2, 12, 16, 6)
    assert drift < 1e-6
    original[2, 0, 1, 2, 3] += .01
    with pytest.raises(AssertionError, match="8x8 source feature drift"):
        spatial_tape.extract_scene(tmp_path, manifest, original)


def test_regridding_refuses_overwriting_immutable_result(tmp_path):
    result = tmp_path / "existing"
    result.mkdir()
    with pytest.raises(FileExistsError, match="immutable"):
        spatial_tape.extract(tmp_path / "not-a-source", tmp_path, result)
