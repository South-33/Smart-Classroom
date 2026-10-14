from __future__ import annotations

import numpy as np

from pipeline.production.frame_signal import (
    FrameSignalGate,
    _sparse_luma,
    sparse_bright_luma,
)


def test_signal_gate_requires_stable_darkness_but_recovers_immediately() -> None:
    gate = FrameSignalGate(reject_below=36.0, resume_above=44.0, consecutive_frames=3)
    dark = np.full((48, 64, 3), 10, dtype=np.uint8)
    bright = np.full((48, 64, 3), 50, dtype=np.uint8)

    assert [gate.observe(dark) for _ in range(3)] == [True, True, False]
    assert gate.observe(bright)


def test_signal_gate_does_not_flicker_near_one_threshold() -> None:
    gate = FrameSignalGate(reject_below=36.0, resume_above=44.0, consecutive_frames=2)
    dark = np.full((48, 64, 3), 10, dtype=np.uint8)
    middling = np.full((48, 64, 3), 40, dtype=np.uint8)

    gate.observe(dark)
    assert not gate.observe(dark)
    assert not gate.observe(middling)
    assert not gate.observe(middling)


def test_signal_gate_keeps_dim_scene_with_useful_highlights_usable() -> None:
    gate = FrameSignalGate(reject_below=36.0, resume_above=44.0, consecutive_frames=2)
    black = np.full((48, 64, 3), 15, dtype=np.uint8)
    dark_scene = black.copy()
    dark_scene[:, -8:] = 80

    assert gate.observe(black)
    assert not gate.observe(black)
    assert gate.observe(dark_scene)

def test_signal_gate_treats_dark_sensor_speckle_as_noise() -> None:
    gate = FrameSignalGate(reject_below=36.0, resume_above=44.0, consecutive_frames=2)
    rng = np.random.default_rng(7)
    noisy_dark = np.full((480, 640, 3), 5, dtype=np.uint8)
    noisy_dark[..., 2] = rng.integers(0, 60, size=noisy_dark.shape[:2], dtype=np.uint8)

    assert sparse_bright_luma(noisy_dark) < 36.0
    assert gate.observe(noisy_dark)
    assert not gate.observe(noisy_dark)


def _reference_sparse_luma(frame: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    if height < 3 or width < 3:
        sample = frame[..., :3].astype(np.float32, copy=False)
        return sample[..., 0] * 0.114 + sample[..., 1] * 0.587 + sample[..., 2] * 0.299
    step_y = max(1, height // 48)
    step_x = max(1, width // 64)
    top_left = frame[0 : height - 2 : step_y, 0 : width - 2 : step_x, :3].astype(
        np.float32, copy=False
    )
    top_right = frame[0 : height - 2 : step_y, 2:width:step_x, :3].astype(
        np.float32, copy=False
    )
    bottom_left = frame[2:height:step_y, 0 : width - 2 : step_x, :3].astype(
        np.float32, copy=False
    )
    bottom_right = frame[2:height:step_y, 2:width:step_x, :3].astype(
        np.float32, copy=False
    )
    blue = (
        top_left[..., 0]
        + top_right[..., 0]
        + bottom_left[..., 0]
        + bottom_right[..., 0]
    ) * 0.25
    green = (
        top_left[..., 1]
        + top_right[..., 1]
        + bottom_left[..., 1]
        + bottom_right[..., 1]
    ) * 0.25
    red = (
        top_left[..., 2]
        + top_right[..., 2]
        + bottom_left[..., 2]
        + bottom_right[..., 2]
    ) * 0.25
    return blue * 0.114 + green * 0.587 + red * 0.299


def test_sparse_luma_work_removal_is_value_exact() -> None:
    rng = np.random.default_rng(20261014)
    frames = [
        np.zeros((1080, 1920, 3), dtype=np.uint8),
        np.full((1080, 1920, 3), 255, dtype=np.uint8),
        rng.integers(0, 256, size=(1080, 1920, 3), dtype=np.uint8),
        rng.integers(0, 256, size=(540, 960, 3), dtype=np.uint8),
        rng.integers(0, 256, size=(2, 2, 3), dtype=np.uint8),
        rng.random((120, 160, 3), dtype=np.float32) * np.float32(255.0),
    ]
    for frame in frames:
        expected = _reference_sparse_luma(frame)
        np.testing.assert_array_equal(_sparse_luma(frame), expected)
        assert sparse_bright_luma(frame) == float(np.percentile(expected.reshape(-1), 95.0))
