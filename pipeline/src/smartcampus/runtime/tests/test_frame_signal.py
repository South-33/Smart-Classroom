from __future__ import annotations

import numpy as np
import pytest

from smartcampus.runtime.frame_signal import (
    FrameSignalGate,
    sparse_luma_percentile,
    sparse_luma_signal,
)


def test_sparse_luma_uses_bounded_color_sample() -> None:
    frame = np.full((1080, 1920, 3), (10, 20, 30), dtype=np.uint8)

    assert sparse_luma_percentile(frame) == pytest.approx(21.85)


def test_sparse_signal_separates_level_from_contrast() -> None:
    frame = np.full((48, 64, 3), 15, dtype=np.uint8)
    frame[:, 32:] = 35

    luma, contrast = sparse_luma_signal(frame)

    assert luma == pytest.approx(35.0)
    assert contrast == pytest.approx(20.0)


def test_signal_gate_uses_hysteresis_before_suppressing_or_resuming() -> None:
    gate = FrameSignalGate(reject_below=18.0, resume_above=24.0, consecutive_frames=3)
    dark = np.full((48, 64, 3), 10, dtype=np.uint8)
    bright = np.full((48, 64, 3), 30, dtype=np.uint8)

    assert [gate.observe(dark) for _ in range(3)] == [True, True, False]
    assert [gate.observe(bright) for _ in range(3)] == [False, False, True]


def test_signal_gate_does_not_flicker_near_one_threshold() -> None:
    gate = FrameSignalGate(reject_below=18.0, resume_above=24.0, consecutive_frames=2)
    dark = np.full((48, 64, 3), 10, dtype=np.uint8)
    middling = np.full((48, 64, 3), 20, dtype=np.uint8)

    gate.observe(dark)
    assert not gate.observe(dark)
    assert not gate.observe(middling)
    assert not gate.observe(middling)


def test_signal_gate_keeps_dark_but_contrasting_scene_usable() -> None:
    gate = FrameSignalGate(
        reject_below=20.0,
        resume_above=24.0,
        reject_contrast_below=12.0,
        resume_contrast_above=16.0,
        consecutive_frames=2,
    )
    black = np.full((48, 64, 3), 15, dtype=np.uint8)
    dark_scene = black.copy()
    dark_scene[:, -20:] = 35

    assert gate.observe(black)
    assert not gate.observe(black)
    assert not gate.observe(dark_scene)
    assert gate.observe(dark_scene)

def test_signal_gate_treats_dark_sensor_speckle_as_noise() -> None:
    gate = FrameSignalGate(
        reject_below=20.0,
        resume_above=24.0,
        reject_contrast_below=12.0,
        resume_contrast_above=16.0,
        consecutive_frames=2,
    )
    rng = np.random.default_rng(7)
    noisy_dark = np.full((480, 640, 3), 5, dtype=np.uint8)
    noisy_dark[..., 2] = rng.integers(0, 60, size=noisy_dark.shape[:2], dtype=np.uint8)

    luma, contrast = sparse_luma_signal(noisy_dark)

    assert luma < 20.0
    assert contrast < 12.0
    assert gate.observe(noisy_dark)
    assert not gate.observe(noisy_dark)
