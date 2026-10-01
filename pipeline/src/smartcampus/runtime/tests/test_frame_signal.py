from __future__ import annotations

import numpy as np
import pytest

from smartcampus.runtime.frame_signal import (
    FrameSignalGate,
    sparse_bright_luma,
)


def test_sparse_bright_luma_uses_bounded_color_sample() -> None:
    frame = np.full((1080, 1920, 3), (10, 20, 30), dtype=np.uint8)

    assert sparse_bright_luma(frame) == pytest.approx(21.85)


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
