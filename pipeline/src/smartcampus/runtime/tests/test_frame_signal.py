from __future__ import annotations

import numpy as np
import pytest

from smartcampus.runtime.frame_signal import FrameSignalGate, sparse_luma_percentile


def test_sparse_luma_uses_bounded_color_sample() -> None:
    frame = np.full((1080, 1920, 3), (10, 20, 30), dtype=np.uint8)

    assert sparse_luma_percentile(frame) == pytest.approx(21.85)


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
