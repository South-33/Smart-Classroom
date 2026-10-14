from __future__ import annotations

import shutil
import sys

import cv2
import numpy as np
import pytest

from pipeline.production.cameras.native_yuyv import (
    prepare_detector_frame_native,
    prepare_recording_frame_native,
)


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or shutil.which("g++") is None,
    reason="native YUYV qualification requires Linux and g++",
)
def test_native_yuyv_detector_canvas_matches_opencv_exactly() -> None:
    raw = np.random.default_rng(20261014).integers(
        0,
        256,
        (1080, 1920, 2),
        dtype=np.uint8,
    )
    rows = np.ascontiguousarray(raw[1::3])
    converted = cv2.cvtColor(rows, cv2.COLOR_YUV2BGR_YUY2)
    expected = np.empty((384, 640, 3), dtype=np.uint8)
    expected[:12].fill(114)
    expected[372:].fill(114)
    expected[12:372] = converted[:, 1::3]

    actual = prepare_detector_frame_native(raw, 640)

    assert actual is not None
    np.testing.assert_array_equal(actual, expected)


def test_native_yuyv_detector_canvas_falls_back_for_noncontiguous_input() -> None:
    backing = np.zeros((1080, 3840, 2), dtype=np.uint8)
    raw = backing[:, ::2]

    assert raw.shape == (1080, 1920, 2)
    assert not raw.flags.c_contiguous
    assert prepare_detector_frame_native(raw, 640) is None


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or shutil.which("g++") is None,
    reason="native YUYV qualification requires Linux and g++",
)
def test_native_yuyv_recording_frame_matches_opencv_exactly() -> None:
    raw = np.random.default_rng(20261014).integers(
        0, 256, (1080, 1920, 2), dtype=np.uint8
    )
    expected = cv2.resize(
        cv2.cvtColor(raw, cv2.COLOR_YUV2BGR_YUY2),
        (960, 540),
        interpolation=cv2.INTER_AREA,
    )
    destination = np.empty((540, 960, 3), dtype=np.uint8)

    actual = prepare_recording_frame_native(raw, dst=destination)

    assert actual is destination
    np.testing.assert_array_equal(actual, expected)


def test_native_yuyv_recording_frame_falls_back_for_noncontiguous_input() -> None:
    backing = np.zeros((1080, 3840, 2), dtype=np.uint8)
    raw = backing[:, ::2]

    assert raw.shape == (1080, 1920, 2)
    assert not raw.flags.c_contiguous
    assert prepare_recording_frame_native(raw) is None
