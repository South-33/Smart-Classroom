from __future__ import annotations

import shutil
import sys

import cv2
import numpy as np
import pytest

from pipeline.production.preview.native_area_resize import (
    resize_bgr_1080p_to_640x360_area,
)


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or shutil.which("g++") is None,
    reason="native preview resize qualification requires Linux and g++",
)
def test_native_fixed_third_area_matches_opencv_exactly() -> None:
    rng = np.random.default_rng(20261014)
    frames = [
        np.zeros((1080, 1920, 3), dtype=np.uint8),
        np.full((1080, 1920, 3), 255, dtype=np.uint8),
        rng.integers(0, 256, (1080, 1920, 3), dtype=np.uint8),
    ]
    dst = np.empty((360, 640, 3), dtype=np.uint8)
    for frame in frames:
        expected = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
        assert resize_bgr_1080p_to_640x360_area(frame, dst)
        np.testing.assert_array_equal(dst, expected)


def test_native_fixed_third_area_declines_noncontiguous_input() -> None:
    backing = np.zeros((1080, 3840, 3), dtype=np.uint8)
    frame = backing[:, ::2]
    dst = np.empty((360, 640, 3), dtype=np.uint8)

    assert frame.shape == (1080, 1920, 3)
    assert not frame.flags.c_contiguous
    assert not resize_bgr_1080p_to_640x360_area(frame, dst)


def test_resize_preview_uses_native_fixed_third_when_qualified(monkeypatch) -> None:
    from pipeline.production.preview import publish as preview_publish

    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    dst = np.empty((360, 640, 3), dtype=np.uint8)
    calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def fake_native(source: np.ndarray, output: np.ndarray) -> bool:
        calls.append((source.shape, output.shape))
        output.fill(37)
        return True

    monkeypatch.setattr(
        preview_publish,
        "resize_bgr_1080p_to_640x360_area",
        fake_native,
    )
    resized, scale = preview_publish.resize_preview(
        frame,
        max_width=640,
        max_height=360,
        dst=dst,
    )

    assert resized is dst
    assert scale == pytest.approx(1.0 / 3.0)
    assert calls == [((1080, 1920, 3), (360, 640, 3))]
    assert np.all(dst == 37)
