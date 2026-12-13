"""Detector input samples and inverse box coordinates must stay aligned."""

import numpy as np

from pipeline.detection.prepare import (
    _original_box_geometry,
    detector_to_original_xyxy,
    detector_to_original_xyxy_batch,
    prepare_detector_frame,
)


def test_1080p_detector_canvas_preserves_every_center_pixel_and_padding() -> None:
    rng = np.random.default_rng(20261013)
    backing = rng.integers(0, 256, (1080, 1924, 3), dtype=np.uint8)
    for frame in (backing[:, :1920], backing[:, :1920].copy()):
        prepared = prepare_detector_frame(frame, 640)
        assert prepared.shape == (384, 640, 3)
        assert prepared.flags.c_contiguous
        assert np.all(prepared[:12] == 114) and np.all(prepared[372:] == 114)
        np.testing.assert_array_equal(prepared[12:372], frame[1::3, 1::3])


def _reference(box, detector_shape, original_shape):
    detector_height, detector_width = (float(value) for value in detector_shape)
    original_height, original_width = (float(value) for value in original_shape)
    gain = min(detector_height / original_height, detector_width / original_width)
    resized_width = round(original_width * gain)
    resized_height = round(original_height * gain)
    pad_x = (detector_width - resized_width) / 2.0
    pad_y = (detector_height - resized_height) / 2.0
    x1, y1, x2, y2 = (float(value) for value in box[:4])
    return (
        max(0.0, min(original_width, (x1 - pad_x) / gain)),
        max(0.0, min(original_height, (y1 - pad_y) / gain)),
        max(0.0, min(original_width, (x2 - pad_x) / gain)),
        max(0.0, min(original_height, (y2 - pad_y) / gain)),
    )


def test_cached_detector_box_geometry_matches_uncached_at_random_boundaries() -> None:
    rng = np.random.default_rng(129)
    shapes = [((384, 640), (1080, 1920)), ((352, 608), (1080, 1920)),
              ((608, 800), (1024, 1280)), ((640, 640), (480, 480)),
              ((384, 640), (768, 1366))]
    for detector_shape, original_shape in shapes:
        for _ in range(450):
            box = rng.uniform(-100, 2500, 4).astype(np.float32)
            assert detector_to_original_xyxy(box, detector_shape, original_shape) == (
                _reference(box, detector_shape, original_shape)
            )
            assert detector_to_original_xyxy(box, list(detector_shape), list(original_shape)) == (
                _reference(box, detector_shape, original_shape)
            )
        box = (0., 0., float(detector_shape[1]), float(detector_shape[0]))
        assert detector_to_original_xyxy(box, detector_shape, original_shape) == (
            _reference(box, detector_shape, original_shape)
        )
    assert _original_box_geometry.cache_info().currsize <= 32


def test_batch_detector_box_geometry_is_scalar_exact() -> None:
    rng = np.random.default_rng(20261014)
    shapes = [
        ((384, 640), (1080, 1920)),
        ((352, 608), (1080, 1920)),
        ((640, 640), (480, 640)),
    ]
    for detector_shape, original_shape in shapes:
        for count in (0, 1, 4, 12, 30, 50):
            for _ in range(40):
                boxes = rng.normal(300.0, 500.0, (count, 6)).astype(np.float32)
                expected = np.asarray(
                    [
                        detector_to_original_xyxy(
                            box, detector_shape, original_shape
                        )
                        for box in boxes
                    ],
                    dtype=np.float64,
                ).reshape(count, 4)
                actual = detector_to_original_xyxy_batch(
                    boxes, detector_shape, original_shape
                )
                np.testing.assert_array_equal(actual, expected)

    with np.testing.assert_raises(ValueError):
        detector_to_original_xyxy_batch(
            np.empty((3, 3), dtype=np.float32), (384, 640), (1080, 1920)
        )
