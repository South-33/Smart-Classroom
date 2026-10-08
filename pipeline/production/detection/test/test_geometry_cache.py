"""A cached letterbox transform must preserve the old scalar box coordinates."""

import numpy as np

from pipeline.production.detection.prepare import (
    _original_box_geometry,
    detector_to_original_xyxy,
)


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
