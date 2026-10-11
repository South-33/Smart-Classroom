import cv2
import numpy as np

from pipeline.production.cameras.yuyv import (
    is_yuyv_frame,
    materialize_region_bgr,
    prepare_qualified_detector_frame,
    sample_region_bgr,
    yuyv_to_bgr,
)
from pipeline.production.cameras.adaptive_exposure import _scene_region, _scene_sample_stats
from pipeline.production.detection.prepare import prepare_detector_frame


def test_qualified_yuyv_detector_view_matches_existing_bgr_letterbox_exactly() -> None:
    raw = np.random.default_rng(20261012).integers(
        0, 256, (1080, 1920, 2), dtype=np.uint8
    )
    bgr = cv2.cvtColor(raw, cv2.COLOR_YUV2BGR_YUY2)
    expected = prepare_detector_frame(bgr, 640)
    actual = prepare_qualified_detector_frame(raw, 640)
    np.testing.assert_array_equal(actual, expected)


def test_yuyv_materialization_has_existing_bgr_shape() -> None:
    raw = np.zeros((1080, 1920, 2), dtype=np.uint8)
    raw[..., 0] = 32
    raw[..., 1] = 128
    assert is_yuyv_frame(raw)
    bgr = yuyv_to_bgr(raw)
    assert bgr.shape == (1080, 1920, 3)
    assert bgr.dtype == np.uint8


def test_yuyv_region_materialization_matches_full_conversion_exactly() -> None:
    raw = np.random.default_rng(20261012).integers(
        0, 256, (1080, 1920, 2), dtype=np.uint8
    )
    bgr = yuyv_to_bgr(raw)
    for bbox in ((21, 19, 181, 199), (400, 200, 601, 433), (0, 0, 1920, 1080)):
        x1, y1, x2, y2 = bbox
        np.testing.assert_array_equal(
            materialize_region_bgr(raw, bbox),
            bgr[y1:y2, x1:x2],
        )


def test_yuyv_sparse_region_matches_existing_bgr_sampling_exactly() -> None:
    raw = np.random.default_rng(20261013).integers(
        0, 256, (1080, 1920, 2), dtype=np.uint8
    )
    bbox = (137, 91, 1744, 967)
    bgr = yuyv_to_bgr(raw)
    x1, y1, x2, y2 = bbox
    crop = bgr[y1:y2, x1:x2]
    expected = crop[:: max(1, crop.shape[0] // 48), :: max(1, crop.shape[1] // 48)]
    np.testing.assert_array_equal(sample_region_bgr(raw, bbox), expected)


def test_yuyv_scene_meter_matches_existing_bgr_stats_exactly() -> None:
    raw = np.random.default_rng(20261014).integers(
        0, 256, (1080, 1920, 2), dtype=np.uint8
    )
    bgr = yuyv_to_bgr(raw)
    assert _scene_region(raw.shape) == _scene_region(bgr.shape)
    assert _scene_sample_stats(raw, 25.0) == _scene_sample_stats(bgr, 25.0)
