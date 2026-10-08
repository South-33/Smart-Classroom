import numpy as np
import cv2
from math import log2

from pipeline.production.recognition.face_diagnostics import (
    _entropy,
    _gray_mean_std,
    _laplacian_variance,
    _near_metric_rounding_tie,
    measure_face_crop,
)


def _scalar_entropy(gray: np.ndarray) -> float:
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).reshape(-1)
    total = float(hist.sum())
    if total <= 0.0:
        return 0.0
    probs = hist[hist > 0] / total
    return float(-sum(float(p) * log2(float(p)) for p in probs))


def test_vectorized_entropy_retains_reported_face_metrics() -> None:
    """Keep the exact 4-decimal metric, including flat and clipped images."""
    rng = np.random.default_rng(20261008)
    for height, width in ((1, 1), (10, 20), (48, 60), (112, 112), (240, 300)):
        for _ in range(300):
            gray = rng.integers(0, 256, (height, width), dtype=np.uint8)
            current = _entropy(gray)
            original = _scalar_entropy(gray)
            assert abs(current - original) <= 1e-12
            assert round(current, 4) == round(original, 4)
        for value in (0, 8, 127, 247, 255):
            flat = np.full((height, width), value, dtype=np.uint8)
            assert _entropy(flat) == _scalar_entropy(flat) == 0.0


def test_entropy_rounding_tie_uses_exact_old_scalar_reduction(monkeypatch) -> None:
    from pipeline.production.recognition import face_diagnostics as diagnostics

    rng = np.random.default_rng(129)
    gray = rng.integers(0, 256, (89, 91), dtype=np.uint8)
    monkeypatch.setattr(diagnostics, "_near_metric_rounding_tie", lambda _value: True)
    assert _entropy(gray) == _scalar_entropy(gray)


def test_native_face_diagnostic_entropy_matches_scalar_reference() -> None:
    rng = np.random.default_rng(98)
    face_crop = rng.integers(0, 256, (88, 105, 3), dtype=np.uint8)
    metrics = measure_face_crop(
        face_crop, (10, 20, 115, 108),
        np.array([[28., 49.], [74., 49.], [52., 68.]]), (1080, 1920, 3),
    )
    assert metrics["entropy"] == round(_scalar_entropy(cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)), 4)


def test_opencv_face_mean_and_variation_retain_old_four_decimal_values() -> None:
    rng = np.random.default_rng(20261008)
    for height, width in ((1, 1), (9, 16), (48, 48), (80, 150), (112, 112), (192, 192)):
        for _ in range(220):
            gray = rng.integers(0, 256, (height, width), dtype=np.uint8)
            mean, std = _gray_mean_std(gray)
            assert round(mean, 4) == round(float(gray.mean()), 4)
            assert round(std, 4) == round(float(gray.std()), 4)
        for value in (0, 8, 127, 247, 255):
            gray = np.full((height, width), value, dtype=np.uint8)
            mean, std = _gray_mean_std(gray)
            assert (round(mean, 4), round(std, 4)) == (
                round(float(gray.mean()), 4), round(float(gray.std()), 4),
            )


def test_face_moment_rounding_fallback_is_used_at_a_true_tie(monkeypatch) -> None:
    from pipeline.production.recognition import face_diagnostics as diagnostics

    # Force an OpenCV/NumPy last-bit difference at 4-decimal midpoint. The
    # fallback must reproduce the original source-array reduction exactly.
    assert _near_metric_rounding_tie(6.00005)
    gray = np.array([[5, 6, 7]], dtype=np.uint8)
    monkeypatch.setattr(
        diagnostics.cv2, "meanStdDev",
        lambda *_args: (np.array([[6.00005]]), np.array([[0.81655]])),
    )
    mean, std = _gray_mean_std(gray)
    assert mean == float(gray.mean())
    assert std == float(gray.std())


def test_full_face_diagnostics_match_prior_pixel_measurements() -> None:
    rng = np.random.default_rng(521)
    landmarks = np.array([[15., 18.], [35., 18.], [24., 28.]], dtype=np.float32)
    for height, width in ((10, 20), (60, 96), (112, 112), (192, 240), (320, 320)):
        for _ in range(30):
            crop = rng.integers(0, 256, (height, width, 3), np.uint8)
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            metrics = measure_face_crop(crop, (20, 30, 20 + width, 30 + height),
                                        landmarks, (1080, 1920, 3))
            expected = {
                "mean_luma": round(float(gray.mean()), 4),
                "contrast_std": round(float(gray.std()), 4),
                "black_clip_ratio": round(float(np.mean(gray <= 8)), 4),
                "white_clip_ratio": round(float(np.mean(gray >= 247)), 4),
                "entropy": round(_scalar_entropy(gray), 4),
                "laplacian_var": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 4),
            }
            assert {key: metrics[key] for key in expected} == expected


def test_laplacian_variance_matches_numpy_and_handles_rounding_ties() -> None:
    rng = np.random.default_rng(721)
    for shape in ((1, 1), (48, 48), (112, 112), (200, 250)):
        for _ in range(70):
            gray = rng.integers(0, 256, shape, dtype=np.uint8)
            expected = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            actual = _laplacian_variance(gray)
            assert round(actual, 4) == round(expected, 4)


def test_16bit_laplacian_pixels_equal_original_float64_kernel_exactly() -> None:
    rng = np.random.default_rng(812)
    for shape in ((1, 1), (1, 100), (33, 35), (112, 112), (190, 244), (320, 320)):
        test_images = [rng.integers(0, 256, shape, dtype=np.uint8) for _ in range(40)]
        test_images.extend(np.full(shape, value, np.uint8) for value in (0, 1, 127, 255))
        alternating = np.indices(shape).sum(axis=0) % 2 * 255
        test_images.append(alternating.astype(np.uint8))
        for gray in test_images:
            original = cv2.Laplacian(gray, cv2.CV_64F)
            compact = cv2.Laplacian(gray, cv2.CV_16S)
            np.testing.assert_array_equal(compact, original)
            assert round(_laplacian_variance(gray), 4) == round(float(original.var()), 4)


def test_dark_flat_crop_keeps_native_measurements_without_admission_policy():
    crop = np.zeros((50, 60, 3), dtype=np.uint8)
    metrics = measure_face_crop(
        crop, (100, 200, 160, 250),
        np.array([[110, 210], [140, 210], [125, 230]]), (1080, 1920, 3),
    )
    assert metrics["mean_luma"] == 0
    assert metrics["laplacian_var"] == 0
    assert metrics["bbox_width"] == 60
    assert metrics["inter_eye_distance_px"] == 30
