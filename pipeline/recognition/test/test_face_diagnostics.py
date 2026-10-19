import numpy as np
import cv2
from math import log2

from pipeline.recognition.face_diagnostics import (
    measure_aligned_face,
    measure_face_crop,
    measure_face_luma_blur,
)


def test_aligned_quality_detects_blur_without_using_the_background():
    face = np.random.default_rng(52).integers(60, 180, (112, 112, 3), dtype=np.uint8)
    clear = measure_aligned_face(face)
    blurred = measure_aligned_face(cv2.GaussianBlur(face, (21, 21), 5))
    assert clear["aligned_laplacian_var"] > blurred["aligned_laplacian_var"] * 10
    face[:44] = 255
    face[96:] = 0
    face[:, :32] = 255
    face[:, 80:] = 0
    assert measure_aligned_face(face) == clear


def test_background_and_one_clear_side_cannot_hide_a_bad_face():
    from pipeline.recognition.candidate_profiles import sample_quality

    face = np.random.default_rng(53).integers(60, 180, (112, 112, 3), dtype=np.uint8)
    for defect, expected in (("dark", "Low light"), ("blurred", "Low sharpness"), ("bright", "Too bright")):
        candidate = face.copy()
        if defect == "dark":
            candidate[44:96, 32:56] = 20
        elif defect == "bright":
            candidate[44:96, 32:56] = 230
        else:
            candidate[44:96, 32:56] = cv2.GaussianBlur(candidate[44:96, 32:56], (21, 21), 5)
        quality = sample_quality({**measure_aligned_face(candidate), "inter_eye_distance_px": 45}, [0, 0, 112, 112])
        assert not quality["eligible"]
        assert expected in quality["defects"]


def test_color_noise_does_not_count_as_useful_face_detail():
    from pipeline.recognition.candidate_profiles import sample_quality

    rng = np.random.default_rng(701)
    color = rng.integers(70, 186, (112, 112, 3), dtype=np.uint8)
    color[..., 0] = rng.integers(110, 131, (112, 112), dtype=np.uint8)
    corrupted = cv2.cvtColor(color, cv2.COLOR_YCrCb2BGR)
    clean = cv2.cvtColor(color[..., 0], cv2.COLOR_GRAY2BGR)
    clean_metrics = measure_aligned_face(clean)
    bad_metrics = measure_aligned_face(corrupted)
    assert clean_metrics["aligned_chroma_noise_ratio"] < 1
    assert bad_metrics["aligned_chroma_noise_ratio"] > 4
    quality = sample_quality({**bad_metrics, "inter_eye_distance_px": 45}, [0, 0, 112, 112])
    assert "Color noise" in quality["defects"]


def _scalar_entropy(gray: np.ndarray) -> float:
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).reshape(-1)
    total = float(hist.sum())
    if total <= 0.0:
        return 0.0
    probs = hist[hist > 0] / total
    return float(-sum(float(p) * log2(float(p)) for p in probs))


def test_full_face_diagnostics_match_prior_pixel_measurements() -> None:
    rng = np.random.default_rng(521)
    landmarks = np.array([[15., 18.], [35., 18.], [24., 28.]], dtype=np.float32)
    for height, width in ((1, 1), (1, 100), (10, 20), (60, 96), (112, 112), (192, 240), (320, 320)):
        crops = [rng.integers(0, 256, (height, width, 3), np.uint8) for _ in range(100)]
        crops.extend(np.full((height, width, 3), value, np.uint8) for value in (0, 8, 127, 247, 255))
        if (height, width) == (192, 240):
            tie = np.full((100, 200, 3), 6, np.uint8)
            tie[0, 0] = 7  # Real mean-luma midpoint at the published precision.
            crops.append(tie)
        for crop in crops:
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
            assert measure_face_luma_blur(crop) == {
                "laplacian_var": expected["laplacian_var"],
                "mean_luma": expected["mean_luma"],
            }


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
