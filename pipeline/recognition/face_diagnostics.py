from __future__ import annotations

from math import floor, log2
import cv2
import numpy as np


def measure_aligned_face(face: np.ndarray) -> dict[str, float]:
    """Measure retained AdaFace pixels at one scale, away from hair/background.

    A small smoothing pass reduces sensor/JPEG noise before sharpness metering.
    These are capture diagnostics, not an identity confidence or blur diagnosis.
    """
    if face.shape != (112, 112, 3) or face.dtype != np.uint8:
        raise ValueError("Aligned face must be a 112x112 uint8 BGR image")
    # Cover the canonical eyes, nose and mouth, excluding the outer face box.
    # Both sides must carry detail; a bright, textured background on one side
    # must not compensate for a dark or blurred face on the other.
    gray = _luminance(face)[44:96, 32:80]
    halves = np.hsplit(gray, 2)
    means = [float(half.mean()) for half in halves]
    color = cv2.cvtColor(face[44:96, 32:80], cv2.COLOR_BGR2YCrCb).astype(np.float32)
    residual = color - cv2.GaussianBlur(color, (3, 3), 0.7)
    energy = np.mean(residual * residual, axis=(0, 1))
    return {
        "aligned_chroma_noise_ratio": round(float(energy[1:].mean() / max(float(energy[0]), 1.0)), 4),
        "aligned_laplacian_var": round(min(
            _laplacian_variance(cv2.GaussianBlur(half, (3, 3), 0.7))
            for half in halves
        ), 4),
        "aligned_mean_luma": round(float(gray.mean()), 4),
        "aligned_min_half_luma": round(min(means), 4),
        "aligned_max_half_luma": round(max(means), 4),
        "aligned_black_clip_ratio": round(float(np.mean(gray <= 8)), 4),
        "aligned_white_clip_ratio": round(float(np.mean(gray >= 247)), 4),
    }


def measure_face_luma_blur(face_crop: np.ndarray) -> dict[str, float]:
    """Measure only the two pixel diagnostics consumed by enrollment.

    Keep the same grayscale, native moment/Laplacian implementations and public
    four-decimal values as :func:`measure_face_crop`, without computing the
    live-only histogram, entropy, contrast or geometry diagnostics.
    """
    luminance = _luminance(face_crop)
    if luminance.size == 0:
        raise ValueError("Cannot measure an empty face crop")
    mean_luma, _contrast_std = _gray_mean_std(luminance)
    laplacian_var = _laplacian_variance(luminance)
    return {
        "laplacian_var": round(laplacian_var, 4),
        "mean_luma": round(mean_luma, 4),
    }


def measure_face_crop(
    face_crop: np.ndarray,
    face_bbox: tuple[int, int, int, int],
    landmarks: np.ndarray,
    frame_shape: tuple[int, ...],
) -> dict[str, float | int | None]:
    """Measure a valid pose crop once. These values never reject model input."""
    x1, y1, x2, y2 = face_bbox
    bbox_width = max(0, int(x2 - x1))
    bbox_height = max(0, int(y2 - y1))
    min_face_side = min(bbox_width, bbox_height)
    frame_height, frame_width = frame_shape[:2]

    points = _as_landmarks(landmarks)
    eye_distance = _inter_eye_distance(points)
    nose_offset_ratio = _nose_offset_ratio(points, eye_distance)
    landmark_spread_ratio = _landmark_spread_ratio(points, min_face_side)
    edge_touch_ratio = _edge_touch_ratio(face_bbox, frame_width, frame_height, min_face_side)

    luminance = _luminance(face_crop)
    if luminance.size == 0:
        raise ValueError("Cannot measure an empty face crop")

    mean_luma, contrast_std = _gray_mean_std(luminance)
    # One uint8 histogram supplies both clipping fractions and entropy.
    # Recomputing two full-image boolean masks and a separate histogram
    # needlessly scanned the same native face crop three more times.
    histogram = cv2.calcHist([luminance], [0], None, [256], [0, 256]).reshape(-1)
    histogram_total = float(histogram.sum())
    black_clip_ratio = float(histogram[:9].sum()) / histogram_total
    white_clip_ratio = float(histogram[247:].sum()) / histogram_total
    entropy = _entropy_from_histogram(histogram, histogram_total)
    laplacian_var = _laplacian_variance(luminance)

    metrics: dict[str, float | int | None] = {
        "bbox_width": bbox_width,
        "bbox_height": bbox_height,
        "min_face_side_px": min_face_side,
        "inter_eye_distance_px": None if eye_distance is None else round(float(eye_distance), 3),
        "nose_offset_ratio": None if nose_offset_ratio is None else round(float(nose_offset_ratio), 4),
        "landmark_spread_ratio": None if landmark_spread_ratio is None else round(float(landmark_spread_ratio), 4),
        "edge_touch_ratio": round(float(edge_touch_ratio), 4),
        "laplacian_var": round(laplacian_var, 4),
        "mean_luma": round(mean_luma, 4),
        "contrast_std": round(contrast_std, 4),
        "black_clip_ratio": round(black_clip_ratio, 4),
        "white_clip_ratio": round(white_clip_ratio, 4),
        "entropy": round(entropy, 4),
    }

    return metrics


def _as_landmarks(landmarks: np.ndarray | None) -> np.ndarray | None:
    if landmarks is None:
        return None
    points = np.asarray(landmarks, dtype=np.float32).reshape(-1, 2)
    if points.shape[0] < 3 or not np.isfinite(points).all():
        return None
    return points


def _inter_eye_distance(points: np.ndarray | None) -> float | None:
    if points is None:
        return None
    return float(np.linalg.norm(points[1] - points[0]))


def _nose_offset_ratio(points: np.ndarray | None, eye_distance: float | None) -> float | None:
    if points is None or eye_distance is None or eye_distance <= 1e-6:
        return None
    eye_mid_x = float((points[0, 0] + points[1, 0]) / 2.0)
    nose_x = float(points[2, 0])
    return abs(nose_x - eye_mid_x) / eye_distance


def _landmark_spread_ratio(points: np.ndarray | None, min_face_side: int) -> float | None:
    if points is None or min_face_side <= 0:
        return None
    spread_x = float(points[:, 0].max() - points[:, 0].min())
    spread_y = float(points[:, 1].max() - points[:, 1].min())
    return min(spread_x, spread_y) / float(min_face_side)


def _edge_touch_ratio(
    bbox: tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
    min_face_side: int,
) -> float:
    if min_face_side <= 0:
        return 1.0
    x1, y1, x2, y2 = bbox
    edge_gap = min(x1, y1, max(0, frame_width - x2), max(0, frame_height - y2))
    if edge_gap >= 2:
        return 0.0
    return (2.0 - float(edge_gap)) / float(max(2, min_face_side))


def _luminance(face_crop: np.ndarray) -> np.ndarray:
    if face_crop.size == 0:
        return np.empty((0,), dtype=np.uint8)
    if len(face_crop.shape) == 2:
        return face_crop.astype(np.uint8)
    return cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)


def _gray_mean_std(gray: np.ndarray) -> tuple[float, float]:
    """Measure both moments in OpenCV, preserving decimal diagnostic output."""
    means, stds = cv2.meanStdDev(gray)
    mean = float(means[0, 0])
    std = float(stds[0, 0])
    # OpenCV and NumPy can differ by a few ulps. Only re-evaluate a moment
    # near a 4-decimal tie, where that difference could change the public
    # rounded face metric. This is numerical equivalence, not a quality gate.
    if _near_metric_rounding_tie(mean):
        mean = float(gray.mean())
    if _near_metric_rounding_tie(std):
        std = float(gray.std())
    return mean, std


def _near_metric_rounding_tie(value: float) -> bool:
    scaled = value * 10_000.0
    return abs(scaled - floor(scaled) - 0.5) <= 1e-6


def _laplacian_variance(gray: np.ndarray) -> float:
    """Retain exact 8-bit-image Laplacian values in smaller native storage.

    A 3x3 ksize=1 Laplacian of uint8 pixels is in [-1020, 1020], so
    signed 16-bit pixels are exactly equal to the former CV_64F result.
    The non-uint8 fallback preserves the original behavior for other callers.
    """
    laplacian = cv2.Laplacian(
        gray,
        cv2.CV_16S if gray.dtype == np.uint8 else cv2.CV_64F,
    )
    _, std = cv2.meanStdDev(laplacian)
    variance = float(std[0, 0]) ** 2
    if _near_metric_rounding_tie(variance):
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return variance


def _entropy_from_histogram(hist: np.ndarray, total: float) -> float:
    if total <= 0.0:
        return 0.0
    probs = hist[hist > 0] / total
    # Histograms are already NumPy arrays. Evaluating the 0..256 entropy
    # terms in a Python loop creates per-bin interpreter overhead for every
    # face crop; float64 arithmetic preserves the published 4-decimal metric.
    probabilities = probs.astype(np.float64)
    entropy = float(-(probabilities * np.log2(probabilities)).sum())
    if _near_metric_rounding_tie(entropy):
        # Preserve the old Python reduction order at a rare decimal tie.
        return float(-sum(float(p) * log2(float(p)) for p in probs))
    return entropy
