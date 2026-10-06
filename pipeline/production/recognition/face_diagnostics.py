from __future__ import annotations

from math import log2
import cv2
import numpy as np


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

    mean_luma = float(luminance.mean())
    contrast_std = float(luminance.std())
    black_clip_ratio = float(np.mean(luminance <= 8))
    white_clip_ratio = float(np.mean(luminance >= 247))
    entropy = _entropy(luminance)
    laplacian_var = float(cv2.Laplacian(luminance, cv2.CV_64F).var())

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


def _entropy(gray: np.ndarray) -> float:
    if gray.size == 0:
        return 0.0
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).reshape(-1)
    total = float(hist.sum())
    if total <= 0.0:
        return 0.0
    probs = hist[hist > 0] / total
    return float(-sum(float(p) * log2(float(p)) for p in probs))
