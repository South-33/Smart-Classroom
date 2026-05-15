from __future__ import annotations

from dataclasses import dataclass, field
from math import log2

import cv2
import numpy as np

from .config import FaceQualityConfig


@dataclass(frozen=True, slots=True)
class FaceQualityResult:
    passed: bool
    usable_for_liveness: bool
    usable_for_face_id: bool
    quality_score: float
    reasons: list[str] = field(default_factory=list)
    metrics: dict[str, float | int | None] = field(default_factory=dict)


class FaceQualityGate:
    """Cheap, deterministic gate for deciding whether a face crop is worth using."""

    def __init__(self, config: FaceQualityConfig) -> None:
        self.config = config

    def evaluate(
        self,
        *,
        frame: np.ndarray,
        face_bbox: tuple[int, int, int, int],
        face_crop: np.ndarray,
        landmarks: np.ndarray | None = None,
    ) -> FaceQualityResult:
        if not self.config.enabled:
            return FaceQualityResult(
                passed=True,
                usable_for_liveness=True,
                usable_for_face_id=True,
                quality_score=1.0,
                reasons=[],
                metrics={},
            )

        x1, y1, x2, y2 = face_bbox
        bbox_width = max(0, int(x2 - x1))
        bbox_height = max(0, int(y2 - y1))
        min_face_side = min(bbox_width, bbox_height)
        frame_height, frame_width = frame.shape[:2]

        points = _as_landmarks(landmarks)
        eye_distance = _inter_eye_distance(points)
        nose_offset_ratio = _nose_offset_ratio(points, eye_distance)
        landmark_spread_ratio = _landmark_spread_ratio(points, min_face_side)
        landmarks_ok = _landmarks_are_sane(points, eye_distance)
        edge_touch_ratio = _edge_touch_ratio(face_bbox, frame_width, frame_height, min_face_side)

        luminance = _luminance(face_crop)
        if luminance.size == 0:
            return FaceQualityResult(
                passed=False,
                usable_for_liveness=False,
                usable_for_face_id=False,
                quality_score=0.0,
                reasons=["bad_landmarks"],
                metrics={
                    "bbox_width": bbox_width,
                    "bbox_height": bbox_height,
                    "min_face_side_px": min_face_side,
                },
            )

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

        reasons: list[str] = []
        if min_face_side < self.config.min_face_box_px:
            reasons.append("face_too_small")
        if eye_distance is None or eye_distance < self.config.min_inter_eye_distance_px:
            reasons.append("eyes_too_close")
        if not landmarks_ok or landmark_spread_ratio is None or landmark_spread_ratio < 0.16:
            reasons.append("bad_landmarks")
        if nose_offset_ratio is not None and nose_offset_ratio > self.config.max_nose_offset_ratio:
            reasons.append("profile_or_cheek")
        if edge_touch_ratio > self.config.max_crop_edge_touch_ratio:
            reasons.append("crop_cut_off")
        if laplacian_var < self.config.blur_laplacian_reject_below:
            reasons.append("blurry")
        if mean_luma > self.config.mean_luma_reject_above or white_clip_ratio > self.config.white_clip_ratio_reject_above:
            reasons.append("overexposed")
        if contrast_std < self.config.contrast_std_reject_below:
            reasons.append("low_contrast")
        if entropy < self.config.entropy_reject_below:
            reasons.append("low_entropy")
        if (
            mean_luma < self.config.mean_luma_reject_below
            and contrast_std < self.config.contrast_std_reject_below
            and entropy < self.config.entropy_reject_below
        ) or (
            black_clip_ratio > self.config.black_clip_ratio_reject_above
            and contrast_std < self.config.contrast_std_good_above
        ):
            reasons.append("too_dark_flat")

        scores = [
            _ramp(float(min_face_side), self.config.min_face_box_px, self.config.min_face_box_px * 2.0),
            _ramp(float(eye_distance or 0.0), self.config.min_inter_eye_distance_px, self.config.min_inter_eye_distance_px * 2.0),
            _inverse_ramp(float(nose_offset_ratio or 0.0), self.config.max_nose_offset_ratio, self.config.max_nose_offset_ratio * 1.7),
            _inverse_ramp(float(edge_touch_ratio), self.config.max_crop_edge_touch_ratio, min(1.0, self.config.max_crop_edge_touch_ratio * 3.0 + 0.02)),
            _ramp(laplacian_var, self.config.blur_laplacian_reject_below, self.config.blur_laplacian_good_above),
            _exposure_score(mean_luma, self.config.mean_luma_reject_below, self.config.mean_luma_reject_above),
            _ramp(contrast_std, self.config.contrast_std_reject_below, self.config.contrast_std_good_above),
            _ramp(entropy, self.config.entropy_reject_below, self.config.entropy_good_above),
            _inverse_ramp(black_clip_ratio, self.config.black_clip_ratio_reject_above, 1.0),
            _inverse_ramp(white_clip_ratio, self.config.white_clip_ratio_reject_above, 1.0),
        ]
        quality_score = round(float(sum(scores) / len(scores)), 4)

        hard_reasons = {
            "face_too_small",
            "eyes_too_close",
            "bad_landmarks",
            "profile_or_cheek",
            "crop_cut_off",
            "blurry",
            "too_dark_flat",
            "overexposed",
        }
        hard_failed = any(reason in hard_reasons for reason in reasons)
        usable_for_liveness = (not hard_failed) and quality_score >= self.config.min_quality_score_for_liveness
        usable_for_face_id = (not hard_failed) and quality_score >= self.config.min_quality_score_for_face_id
        if self.config.allow_liveness_when_face_id_borderline:
            usable_for_liveness = (not hard_failed) and quality_score >= self.config.min_quality_score_for_liveness
        else:
            usable_for_liveness = usable_for_liveness and usable_for_face_id

        passed = usable_for_liveness and usable_for_face_id
        if not passed and not reasons:
            reasons.append("low_quality_score")

        return FaceQualityResult(
            passed=passed,
            usable_for_liveness=usable_for_liveness,
            usable_for_face_id=usable_for_face_id,
            quality_score=quality_score,
            reasons=sorted(set(reasons), key=reasons.index),
            metrics=metrics,
        )


def _as_landmarks(landmarks: np.ndarray | None) -> np.ndarray | None:
    if landmarks is None:
        return None
    points = np.asarray(landmarks, dtype=np.float32).reshape(-1, 2)
    if points.shape[0] < 5 or not np.isfinite(points[:5]).all():
        return None
    return points[:5]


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


def _landmarks_are_sane(points: np.ndarray | None, eye_distance: float | None) -> bool:
    if points is None or eye_distance is None or eye_distance <= 1e-6:
        return False
    left_eye, right_eye, nose, left_mouth, right_mouth = points[:5]
    eye_mid = (left_eye + right_eye) / 2.0
    mouth_mid = (left_mouth + right_mouth) / 2.0
    eye_line_y = float(eye_mid[1])
    if float(nose[1]) < eye_line_y - (eye_distance * 0.20):
        return False
    if float(mouth_mid[1]) <= float(nose[1]):
        return False
    mouth_width = float(np.linalg.norm(right_mouth - left_mouth))
    if mouth_width < eye_distance * 0.25:
        return False
    return True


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


def _ramp(value: float, reject: float, good: float) -> float:
    if good <= reject:
        return 1.0 if value >= good else 0.0
    return max(0.0, min(1.0, (value - reject) / (good - reject)))


def _inverse_ramp(value: float, good_max: float, reject: float) -> float:
    if reject <= good_max:
        return 1.0 if value <= good_max else 0.0
    return max(0.0, min(1.0, 1.0 - ((value - good_max) / (reject - good_max))))


def _exposure_score(mean_luma: float, low: float, high: float) -> float:
    if mean_luma < low:
        return _ramp(mean_luma, 0.0, low)
    if mean_luma > high:
        return _inverse_ramp(mean_luma, high, 255.0)
    center = (low + high) / 2.0
    half = max(1.0, (high - low) / 2.0)
    return max(0.0, min(1.0, 1.0 - (abs(mean_luma - center) / (half * 1.4))))
