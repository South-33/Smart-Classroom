"""Three-point face alignment from the shared production pose output."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np

from pipeline.runtime.config import FaceConfig
from pipeline.pose.pose import estimate_face_pose
from pipeline.runtime.types import PersonTrack
from pipeline.runtime.config import DEFAULT_TOPDOWN_POSE_ENGINE_BATCH
from pipeline.runtime.utils import clamp_box
from pipeline.recognition.face_diagnostics import (
    measure_face_crop,
    measure_face_luma_blur,
)
from pipeline.recognition.adaface_embedder import _FaceDetection, AdaFaceEmbedder


POSE_NOSE = 0
POSE_LEFT_EYE = 1
POSE_RIGHT_EYE = 2
MIN_POSE_EYE_SPAN_PX = 20.0
DEFAULT_TARGET_EYE_NOSE = (
    (38.2946, 51.6963),
    (73.5318, 51.5014),
    (56.0252, 71.7366),
)
_DEFAULT_TARGET_POINTS = np.asarray(DEFAULT_TARGET_EYE_NOSE, dtype=np.float32)
_DEFAULT_TARGET_POINTS.setflags(write=False)

# AdaFace uses the ArcFace 112x112 landmark convention.  The source landmarks
# are intentionally kept to eyes+nose for the pose experiment; the two mouth
# points are predicted only after the transform has been fitted.
ADAFACE_LANDMARKS = np.asarray(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


@dataclass(frozen=True, slots=True)
class PoseFaceGeometry:
    """Cheap pose-derived face geometry before pixels are aligned or scored."""

    bbox: tuple[int, int, int, int]
    confidence: float
    score: float
    source_landmarks: np.ndarray
    landmarks: np.ndarray
    transform: np.ndarray


@dataclass(frozen=True, slots=True)
class PoseFaceOpportunity:
    """Small copied face ROI plus pose geometry for deferred recognition."""

    bbox: tuple[int, int, int, int]
    frame_shape: tuple[int, int, int]
    confidence: float
    landmarks: np.ndarray
    transform: np.ndarray
    crop: np.ndarray
    alignment_crop: np.ndarray
    source_landmarks: np.ndarray
    score: float


@dataclass(frozen=True, slots=True)
class PoseFaceCalibration:
    """Geometry and confidence gates for a pose-derived face candidate."""

    min_keypoint_confidence: float = 0.45
    min_eye_span_ratio: float = 0.025
    max_nose_offset_ratio: float | None = None
    max_calibration_disagreement_ratio: float | None = None
    target_eye_nose: tuple[tuple[float, float], ...] = DEFAULT_TARGET_EYE_NOSE
    # Optional diagnostic model fitted from pose points to the five-point alignment
    # landmarks.  It is deliberately not populated by the production config.
    # The tuple form keeps this calibration immutable and JSON-friendly.
    landmark_coefficients: tuple[tuple[float, ...], ...] | None = None
    # Optional camera/stream-specific diagnostic models.  A production caller
    # must bind the selected stream explicitly; the global model remains the
    # safe fallback for experiments that do not have a camera profile.
    stream_landmark_coefficients: tuple[
        tuple[int, tuple[tuple[float, ...], ...]], ...
    ] = ()

    def target_points(self) -> np.ndarray:
        points = np.asarray(self.target_eye_nose, dtype=np.float32)
        if points.shape != (3, 2) or not np.isfinite(points).all():
            raise ValueError("target_eye_nose must contain three finite 2D points")
        return points

    @classmethod
    def from_json(
        cls,
        path: str | Path,
        *,
        min_keypoint_confidence: float = 0.45,
        min_eye_span_ratio: float = 0.025,
        max_nose_offset_ratio: float | None = None,
        max_calibration_disagreement_ratio: float | None = None,
    ) -> "PoseFaceCalibration":
        """Load an explicitly fitted, experimental calibration model."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        model = payload.get("model")
        if not isinstance(model, dict):
            raise ValueError("calibration payload must contain a model object")

        def parse_coefficients(raw: object, label: str) -> tuple[tuple[float, ...], ...]:
            if not isinstance(raw, list) or len(raw) != 7:
                raise ValueError(f"{label} must contain seven coefficient rows")
            normalized: list[tuple[float, ...]] = []
            for row in raw:
                if not isinstance(row, list) or len(row) != 10:
                    raise ValueError(
                        f"{label} coefficient rows must contain ten values"
                    )
                values = tuple(float(value) for value in row)
                if not np.isfinite(values).all():
                    raise ValueError(f"{label} coefficients must be finite")
                normalized.append(values)
            return tuple(normalized)

        global_coefficients = parse_coefficients(
            model.get("global_coefficients"),
            "global_coefficients",
        )
        stream_coefficients: list[tuple[int, tuple[tuple[float, ...], ...]]] = []
        raw_stream_coefficients = model.get("stream_coefficients", {})
        if raw_stream_coefficients is not None:
            if not isinstance(raw_stream_coefficients, dict):
                raise ValueError("stream_coefficients must be an object")
            for raw_index, raw_coefficients in raw_stream_coefficients.items():
                try:
                    stream_index = int(raw_index)
                except (TypeError, ValueError) as exc:
                    raise ValueError("stream calibration keys must be integers") from exc
                stream_coefficients.append(
                    (
                        stream_index,
                        parse_coefficients(raw_coefficients, f"stream_{stream_index}"),
                    )
                )
        return cls(
            min_keypoint_confidence=float(min_keypoint_confidence),
            min_eye_span_ratio=float(min_eye_span_ratio),
            max_nose_offset_ratio=(
                None
                if max_nose_offset_ratio is None
                else float(max_nose_offset_ratio)
            ),
            max_calibration_disagreement_ratio=(
                None
                if max_calibration_disagreement_ratio is None
                else float(max_calibration_disagreement_ratio)
            ),
            landmark_coefficients=global_coefficients,
            stream_landmark_coefficients=tuple(sorted(stream_coefficients)),
        )

    def for_stream(self, stream_index: int | None) -> "PoseFaceCalibration":
        """Return the camera-specific model, or this calibration if absent."""
        if stream_index is None or not self.stream_landmark_coefficients:
            return self
        for candidate_index, coefficients in self.stream_landmark_coefficients:
            if candidate_index == int(stream_index):
                return replace(
                    self,
                    landmark_coefficients=coefficients,
                    stream_landmark_coefficients=(),
                )
        return self

    def predict_landmarks(
        self,
        pose_eye_nose: np.ndarray,
        person_bbox: tuple[int, int, int, int],
    ) -> np.ndarray | None:
        """Predict five full-frame landmarks from normalized pose points."""
        if self.landmark_coefficients is None:
            return None
        try:
            points = np.asarray(pose_eye_nose, dtype=np.float64).reshape(3, 2)
            bbox = np.asarray(person_bbox, dtype=np.float64).reshape(4)
        except (TypeError, ValueError):
            return None
        if not np.isfinite(points).all() or not np.isfinite(bbox).all():
            return None
        x1, y1, x2, y2 = bbox
        width = max(1.0, x2 - x1)
        height = max(1.0, y2 - y1)
        normalized = points.copy()
        normalized[:, 0] = (normalized[:, 0] - x1) / width
        normalized[:, 1] = (normalized[:, 1] - y1) / height
        features = np.concatenate([normalized.reshape(-1), [1.0]])
        coefficients = np.asarray(self.landmark_coefficients, dtype=np.float64)
        predicted = (features @ coefficients).reshape(5, 2)
        predicted[:, 0] = predicted[:, 0] * width + x1
        predicted[:, 1] = predicted[:, 1] * height + y1
        if not np.isfinite(predicted).all():
            return None
        return predicted.astype(np.float32)


def _normalize_eye_nose(points: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Normalize already-selected [left eye, right eye, nose] points."""
    if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] < 2:
        return None
    if points.shape[1] >= 3:
        confidence = points[:3, 2].copy()
    else:
        confidence = np.ones(3, dtype=np.float32)
    coordinates = points[:3, :2].copy()
    if not np.isfinite(coordinates).all() or not np.isfinite(confidence).all():
        return None
    # Mirrored input or an occasional left/right pose swap should not make the
    # alignment reflect the face.  The face model consumes image-left first.
    if coordinates[0, 0] > coordinates[1, 0]:
        coordinates[[0, 1]] = coordinates[[1, 0]]
        confidence[[0, 1]] = confidence[[1, 0]]
    return coordinates, confidence


def _ordered_pose_eye_nose(keypoints: object) -> tuple[np.ndarray, np.ndarray] | None:
    """Return COCO pose eye/nose coordinates and confidences in image order."""
    try:
        # Camera tracks keep their 17 pose joints as Python tuples. Do not
        # materialize all 17 joints only to select three face landmarks.
        if isinstance(keypoints, (tuple, list)) and len(keypoints) > POSE_RIGHT_EYE:
            points = np.asarray(
                (keypoints[POSE_LEFT_EYE], keypoints[POSE_RIGHT_EYE], keypoints[POSE_NOSE]),
                dtype=np.float32,
            )
            return _normalize_eye_nose(points)
        points = np.asarray(keypoints, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if points.ndim != 2 or points.shape[0] <= POSE_RIGHT_EYE or points.shape[1] < 2:
        return None
    return _normalize_eye_nose(points[[POSE_LEFT_EYE, POSE_RIGHT_EYE, POSE_NOSE]])


def ambiguous_pose_face_tracks(tracks: list[PersonTrack]) -> set[int]:
    """Reject two body tracks claiming effectively the same visible eyes/nose.

    One-to-one pose-box assignment does not prevent separate pose detections
    from predicting the same head. This is source association, not face ID.
    Include locked tracks too: a new track must not borrow their face.
    """
    candidates = []
    for track in tracks:
        ordered = _ordered_pose_eye_nose(track.pose_keypoints)
        if ordered is None:
            continue
        points, confidence = ordered
        span = float(np.linalg.norm(points[1] - points[0]))
        if confidence.min() >= 0.45 and span >= MIN_POSE_EYE_SPAN_PX:
            candidates.append((track.track_id, points, span))
    if len(candidates) < 2:
        return set()
    points = np.stack([item[1] for item in candidates])
    spans = np.asarray([item[2] for item in candidates])
    distance = np.linalg.norm(points[:, None] - points[None, :], axis=-1).max(axis=-1)
    conflicts = distance <= np.minimum(spans[:, None], spans[None, :]) * 0.25
    np.fill_diagonal(conflicts, False)
    return {item[0] for item, conflict in zip(candidates, conflicts.any(axis=1), strict=True) if conflict}


def _solve_ordered_three_point_landmarks(
    source: np.ndarray,
    calibration: PoseFaceCalibration,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Solve already validated image-ordered eye/nose points."""
    target = (
        _DEFAULT_TARGET_POINTS
        if calibration.target_eye_nose == DEFAULT_TARGET_EYE_NOSE
        else calibration.target_points()
    )
    transform, _inliers = cv2.estimateAffinePartial2D(
        source,
        target,
        method=cv2.LMEDS,
        refineIters=0,
    )
    if transform is None or not np.isfinite(transform).all():
        return None
    inverse = cv2.invertAffineTransform(transform)
    predicted = cv2.transform(ADAFACE_LANDMARKS[None, :, :], inverse)[0]
    if not np.isfinite(predicted).all():
        return None
    return transform, predicted.astype(np.float32)


def _solve_three_point_landmarks(
    source_landmarks: np.ndarray,
    calibration: PoseFaceCalibration,
) -> tuple[np.ndarray, np.ndarray] | None:
    try:
        points = np.asarray(source_landmarks, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    # Alignment expects [left eye, right eye, nose, left mouth, right mouth].
    # Callers of this helper therefore use the first three points directly.
    ordered = _normalize_eye_nose(points)
    if ordered is None:
        return None
    source, _confidence = ordered
    return _solve_ordered_three_point_landmarks(source, calibration)


def predict_three_point_landmarks(
    source_landmarks: np.ndarray,
    calibration: PoseFaceCalibration | None = None,
) -> np.ndarray | None:
    """Return the five landmarks implied by an uncalibrated similarity crop."""
    solved = _solve_three_point_landmarks(
        source_landmarks,
        calibration or PoseFaceCalibration(),
    )
    return None if solved is None else solved[1]


def _solve_calibrated_pose(
    source_landmarks: np.ndarray,
    person_bbox: tuple[int, int, int, int],
    calibration: PoseFaceCalibration,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return the alignment transform and five landmarks without touching pixels."""
    if calibration.landmark_coefficients is None:
        return _solve_ordered_three_point_landmarks(source_landmarks, calibration)
    ordered = _normalize_eye_nose(np.asarray(source_landmarks, dtype=np.float32))
    if ordered is None:
        return None
    source, _confidence = ordered
    predicted = calibration.predict_landmarks(source, person_bbox)
    if predicted is None:
        return _solve_ordered_three_point_landmarks(source, calibration)
    transform, _inliers = cv2.estimateAffinePartial2D(
        predicted,
        ADAFACE_LANDMARKS,
        method=cv2.LMEDS,
    )
    if transform is None or not np.isfinite(transform).all():
        return _solve_ordered_three_point_landmarks(source, calibration)
    return transform, predicted.astype(np.float32)


def _predicted_face_bbox(
    landmarks: np.ndarray,
    eye_span: float,
    frame_shape: tuple[int, ...],
) -> tuple[int, int, int, int] | None:
    """Build a conservative source-frame face box around predicted points."""
    if eye_span <= 0.0 or landmarks.shape != (5, 2):
        return None
    minimum = landmarks.min(axis=0)
    maximum = landmarks.max(axis=0)
    x_min = float(minimum[0]) - eye_span * 0.34
    x_max = float(maximum[0]) + eye_span * 0.34
    y_min = float(minimum[1]) - eye_span * 0.62
    y_max = float(maximum[1]) + eye_span * 0.44
    height, width = frame_shape[:2]
    box = clamp_box(
        (round(x_min), round(y_min), round(x_max), round(y_max)),
        int(width),
        int(height),
    )
    return box if box[2] > box[0] and box[3] > box[1] else None


def pose_face_geometry(
    track: PersonTrack,
    frame_shape: tuple[int, ...],
    face_config: FaceConfig,
    calibration: PoseFaceCalibration | None = None,
) -> tuple[PoseFaceGeometry | None, str | None]:
    """Validate pose landmarks and solve face geometry without touching pixels."""
    calibration = calibration or PoseFaceCalibration()
    # Most synthetic crowd tracks have no usable eyes or nose. Their tuple
    # confidences can fail the existing gate without allocating a NumPy array
    # or solving geometry. Near-threshold and malformed data still take the
    # original float32 path so acceptance and rejection remain unchanged.
    points = track.pose_keypoints
    if isinstance(points, (tuple, list)) and len(points) > POSE_RIGHT_EYE:
        try:
            head = (points[POSE_NOSE], points[POSE_LEFT_EYE], points[POSE_RIGHT_EYE])
            if any(float(point[2]) < calibration.min_keypoint_confidence - 1e-6 for point in head):
                if all(math.isfinite(float(value)) for point in head for value in point[:3]):
                    return None, "Pose face keypoints below confidence"
        except (IndexError, TypeError, ValueError):
            pass
    ordered = _ordered_pose_eye_nose(track.pose_keypoints)
    if ordered is None:
        return None, "Pose face keypoints unavailable"
    source, confidence = ordered
    if float(confidence.min()) < calibration.min_keypoint_confidence:
        return None, "Pose face keypoints below confidence"
    track_width = max(1.0, float(track.bbox[2] - track.bbox[0]))
    eye_delta = source[0] - source[1]
    eye_span = float(np.sqrt(np.dot(eye_delta, eye_delta)))
    if eye_span < max(
        MIN_POSE_EYE_SPAN_PX,
        track_width * calibration.min_eye_span_ratio,
    ):
        return None, "Pose eyes too close"
    if calibration.max_nose_offset_ratio is not None:
        eye_mid_x = float((source[0, 0] + source[1, 0]) * 0.5)
        nose_offset_ratio = abs(float(source[2, 0]) - eye_mid_x) / max(eye_span, 1e-6)
        if nose_offset_ratio > calibration.max_nose_offset_ratio:
            return None, "Pose nose offset exceeds frontal gate"
    if (
        calibration.max_calibration_disagreement_ratio is not None
        and calibration.landmark_coefficients is not None
    ):
        direct_landmarks = predict_three_point_landmarks(source, calibration)
        calibrated_landmarks = calibration.predict_landmarks(source, track.bbox)
        if direct_landmarks is None or calibrated_landmarks is None:
            return None, "Pose calibration unavailable"
        calibrated_eye_span = float(
            np.linalg.norm(calibrated_landmarks[0] - calibrated_landmarks[1])
        )
        disagreement = float(
            np.linalg.norm(calibrated_landmarks - direct_landmarks, axis=1).mean()
        ) / max(calibrated_eye_span, 1e-6)
        if disagreement > calibration.max_calibration_disagreement_ratio:
            return None, "Pose calibration disagreement exceeds gate"

    solved = _solve_calibrated_pose(source, track.bbox, calibration)
    if solved is None:
        return None, "Pose face alignment unavailable"
    transform, landmarks = solved
    bbox = _predicted_face_bbox(landmarks, eye_span, frame_shape)
    if bbox is None:
        return None, "Pose face box unavailable"
    return (
        PoseFaceGeometry(
            bbox=bbox,
            confidence=float(confidence.min()),
            score=float(confidence.min()) * eye_span,
            source_landmarks=source,
            landmarks=landmarks,
            transform=transform,
        ),
        None,
    )


_NATIVE_GEOMETRY_REJECTIONS = {
    1: "Pose face keypoints unavailable",
    2: "Pose face keypoints below confidence",
    3: "Pose eyes too close",
    4: "Pose nose offset exceeds frontal gate",
    5: "Pose face alignment unavailable",
    6: "Pose face box unavailable",
}
NATIVE_POSE_GEOMETRY_MIN_TRACKS = 4


def _native_pose_face_geometries(
    tracks: list[PersonTrack],
    frame_shape: tuple[int, ...],
    calibration: PoseFaceCalibration,
) -> list[tuple[PoseFaceGeometry | None, str | None]] | None:
    """Use the exact native batch only for the qualified default geometry model."""
    if (
        calibration.target_eye_nose != DEFAULT_TARGET_EYE_NOSE
        or calibration.landmark_coefficients is not None
        or calibration.max_calibration_disagreement_ratio is not None
    ):
        return None
    point_rows: list[tuple] = []
    box_rows: list[tuple[int, int, int, int]] = []
    for track in tracks:
        keypoints = track.pose_keypoints
        if not isinstance(keypoints, (tuple, list)) or len(keypoints) <= POSE_RIGHT_EYE:
            return None
        if not all(isinstance(value, (int, np.integer)) for value in track.bbox):
            return None
        point_rows.append((keypoints[POSE_LEFT_EYE], keypoints[POSE_RIGHT_EYE], keypoints[POSE_NOSE]))
        box_rows.append(tuple(int(value) for value in track.bbox))

    try:
        selected = np.asarray(point_rows, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if selected.ndim != 3 or selected.shape[1] != 3 or selected.shape[2] < 3:
        return None

    from pipeline.recognition.native_pose_geometry import solve_pose_geometry

    solved = solve_pose_geometry(
        selected[:, :, :3],
        np.asarray(box_rows, dtype=np.int32),
        frame_width=int(frame_shape[1]),
        frame_height=int(frame_shape[0]),
        min_confidence=calibration.min_keypoint_confidence,
        min_eye_ratio=calibration.min_eye_span_ratio,
        max_nose_ratio=calibration.max_nose_offset_ratio,
    )
    if solved is None:
        return None
    ordered, transforms, predicted, boxes, confidence, _score, status = solved
    results: list[tuple[PoseFaceGeometry | None, str | None]] = []
    for index, code in enumerate(status):
        if int(code):
            results.append((None, _NATIVE_GEOMETRY_REJECTIONS[int(code)]))
            continue
        eye_delta = ordered[index, 0] - ordered[index, 1]
        eye_span = float(np.sqrt(np.dot(eye_delta, eye_delta)))
        exact_confidence = float(confidence[index])
        results.append(
            (
                PoseFaceGeometry(
                    bbox=tuple(int(value) for value in boxes[index]),
                    confidence=exact_confidence,
                    score=exact_confidence * eye_span,
                    # Keep views into the native batch until queue admission.
                    # Each view retains its parent NumPy allocation, and these
                    # geometry arrays are read-only downstream.  The transform
                    # is copied only when an accepted opportunity needs its
                    # source-space translation.  Avoid three small allocations
                    # for every valid geometry that queue policy may discard.
                    source_landmarks=ordered[index],
                    landmarks=predicted[index],
                    transform=transforms[index],
                ),
                None,
            )
        )
    return results


def pose_face_geometries(
    tracks: list[PersonTrack],
    frame_shape: tuple[int, ...],
    face_config: FaceConfig,
    calibration: PoseFaceCalibration | None = None,
) -> list[tuple[PoseFaceGeometry | None, str | None]]:
    """Solve one ordered track batch without changing per-track geometry semantics."""
    calibration = calibration or PoseFaceCalibration()
    if not tracks:
        return []
    # The native bridge has fixed array/ctypes overhead. Current Jetson timing
    # shows B1 is slower and B2 can have rare long outliers; B4+ is consistently
    # faster in mean, p50 and p95 while remaining exact. Keep tiny scenes on the
    # simple scalar path instead of paying native dispatch overhead.
    if len(tracks) < NATIVE_POSE_GEOMETRY_MIN_TRACKS:
        return [
            pose_face_geometry(track, frame_shape, face_config, calibration)
            for track in tracks
        ]
    native = _native_pose_face_geometries(tracks, frame_shape, calibration)
    if native is not None:
        return native
    return [
        pose_face_geometry(track, frame_shape, face_config, calibration)
        for track in tracks
    ]


def copy_pose_face_opportunity(
    frame: np.ndarray,
    geometry: PoseFaceGeometry,
) -> PoseFaceOpportunity | None:
    """Copy pixels only after queue policy accepts this geometry."""
    x1, y1, x2, y2 = geometry.bbox
    from pipeline.cameras.yuyv import is_yuyv_frame, materialize_region_bgr

    # The diagnostic face box encloses landmarks, not the full aligned canvas.
    # Copy the inverse-warp footprint too, including interpolation neighbors.
    # Otherwise deferred alignment invents black borders inside the face input.
    inverse = cv2.invertAffineTransform(geometry.transform)
    corners = cv2.transform(
        np.array([[[0.0, 0.0], [111.0, 0.0], [111.0, 111.0], [0.0, 111.0]]]),
        inverse,
    )[0]
    height, width = frame.shape[:2]
    left = max(0, min(x1, math.floor(float(corners[:, 0].min())) - 2))
    top = max(0, min(y1, math.floor(float(corners[:, 1].min())) - 2))
    right = min(width, max(x2, math.ceil(float(corners[:, 0].max())) + 3))
    bottom = min(height, max(y2, math.ceil(float(corners[:, 1].max())) + 3))
    alignment_bbox = (left, top, right, bottom)
    alignment_crop = (
        materialize_region_bgr(frame, alignment_bbox)
        if is_yuyv_frame(frame)
        else frame[top:bottom, left:right].copy()
    )
    if alignment_crop.size == 0:
        return None
    crop = alignment_crop[y1 - top : y2 - top, x1 - left : x2 - left]
    transform = np.asarray(geometry.transform, dtype=np.float64).copy()
    transform[:, 2] += transform[:, 0] * left + transform[:, 1] * top
    return PoseFaceOpportunity(
        bbox=geometry.bbox,
        frame_shape=(int(frame.shape[0]), int(frame.shape[1]), 3),
        confidence=geometry.confidence,
        # Native dense geometry keeps batch-backed views until admission.
        # Once a candidate is accepted, own only its tiny landmark payload so
        # a queued opportunity does not retain the whole batch allocation.
        landmarks=np.asarray(geometry.landmarks, dtype=np.float32).copy(),
        transform=transform,
        crop=crop,
        alignment_crop=alignment_crop,
        source_landmarks=np.asarray(geometry.source_landmarks, dtype=np.float32).copy(),
        score=geometry.score,
    )


def materialize_pose_face(
    opportunity: PoseFaceOpportunity,
    face_config: FaceConfig,
    *,
    estimate_pose: bool = True,
    full_diagnostics: bool = True,
) -> _FaceDetection:
    """Finish alignment/image metrics from a previously copied face ROI."""
    aligned = cv2.warpAffine(
        opportunity.alignment_crop,
        opportunity.transform,
        (112, 112),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    x1, y1, x2, y2 = opportunity.bbox
    face_size = min(x2 - x1, y2 - y1)
    pose = (
        estimate_face_pose(
            opportunity.landmarks,
            opportunity.frame_shape[:2],
            face_size,
            face_config.enrollment_pose,
        )
        if estimate_pose
        else None
    )
    metrics = (
        measure_face_crop(opportunity.crop, opportunity.bbox, opportunity.source_landmarks, opportunity.frame_shape)
        if full_diagnostics
        else measure_face_luma_blur(opportunity.crop)
    )
    return _FaceDetection(
        bbox=opportunity.bbox,
        confidence=opportunity.confidence,
        blur_score=float(metrics["laplacian_var"]),
        brightness_score=float(metrics["mean_luma"]),
        crop=opportunity.crop,
        aligned=aligned,
        pose=pose,
        landmarks=opportunity.landmarks,
        metrics=metrics,
        source_landmarks=opportunity.source_landmarks,
    )


def pose_face_detection(
    frame: np.ndarray,
    track: PersonTrack,
    face_config: FaceConfig,
    calibration: PoseFaceCalibration | None = None,
    *,
    estimate_pose: bool = True,
    full_diagnostics: bool = True,
) -> tuple[_FaceDetection | None, str | None]:
    """Create an AdaFace-compatible candidate from existing pose landmarks."""
    geometry, rejection = pose_face_geometry(
        track,
        frame.shape,
        face_config,
        calibration,
    )
    if geometry is None:
        return None, rejection
    opportunity = copy_pose_face_opportunity(frame, geometry)
    if opportunity is None:
        return None, "Pose face crop unavailable"
    return (
        materialize_pose_face(
            opportunity,
            face_config,
            estimate_pose=estimate_pose,
            full_diagnostics=full_diagnostics,
        ),
        None,
    )


class PoseEnrollmentDetector:
    """CPU preparation/alignment around the engine's existing pose runner."""

    max_detection_batch_size = DEFAULT_TOPDOWN_POSE_ENGINE_BATCH

    def __init__(self, pose_runner, face_config: FaceConfig, calibration: PoseFaceCalibration, *, person_confidence: float) -> None:
        self.input_size = pose_runner.input_size
        self.face_config = face_config
        self.person_confidence = person_confidence
        # Enrollment deliberately captures profiles; the live frontal-only
        # gate and camera-fitted coefficients do not apply to a phone capture.
        self.calibration = replace(
            calibration,
            max_nose_offset_ratio=None,
            max_calibration_disagreement_ratio=None,
            landmark_coefficients=None,
            stream_landmark_coefficients=(),
        )

    def prepare_detection_batch(self, frames: list[np.ndarray]) -> list[np.ndarray]:
        from pipeline.detection.prepare import prepare_detector_frame_for_shape

        width, height = self.input_size
        return [prepare_detector_frame_for_shape(frame, (height, width)) for frame in frames]

    def finish_prepared_detection_batch(self, frames, prepared, outputs):
        from pipeline.detection.prepare import (
            detector_to_original_points,
            detector_to_original_xyxy,
        )

        results = []
        for frame, canvas, output in zip(frames, prepared, outputs, strict=True):
            # A guided image belongs to one student. Never choose arbitrarily
            # between multiple people and enroll the wrong identity.
            candidates = np.flatnonzero(output.confidences >= self.person_confidence)
            if len(candidates) > 1:
                results.append((None, "Multiple people detected in enrollment image"))
                continue
            if len(candidates) == 0:
                # Tightly framed phone selfies often omit the shoulders
                # required by the body-pose detector. Independently verify
                # exactly one FACE instead; never infer a face from metadata.
                from pipeline.recognition.enrollment_face_detector import detect_single_phone_face

                results.append(detect_single_phone_face(frame, self.face_config))
                continue
            shape, original = canvas.shape[:2], frame.shape[:2]
            candidate = int(candidates[0])
            bbox = detector_to_original_xyxy(output.boxes[candidate], shape, original)
            points = detector_to_original_points(output.keypoints[candidate:candidate + 1], shape, original)[0]
            track = PersonTrack(
                track_id=0,
                bbox=tuple(int(round(value)) for value in bbox),
                confidence=float(output.confidences[candidate]),
                # Enrollment face geometry reads only COCO nose/eyes (0..2).
                # Do not materialize the other 14 body joints as Python tuples.
                pose_keypoints=tuple(
                    tuple(float(value) for value in point)
                    for point in points[:3]
                ),
            )
            # Three observed points plus inferred mouth points are enough for
            # the production crop, not independent head-angle truth. The
            # browser's validated capture metadata owns the pose label, so do
            # not compute a head-pose estimate that this path immediately drops.
            detection, rejection = pose_face_detection(
                frame,
                track,
                self.face_config,
                self.calibration,
                estimate_pose=False,
                full_diagnostics=False,
            )
            results.append((detection, rejection))
        return results


class PoseKeypointFaceEmbedder:
    """Derive pose crops and delegate embedding to the shared AdaFace owner."""

    def __init__(
        self,
        source: AdaFaceEmbedder,
        *,
        calibration: PoseFaceCalibration | None = None,
        stream_index: int | None = None,
    ) -> None:
        self.source = source
        self.calibration = calibration or PoseFaceCalibration()
        self.stream_index = stream_index
        self.face_config = source.face_config
        self.backend_id = source.backend_id
        self.pose_attempts = 0
        self.pose_accepted = 0
        self.pose_rejected = 0
        self.pose_detection_ms = 0.0
        self.pose_detection_samples = 0
        self.last_selected_path = "pose"
        self.last_pose_detection_ms = 0.0

    def reset_path_metrics(self) -> None:
        """Drop warm-up timing so replay reports represent timed pairs."""
        self.pose_attempts = 0
        self.pose_accepted = 0
        self.pose_rejected = 0
        self.pose_detection_ms = 0.0
        self.pose_detection_samples = 0
        self._reset_last_call()

    def _reset_last_call(self) -> None:
        self.last_selected_path = "pose"
        self.last_pose_detection_ms = 0.0


    def path_metrics_snapshot(self) -> dict[str, object]:
        return {
            "crop_source": "pose",
            "pose_attempts": self.pose_attempts,
            "pose_accepted": self.pose_accepted,
            "pose_rejected": self.pose_rejected,
        }

    def geometry_for_track(
        self,
        track: PersonTrack,
        frame_shape: tuple[int, ...],
    ) -> tuple[PoseFaceGeometry | None, str | None]:
        """Validate and score one pose face without touching frame pixels."""
        self._reset_last_call()
        self.pose_attempts += 1
        started = time.perf_counter()
        geometry, rejection = pose_face_geometry(
            track, frame_shape, self.face_config, self.calibration.for_stream(self.stream_index)
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self.last_pose_detection_ms = elapsed_ms
        self.pose_detection_ms += elapsed_ms
        self.pose_detection_samples += 1
        self.last_selected_path = "pose"
        if geometry is None:
            self.pose_rejected += 1
        else:
            self.pose_accepted += 1
        return geometry, rejection

    def geometry_for_tracks(
        self,
        tracks: list[PersonTrack],
        frame_shape: tuple[int, ...],
    ) -> list[tuple[PoseFaceGeometry | None, str | None]]:
        """Validate one stream's pose faces in a single ordered geometry batch."""
        self._reset_last_call()
        started = time.perf_counter()
        results = pose_face_geometries(
            tracks,
            frame_shape,
            self.face_config,
            self.calibration.for_stream(self.stream_index),
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        accepted = sum(geometry is not None for geometry, _rejection in results)
        self.pose_attempts += len(results)
        self.pose_accepted += accepted
        self.pose_rejected += len(results) - accepted
        self.last_pose_detection_ms = elapsed_ms
        self.pose_detection_ms += elapsed_ms
        self.pose_detection_samples += len(results)
        self.last_selected_path = "pose"
        return results

    @staticmethod
    def copy_opportunity(
        frame: np.ndarray, geometry: PoseFaceGeometry
    ) -> PoseFaceOpportunity | None:
        return copy_pose_face_opportunity(frame, geometry)

    def materialize_opportunity(self, opportunity: PoseFaceOpportunity) -> _FaceDetection:
        # Live recognition never consumes FaceObservation.pose. Enrollment has
        # its own detector/path, so do not solve head pose only to discard it.
        return materialize_pose_face(
            opportunity, self.face_config, estimate_pose=False
        )

    def detect_best_for_track(
        self,
        frame: np.ndarray,
        track: PersonTrack,
    ) -> tuple[_FaceDetection | None, tuple[int, int], str | None]:
        self._reset_last_call()
        self.pose_attempts += 1
        calibration = self.calibration.for_stream(self.stream_index)
        pose_started = time.perf_counter()
        detection, rejection = pose_face_detection(
            frame,
            track,
            self.face_config,
            calibration,
            estimate_pose=False,
        )
        pose_elapsed_ms = (time.perf_counter() - pose_started) * 1000.0
        self.last_pose_detection_ms = pose_elapsed_ms
        self.pose_detection_ms += pose_elapsed_ms
        self.pose_detection_samples += 1
        if detection is not None:
            self.last_selected_path = "pose"
            self.pose_accepted += 1
            return detection, (0, 0), None
        self.pose_rejected += 1
        return None, (0, 0), rejection

    def embed_detections_batch(self, detections: list[_FaceDetection]):
        return self.source.embed_detections_batch(detections)

    def close(self) -> None:
        self.source.close()
