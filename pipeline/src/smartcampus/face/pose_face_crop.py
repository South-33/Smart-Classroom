"""Face candidates derived from production pose keypoints.

COCO pose provides eyes and nose, but not the five face landmarks used by
SCRFD.  The
helpers below therefore produce a calibrated three-point alignment and expose
the same detection shape consumed by :class:`AdaFaceEmbedder`. Production uses
the direct pose path; the hybrid wrapper remains available for controlled
SCRFD recovery experiments and rollback.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import json
from pathlib import Path
import time

import cv2
import numpy as np

from ..config import FaceConfig
from ..person.pose import estimate_face_pose
from ..types import PersonTrack
from ..pipeline_contract import CANONICAL_TOPDOWN_POSE_ENGINE_BATCH
from ..utils import blur_score, brightness_score, clamp_box
from .adaface_embedder import _FaceDetection, AdaFaceEmbedder


POSE_NOSE = 0
POSE_LEFT_EYE = 1
POSE_RIGHT_EYE = 2
MIN_POSE_EYE_SPAN_PX = 20.0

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
    score: float


@dataclass(frozen=True, slots=True)
class PoseFaceCalibration:
    """Geometry and confidence gates for a pose-derived face candidate."""

    min_keypoint_confidence: float = 0.45
    min_eye_span_ratio: float = 0.025
    max_nose_offset_ratio: float | None = None
    max_calibration_disagreement_ratio: float | None = None
    target_eye_nose: tuple[tuple[float, float], ...] = (
        (38.2946, 51.6963),
        (73.5318, 51.5014),
        (56.0252, 71.7366),
    )
    # Optional diagnostic model fitted from pose points to SCRFD's five-point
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
    selected = np.asarray([0, 1, 2], dtype=np.int64)
    if points.shape[1] >= 3:
        confidence = points[selected, 2].copy()
    else:
        confidence = np.ones(3, dtype=np.float32)
    coordinates = points[selected, :2].copy()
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
        points = np.asarray(keypoints, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if points.ndim != 2 or points.shape[0] <= POSE_RIGHT_EYE or points.shape[1] < 2:
        return None
    selected = np.asarray(
        [POSE_LEFT_EYE, POSE_RIGHT_EYE, POSE_NOSE],
        dtype=np.int64,
    )
    return _normalize_eye_nose(points[selected])


def align_from_three_points(
    frame: np.ndarray,
    source_landmarks: np.ndarray,
    calibration: PoseFaceCalibration | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return an AdaFace crop and predicted five landmarks.

    ``source_landmarks`` must contain image-space left eye, right eye, and
    nose points.  A similarity transform maps them to the canonical AdaFace
    eye/nose locations; the same transform predicts the mouth points used by
    the existing quality gate.  ``None`` means the geometry cannot be solved.
    """
    calibration = calibration or PoseFaceCalibration()
    solved = _solve_three_point_landmarks(source_landmarks, calibration)
    if solved is None:
        return None
    transform, predicted = solved
    aligned = cv2.warpAffine(
        frame,
        transform,
        (112, 112),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    return aligned, predicted.astype(np.float32)


def _solve_three_point_landmarks(
    source_landmarks: np.ndarray,
    calibration: PoseFaceCalibration,
) -> tuple[np.ndarray, np.ndarray] | None:
    try:
        points = np.asarray(source_landmarks, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    # SCRFD returns [left eye, right eye, nose, left mouth, right mouth].
    # Callers of this helper therefore use the first three points directly.
    ordered = _normalize_eye_nose(points)
    if ordered is None:
        return None
    source, _confidence = ordered
    transform, _inliers = cv2.estimateAffinePartial2D(
        source,
        calibration.target_points(),
        method=cv2.LMEDS,
    )
    if transform is None or not np.isfinite(transform).all():
        return None
    inverse = cv2.invertAffineTransform(transform)
    predicted = cv2.transform(ADAFACE_LANDMARKS[None, :, :], inverse)[0]
    if not np.isfinite(predicted).all():
        return None
    return transform, predicted.astype(np.float32)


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
    ordered = _normalize_eye_nose(np.asarray(source_landmarks, dtype=np.float32))
    if ordered is None:
        return None
    source, _confidence = ordered
    predicted = calibration.predict_landmarks(source, person_bbox)
    if predicted is None:
        return _solve_three_point_landmarks(source, calibration)
    transform, _inliers = cv2.estimateAffinePartial2D(
        predicted,
        ADAFACE_LANDMARKS,
        method=cv2.LMEDS,
    )
    if transform is None or not np.isfinite(transform).all():
        return _solve_three_point_landmarks(source, calibration)
    return transform, predicted.astype(np.float32)


def _predicted_face_bbox(
    landmarks: np.ndarray,
    eye_span: float,
    frame_shape: tuple[int, ...],
) -> tuple[int, int, int, int] | None:
    """Build a conservative source-frame face box around predicted points."""
    if eye_span <= 0.0 or landmarks.shape != (5, 2):
        return None
    x_min = float(landmarks[:, 0].min()) - eye_span * 0.34
    x_max = float(landmarks[:, 0].max()) + eye_span * 0.34
    y_min = float(landmarks[:, 1].min()) - eye_span * 0.62
    y_max = float(landmarks[:, 1].max()) + eye_span * 0.44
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
    ordered = _ordered_pose_eye_nose(track.pose_keypoints)
    if ordered is None:
        return None, "Pose face keypoints unavailable"
    source, confidence = ordered
    if float(confidence.min()) < calibration.min_keypoint_confidence:
        return None, "Pose face keypoints below confidence"
    track_width = max(1.0, float(track.bbox[2] - track.bbox[0]))
    eye_span = float(np.linalg.norm(source[0] - source[1]))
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
            source_landmarks=source,
            landmarks=landmarks,
            transform=transform,
        ),
        None,
    )


def harvest_pose_face(
    frame: np.ndarray,
    track: PersonTrack,
    face_config: FaceConfig,
    calibration: PoseFaceCalibration | None = None,
) -> tuple[PoseFaceOpportunity | None, str | None]:
    """Copy only the pose-derived face ROI so recognition can finish later."""
    geometry, rejection = pose_face_geometry(
        track,
        frame.shape,
        face_config,
        calibration,
    )
    if geometry is None:
        return None, rejection
    x1, y1, x2, y2 = geometry.bbox
    crop = frame[y1:y2, x1:x2].copy()
    if crop.size == 0:
        return None, "Pose face crop unavailable"
    transform = np.asarray(geometry.transform, dtype=np.float64).copy()
    transform[:, 2] += transform[:, 0] * x1 + transform[:, 1] * y1
    eye_span = float(np.linalg.norm(geometry.source_landmarks[0] - geometry.source_landmarks[1]))
    return (
        PoseFaceOpportunity(
            bbox=geometry.bbox,
            frame_shape=tuple(int(value) for value in frame.shape),
            confidence=geometry.confidence,
            landmarks=geometry.landmarks,
            transform=transform,
            crop=crop,
            score=geometry.confidence * eye_span,
        ),
        None,
    )


def materialize_pose_face(
    opportunity: PoseFaceOpportunity,
    face_config: FaceConfig,
) -> _FaceDetection:
    """Finish alignment/image metrics from a previously copied face ROI."""
    aligned = cv2.warpAffine(
        opportunity.crop,
        opportunity.transform,
        (112, 112),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    x1, y1, x2, y2 = opportunity.bbox
    face_size = min(x2 - x1, y2 - y1)
    pose = estimate_face_pose(
        opportunity.landmarks,
        opportunity.frame_shape[:2],
        face_size,
        face_config.enrollment_pose,
    )
    return _FaceDetection(
        bbox=opportunity.bbox,
        confidence=opportunity.confidence,
        blur_score=float(blur_score(opportunity.crop)),
        brightness_score=float(brightness_score(opportunity.crop)),
        crop=opportunity.crop,
        aligned=aligned,
        pose=pose,
        landmarks=opportunity.landmarks,
    )


def pose_face_detection(
    frame: np.ndarray,
    track: PersonTrack,
    face_config: FaceConfig,
    calibration: PoseFaceCalibration | None = None,
) -> tuple[_FaceDetection | None, str | None]:
    """Create an AdaFace-compatible candidate without invoking SCRFD."""
    geometry, rejection = pose_face_geometry(
        track,
        frame.shape,
        face_config,
        calibration,
    )
    if geometry is None:
        return None, rejection
    aligned = cv2.warpAffine(
        frame,
        geometry.transform,
        (112, 112),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    x1, y1, x2, y2 = geometry.bbox
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None, "Pose face crop unavailable"
    face_size = min(x2 - x1, y2 - y1)
    pose = estimate_face_pose(
        geometry.landmarks,
        frame.shape[:2],
        face_size,
        face_config.enrollment_pose,
    )
    return (
        _FaceDetection(
            bbox=geometry.bbox,
            confidence=geometry.confidence,
            blur_score=float(blur_score(crop)),
            brightness_score=float(brightness_score(crop)),
            crop=crop,
            aligned=aligned,
            pose=pose,
            landmarks=geometry.landmarks,
        ),
        None,
    )


class PoseEnrollmentDetector:
    """CPU preparation/alignment around the engine's existing pose runner."""

    max_detection_batch_size = CANONICAL_TOPDOWN_POSE_ENGINE_BATCH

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
        from ..person.ultralytics_tracker import prepare_detector_frame_for_shape

        width, height = self.input_size
        return [prepare_detector_frame_for_shape(frame, (height, width)) for frame in frames]

    def finish_prepared_detection_batch(self, frames, prepared, outputs):
        from ..person.ultralytics_tracker import detector_to_original_points, detector_to_original_xyxy

        results = []
        for frame, canvas, output in zip(frames, prepared, outputs, strict=True):
            # A guided image belongs to one student. Never choose arbitrarily
            # between multiple people and enroll the wrong identity.
            candidates = np.flatnonzero(output.confidences >= self.person_confidence)
            if len(candidates) != 1:
                results.append((None, "Expected one person in enrollment image"))
                continue
            shape, original = canvas.shape[:2], frame.shape[:2]
            candidate = int(candidates[0])
            bbox = detector_to_original_xyxy(output.boxes[candidate], shape, original)
            points = detector_to_original_points(output.keypoints[candidate:candidate + 1], shape, original)[0]
            track = PersonTrack(
                track_id=0,
                bbox=tuple(int(round(value)) for value in bbox),
                confidence=float(output.confidences[candidate]),
                pose_keypoints=tuple(tuple(float(value) for value in point) for point in points),
            )
            detection, rejection = pose_face_detection(frame, track, self.face_config, self.calibration)
            if detection is not None:
                # Three observed points plus inferred mouth points are enough
                # for the production crop, not independent head-angle truth.
                # The browser's validated capture metadata owns the pose label.
                detection = replace(detection, pose=None)
            results.append((detection, rejection))
        return results


def _track_crop(
    frame: np.ndarray,
    track: PersonTrack,
    face_config: FaceConfig,
) -> tuple[np.ndarray | None, tuple[int, int], str | None]:
    """Match RecognitionPipeline's existing SCRFD crop exactly."""
    frame_height, frame_width = frame.shape[:2]
    x1, y1, x2, y2 = clamp_box(track.bbox, frame_width, frame_height)
    head_height = max(
        face_config.min_face_size,
        min(y2 - y1, round((y2 - y1) * 0.72)),
    )
    crop = frame[y1 : y1 + head_height, x1:x2]
    if (
        crop.size == 0
        or crop.shape[0] < face_config.min_face_size
        or crop.shape[1] < face_config.min_face_size
    ):
        return None, (x1, y1), "Track crop unavailable"
    return crop, (x1, y1), None


class PoseKeypointFaceEmbedder:
    """Delegate AdaFace to an owner while selecting pose or SCRFD candidates."""

    def __init__(
        self,
        source: AdaFaceEmbedder,
        *,
        mode: str = "pose",
        calibration: PoseFaceCalibration | None = None,
        stream_index: int | None = None,
    ) -> None:
        if mode not in {"pose", "hybrid"}:
            raise ValueError("mode must be 'pose' or 'hybrid'")
        self.source = source
        self.mode = mode
        self.allows_scrfd_fallback = mode == "hybrid"
        self.calibration = calibration or PoseFaceCalibration()
        self.stream_index = stream_index
        self.face_config = source.face_config
        self.backend_id = source.backend_id
        self.pose_attempts = 0
        self.pose_accepted = 0
        self.pose_rejected = 0
        self.scrfd_fallbacks = 0
        self.pose_detection_ms = 0.0
        self.pose_detection_samples = 0
        self.scrfd_fallback_ms = 0.0
        self.scrfd_fallback_samples = 0
        self.fallback_detection_count = 0
        self.fallback_quality_recovered = 0
        self.fallback_quality_rejected = 0
        self.fallback_reasons: Counter[str] = Counter()
        self.last_selected_path = "scrfd"
        self.last_pose_detection_ms = 0.0
        self.last_scrfd_fallback_ms = 0.0
        self.last_fallback_invoked = False
        self.last_fallback_reason: str | None = None

    def reset_path_metrics(self) -> None:
        """Drop warm-up timing so replay reports represent timed pairs."""
        self.pose_attempts = 0
        self.pose_accepted = 0
        self.pose_rejected = 0
        self.scrfd_fallbacks = 0
        self.pose_detection_ms = 0.0
        self.pose_detection_samples = 0
        self.scrfd_fallback_ms = 0.0
        self.scrfd_fallback_samples = 0
        self.fallback_detection_count = 0
        self.fallback_quality_recovered = 0
        self.fallback_quality_rejected = 0
        self.fallback_reasons.clear()
        self._reset_last_call()

    def _reset_last_call(self) -> None:
        self.last_selected_path = "scrfd"
        self.last_pose_detection_ms = 0.0
        self.last_scrfd_fallback_ms = 0.0
        self.last_fallback_invoked = False
        self.last_fallback_reason = None

    def mark_fallback_quality_recovered(self, recovered: bool) -> None:
        """Record the quality-gate result for the most recent SCRFD fallback."""
        if not self.last_fallback_invoked:
            return
        if recovered:
            self.fallback_quality_recovered += 1
        else:
            self.fallback_quality_rejected += 1

    def path_metrics_snapshot(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "pose_attempts": self.pose_attempts,
            "pose_accepted": self.pose_accepted,
            "pose_rejected": self.pose_rejected,
            "scrfd_fallbacks": self.scrfd_fallbacks,
            "fallback_detections": self.fallback_detection_count,
            "fallback_quality_recovered": self.fallback_quality_recovered,
            "fallback_quality_rejected": self.fallback_quality_rejected,
            "fallback_reasons": dict(self.fallback_reasons),
        }

    def harvest_for_track(
        self,
        frame: np.ndarray,
        track: PersonTrack,
    ) -> tuple[PoseFaceOpportunity | None, str | None]:
        """Preserve a cheap pose-derived face opportunity for later AdaFace work."""
        self._reset_last_call()
        self.pose_attempts += 1
        calibration = self.calibration.for_stream(self.stream_index)
        started = time.perf_counter()
        opportunity, rejection = harvest_pose_face(
            frame,
            track,
            self.face_config,
            calibration,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self.last_pose_detection_ms = elapsed_ms
        self.pose_detection_ms += elapsed_ms
        self.pose_detection_samples += 1
        self.last_selected_path = "pose"
        if opportunity is None:
            self.pose_rejected += 1
        else:
            self.pose_accepted += 1
        return opportunity, rejection

    def materialize_opportunity(self, opportunity: PoseFaceOpportunity) -> _FaceDetection:
        return materialize_pose_face(opportunity, self.face_config)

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
        if self.mode != "hybrid":
            self.last_selected_path = "pose"
            return None, (0, 0), rejection
        return self.detect_scrfd_for_track(
            frame,
            track,
            trigger_reason=rejection or "Pose candidate unavailable",
        )

    def detect_scrfd_for_track(
        self,
        frame: np.ndarray,
        track: PersonTrack,
        *,
        trigger_reason: str | None = None,
    ) -> tuple[_FaceDetection | None, tuple[int, int], str | None]:
        """Run the exact production SCRFD crop as a guarded fallback."""
        self.last_selected_path = "scrfd"
        if trigger_reason is not None:
            self.last_fallback_invoked = True
            self.last_fallback_reason = trigger_reason
            self.fallback_reasons[trigger_reason] += 1
        crop, offset, crop_rejection = _track_crop(frame, track, self.face_config)
        if crop is None:
            return None, offset, crop_rejection
        if trigger_reason is not None:
            self.scrfd_fallbacks += 1
        scrfd_started = time.perf_counter()
        detection, scrfd_rejection = self.source.detect_best(crop)
        scrfd_elapsed_ms = (time.perf_counter() - scrfd_started) * 1000.0
        self.last_scrfd_fallback_ms = scrfd_elapsed_ms
        if trigger_reason is not None:
            self.scrfd_fallback_ms += scrfd_elapsed_ms
            self.scrfd_fallback_samples += 1
            if detection is not None:
                self.fallback_detection_count += 1
        return (
            detection,
            offset,
            None
            if detection is not None
            else scrfd_rejection or crop_rejection or trigger_reason,
        )

    def embed_detections_batch(self, detections: list[_FaceDetection]):
        return self.source.embed_detections_batch(detections)

    def close(self) -> None:
        self.source.close()


class ThreePointScrfdFaceEmbedder:
    """SCRFD detector with three-point alignment as a controlled experiment."""

    def __init__(
        self,
        source: AdaFaceEmbedder,
        calibration: PoseFaceCalibration | None = None,
    ) -> None:
        self.source = source
        self.calibration = calibration or PoseFaceCalibration()
        self.face_config = source.face_config
        self.backend_id = source.backend_id

    def detect_best(self, frame: np.ndarray):
        detection, rejection = self.source.detect_best(frame)
        if detection is None:
            return None, rejection
        aligned_result = align_from_three_points(
            detection.crop,
            detection.landmarks,
            self.calibration,
        )
        if aligned_result is None:
            return None, "SCRFD three-point alignment unavailable"
        aligned, _predicted = aligned_result
        return (
            _FaceDetection(
                bbox=detection.bbox,
                confidence=detection.confidence,
                blur_score=detection.blur_score,
                brightness_score=detection.brightness_score,
                crop=detection.crop,
                aligned=aligned,
                pose=detection.pose,
                landmarks=detection.landmarks,
            ),
            None,
        )

    def embed_detections_batch(self, detections: list[_FaceDetection]):
        return self.source.embed_detections_batch(detections)

    def close(self) -> None:
        self.source.close()
