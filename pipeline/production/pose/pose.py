from __future__ import annotations

from math import atan2, degrees, sqrt

import cv2
import numpy as np

from pipeline.production.config import EnrollmentPoseConfig
from pipeline.production.types import FacePose


_CANONICAL_FACE_POINTS = np.asarray(
    [
        (-30.0, 35.0, -30.0),
        (30.0, 35.0, -30.0),
        (0.0, 0.0, 0.0),
        (-24.0, -35.0, -25.0),
        (24.0, -35.0, -25.0),
    ],
    dtype=np.float64,
)


def _normalize_landmarks(landmarks: np.ndarray) -> np.ndarray | None:
    points = np.asarray(landmarks, dtype=np.float64).reshape(-1, 2)
    if points.shape[0] < 5:
        return None

    ordered = np.argsort(points[:, 1])
    top_two = points[ordered[:2]]
    middle = points[ordered[2]]
    bottom_two = points[ordered[-2:]]

    left_eye, right_eye = sorted(top_two, key=lambda point: point[0])
    left_mouth, right_mouth = sorted(bottom_two, key=lambda point: point[0])
    return np.asarray(
        [left_eye, right_eye, middle, left_mouth, right_mouth],
        dtype=np.float64,
    )


def _canonical_pitch_deg(pitch_deg: float) -> float:
    """Fold equivalent solvePnP pitch representations into [-90, 90].

    With the five-point canonical face model, OpenCV may express an ordinary
    upright face as a rotation near +180 or -180 degrees around X. Those
    representations are geometrically equivalent to a small natural pitch,
    but using the raw angle makes frontal and yaw poses look vertical. Reflect
    the outer hemispheres before enrollment classification while preserving
    the established sign convention: chin up is positive, chin down negative.
    """
    pitch = float(pitch_deg)
    if pitch > 90.0:
        return 180.0 - pitch
    if pitch < -90.0:
        return -180.0 - pitch
    return pitch


def _solve_head_pose(
    points_2d: np.ndarray,
    frame_size: tuple[int, int],
) -> tuple[float, float, float] | None:
    frame_height, frame_width = frame_size
    focal_length = float(max(frame_width, frame_height))
    camera_matrix = np.asarray(
        [
            [focal_length, 0.0, frame_width / 2.0],
            [0.0, focal_length, frame_height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    distortion = np.zeros((4, 1), dtype=np.float64)

    try:
        success, rotation_vector, _translation_vector = cv2.solvePnP(
            _CANONICAL_FACE_POINTS,
            points_2d,
            camera_matrix,
            distortion,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
    except cv2.error:
        try:
            success, rotation_vector, _translation_vector = cv2.solvePnP(
                _CANONICAL_FACE_POINTS,
                points_2d,
                camera_matrix,
                distortion,
                flags=cv2.SOLVEPNP_SQPNP,
            )
        except cv2.error:
            return None

    if not success:
        return None

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    sy = sqrt(rotation_matrix[0, 0] ** 2 + rotation_matrix[1, 0] ** 2)
    singular = sy < 1e-6

    if not singular:
        pitch = degrees(atan2(rotation_matrix[2, 1], rotation_matrix[2, 2]))
        yaw = degrees(atan2(-rotation_matrix[2, 0], sy))
        roll = degrees(atan2(rotation_matrix[1, 0], rotation_matrix[0, 0]))
    else:
        pitch = degrees(atan2(-rotation_matrix[1, 2], rotation_matrix[1, 1]))
        yaw = degrees(atan2(-rotation_matrix[2, 0], sy))
        roll = 0.0

    return yaw, _canonical_pitch_deg(pitch), roll


def _classify_orientation_pose(
    yaw_deg: float,
    pitch_deg: float,
    roll_deg: float,
    config: EnrollmentPoseConfig,
) -> tuple[str, bool, str]:
    if (
        abs(yaw_deg) <= config.frontal_yaw_max_deg
        and abs(pitch_deg) <= config.frontal_pitch_max_deg
        and abs(roll_deg) <= config.frontal_roll_max_deg
    ):
        return "frontal", True, "Frontal pose verified"

    if (
        yaw_deg <= -config.side_yaw_min_deg
        and abs(pitch_deg) <= config.side_pitch_max_deg
        and abs(roll_deg) <= config.side_roll_max_deg
    ):
        return "left", True, "Left pose verified"

    if (
        yaw_deg >= config.side_yaw_min_deg
        and abs(pitch_deg) <= config.side_pitch_max_deg
        and abs(roll_deg) <= config.side_roll_max_deg
    ):
        return "right", True, "Right pose verified"

    if (
        abs(yaw_deg) <= config.frontal_yaw_max_deg
        and abs(pitch_deg) >= config.vertical_pitch_min_deg
        and abs(roll_deg) <= config.vertical_roll_max_deg
    ):
        return "vertical", True, "Vertical pose verified"

    if abs(yaw_deg) > abs(pitch_deg):
        if yaw_deg < 0.0:
            return "left", False, "Turn slightly more left"
        if yaw_deg > 0.0:
            return "right", False, "Turn slightly more right"

    if abs(pitch_deg) >= config.vertical_pitch_min_deg:
        return "vertical", False, "Tilt up a little more"

    return "frontal", False, "Hold steady and keep the face centered"


def estimate_face_pose(
    landmarks: np.ndarray | None,
    frame_size: tuple[int, int],
    face_size: int,
    config: EnrollmentPoseConfig,
) -> FacePose | None:
    if not config.enabled:
        return None
    if landmarks is None:
        return FacePose(
            yaw_deg=None,
            pitch_deg=None,
            roll_deg=None,
            face_size=face_size,
            bucket="unknown",
            verified=False,
            reason="No usable face landmarks",
        )

    normalized = _normalize_landmarks(landmarks)
    if normalized is None:
        return FacePose(
            yaw_deg=None,
            pitch_deg=None,
            roll_deg=None,
            face_size=face_size,
            bucket="unknown",
            verified=False,
            reason="Not enough face landmarks",
        )

    pose = _solve_head_pose(normalized, frame_size)
    if pose is None:
        return FacePose(
            yaw_deg=None,
            pitch_deg=None,
            roll_deg=None,
            face_size=face_size,
            bucket="unknown",
            verified=False,
            reason="Unable to estimate head pose",
        )

    yaw_deg, pitch_deg, roll_deg = pose
    bucket, verified, reason = _classify_orientation_pose(
        yaw_deg,
        pitch_deg,
        roll_deg,
        config,
    )
    return FacePose(
        yaw_deg=float(yaw_deg),
        pitch_deg=float(pitch_deg),
        roll_deg=float(roll_deg),
        face_size=face_size,
        bucket=bucket,
        verified=verified,
        reason=reason,
    )
