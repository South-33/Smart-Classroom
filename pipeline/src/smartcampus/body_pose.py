from __future__ import annotations

from collections.abc import Sequence


PoseKeypoint = tuple[float, float, float]
PoseKeypoints = tuple[PoseKeypoint, ...]

# COCO 17-keypoint connections. Rendering happens only in the rate-limited
# preview publisher, never in the inference loop.
COCO_SKELETON = (
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
)


def pose_allows_face_search(
    keypoints: Sequence[Sequence[float]] | None,
    bbox: tuple[int, int, int, int] | None = None,
    *,
    minimum_confidence: float = 0.45,
) -> bool | None:
    """Return whether reliable body pose supports running SCRFD.

    ``None`` means pose is unavailable or too weak to decide, so callers must
    preserve the normal face-detector fallback. ``False`` is deliberately
    stricter: a reliable body pose has no usable nose-and-eye evidence, making
    a face search an avoidable GPU pass for that frame.
    """
    if keypoints is None or len(keypoints) < 13:
        return None

    def visible(index: int) -> bool:
        point = keypoints[index]
        return len(point) >= 3 and float(point[2]) >= minimum_confidence

    face_visible = visible(0) and visible(1) and visible(2)
    if face_visible and bbox is not None:
        box_width = max(1.0, float(bbox[2] - bbox[0]))
        eye_span = abs(float(keypoints[1][0]) - float(keypoints[2][0]))
        face_visible = eye_span >= box_width * 0.025
    if face_visible:
        return True

    # Only reject when the body pose itself is reliable. A tiny, clipped, or
    # otherwise weak pose must still get SCRFD's independent chance to find a
    # face; this avoids turning pose misses into recognition misses.
    reliable_body = sum(visible(index) for index in (5, 6, 11, 12)) >= 2
    return False if reliable_body else None


def estimate_pose_direction(
    keypoints: Sequence[Sequence[float]],
    bbox: tuple[int, int, int, int],
    *,
    minimum_confidence: float = 0.35,
) -> str:
    """Return a conservative camera-relative direction from COCO keypoints.

    This is a UI/entry-policy hint, not a substitute for SCRFD face landmarks
    or a calibrated 3D pose estimator.
    """
    if len(keypoints) < 13:
        return "UNCERTAIN"

    def visible(index: int) -> bool:
        point = keypoints[index]
        return len(point) >= 3 and float(point[2]) >= minimum_confidence

    width = max(1.0, float(bbox[2] - bbox[0]))
    nose_visible = visible(0)
    left_eye_visible = visible(1)
    right_eye_visible = visible(2)

    if nose_visible and left_eye_visible and right_eye_visible:
        left_eye_x = float(keypoints[1][0])
        right_eye_x = float(keypoints[2][0])
        eye_width = abs(right_eye_x - left_eye_x)
        if eye_width >= width * 0.035:
            eye_midpoint = (left_eye_x + right_eye_x) * 0.5
            offset = (float(keypoints[0][0]) - eye_midpoint) / eye_width
            if offset <= -0.22:
                return "CAMERA LEFT"
            if offset >= 0.22:
                return "CAMERA RIGHT"
            return "FRONT"

    # With the face hidden, consistent anatomical left/right ordering across
    # shoulders and hips is useful evidence that the person's back is visible.
    if all(visible(index) for index in (5, 6, 11, 12)):
        left_shoulder_x = float(keypoints[5][0])
        right_shoulder_x = float(keypoints[6][0])
        left_hip_x = float(keypoints[11][0])
        right_hip_x = float(keypoints[12][0])
        shoulder_span = abs(left_shoulder_x - right_shoulder_x)
        if shoulder_span < width * 0.12:
            return "SIDE"
        if (
            left_shoulder_x < right_shoulder_x
            and left_hip_x < right_hip_x
            and not nose_visible
        ):
            return "AWAY"

    if nose_visible and left_eye_visible != right_eye_visible:
        return "SIDE"
    return "UNCERTAIN"
