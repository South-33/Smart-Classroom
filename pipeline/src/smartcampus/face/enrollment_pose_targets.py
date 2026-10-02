from __future__ import annotations

# Moderate vertical poses preserve eye visibility. The downward target is
# intentionally shallower because a deep chin tuck is uncomfortable and hides
# more useful face geometry. Keep these values aligned with ui/enrollment/src/faceGuidance.ts.
VERTICAL_PITCH_MIN_DEG = 16.0
VERTICAL_PITCH_MAX_DEG = 28.0
DOWN_PITCH_MIN_DEG = -20.0
DOWN_PITCH_MAX_DEG = -14.0

# Backend solvePnP pitch is intentionally a validation tolerance, not the
# browser capture target. The exact same verified down frame measured -16.37
# degrees in MediaPipe, -19.47 in laptop SCRFD, and -10.99 in Jetson TensorRT
# SCRFD. Keep the backend band bounded, sign-specific, and wide enough to
# contain that cross-runtime variance without accepting frontal or extreme
# vertical poses.
BACKEND_VERTICAL_PITCH_MIN_DEG = 10.0
BACKEND_VERTICAL_PITCH_MAX_DEG = 34.0
BACKEND_DOWN_PITCH_MIN_DEG = -BACKEND_VERTICAL_PITCH_MAX_DEG
BACKEND_DOWN_PITCH_MAX_DEG = -BACKEND_VERTICAL_PITCH_MIN_DEG
BACKEND_VERTICAL_YAW_MAX_DEG = 18.0
BACKEND_VERTICAL_ROLL_MAX_DEG = 16.0

# The browser sweep accepts a deep profile through 65 degrees. SCRFD's
# five-point solvePnP estimate can differ from MediaPipe by a few degrees on
# the same image, so backend validation must use the same bounded capture band
# rather than rejecting a valid browser-captured profile at 58-65 degrees.
FULL_PROFILE_YAW_MIN_DEG = 38.0
FULL_PROFILE_YAW_MAX_DEG = 65.0


def yaw_matches_full_profile_target(yaw_deg: float, target_bucket: str) -> bool:
    yaw = float(yaw_deg)
    if target_bucket == "left":
        return -FULL_PROFILE_YAW_MAX_DEG <= yaw <= -FULL_PROFILE_YAW_MIN_DEG
    if target_bucket == "right":
        return FULL_PROFILE_YAW_MIN_DEG <= yaw <= FULL_PROFILE_YAW_MAX_DEG
    return False


def pitch_matches_backend_vertical_target(pitch_deg: float, target_bucket: str) -> bool:
    pitch = float(pitch_deg)
    if target_bucket == "vertical":
        return BACKEND_VERTICAL_PITCH_MIN_DEG <= pitch <= BACKEND_VERTICAL_PITCH_MAX_DEG
    if target_bucket == "down":
        return BACKEND_DOWN_PITCH_MIN_DEG <= pitch <= BACKEND_DOWN_PITCH_MAX_DEG
    return False


def pitch_matches_vertical_target(pitch_deg: float, target_bucket: str) -> bool:
    pitch = float(pitch_deg)
    if target_bucket == "vertical":
        return VERTICAL_PITCH_MIN_DEG <= pitch <= VERTICAL_PITCH_MAX_DEG
    if target_bucket == "down":
        return DOWN_PITCH_MIN_DEG <= pitch <= DOWN_PITCH_MAX_DEG
    return False
