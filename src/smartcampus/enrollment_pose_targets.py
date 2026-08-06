from __future__ import annotations

# Moderate vertical poses preserve eye visibility and remain distinct from the
# frontal band. Keep these values aligned with web/src/faceGuidance.ts.
VERTICAL_PITCH_MIN_DEG = 16.0
VERTICAL_PITCH_MAX_DEG = 28.0
DOWN_PITCH_MIN_DEG = -VERTICAL_PITCH_MAX_DEG
DOWN_PITCH_MAX_DEG = -VERTICAL_PITCH_MIN_DEG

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


def pitch_matches_vertical_target(pitch_deg: float, target_bucket: str) -> bool:
    pitch = float(pitch_deg)
    if target_bucket == "vertical":
        return VERTICAL_PITCH_MIN_DEG <= pitch <= VERTICAL_PITCH_MAX_DEG
    if target_bucket == "down":
        return DOWN_PITCH_MIN_DEG <= pitch <= DOWN_PITCH_MAX_DEG
    return False
