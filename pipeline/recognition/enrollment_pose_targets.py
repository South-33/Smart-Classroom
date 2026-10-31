from __future__ import annotations

# Moderate vertical poses preserve eye visibility. The downward target is
# intentionally shallower because a deep chin tuck is uncomfortable and hides
# more useful face geometry. Keep these values aligned with ui/enrollment/src/faceGuidance.ts.
VERTICAL_PITCH_MIN_DEG = 20.0
VERTICAL_PITCH_MAX_DEG = 30.0
DOWN_PITCH_MIN_DEG = -20.0
DOWN_PITCH_MAX_DEG = -14.0

# Tolerances for independently measured head poses, not browser capture
# targets. Guided pose crops use validated browser metadata for these labels.
BACKEND_VERTICAL_PITCH_MIN_DEG = 10.0
BACKEND_VERTICAL_PITCH_MAX_DEG = 34.0
BACKEND_DOWN_PITCH_MIN_DEG = -BACKEND_VERTICAL_PITCH_MAX_DEG
BACKEND_DOWN_PITCH_MAX_DEG = -BACKEND_VERTICAL_PITCH_MIN_DEG
BACKEND_VERTICAL_YAW_MAX_DEG = 18.0
BACKEND_VERTICAL_ROLL_MAX_DEG = 16.0

# Keep independently measured profiles within the browser capture band.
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
