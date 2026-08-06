from __future__ import annotations

# Moderate vertical poses preserve eye visibility and remain distinct from the
# frontal band. Keep these values aligned with web/src/faceGuidance.ts.
VERTICAL_PITCH_MIN_DEG = 16.0
VERTICAL_PITCH_MAX_DEG = 28.0
DOWN_PITCH_MIN_DEG = -VERTICAL_PITCH_MAX_DEG
DOWN_PITCH_MAX_DEG = -VERTICAL_PITCH_MIN_DEG


def pitch_matches_vertical_target(pitch_deg: float, target_bucket: str) -> bool:
    pitch = float(pitch_deg)
    if target_bucket == "vertical":
        return VERTICAL_PITCH_MIN_DEG <= pitch <= VERTICAL_PITCH_MAX_DEG
    if target_bucket == "down":
        return DOWN_PITCH_MIN_DEG <= pitch <= DOWN_PITCH_MAX_DEG
    return False
