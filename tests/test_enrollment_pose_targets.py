from __future__ import annotations

from pathlib import Path
import re

from smartcampus.config import EnrollmentPoseConfig
from smartcampus.enrollment_pose_targets import (
    DOWN_PITCH_MAX_DEG,
    DOWN_PITCH_MIN_DEG,
    FULL_PROFILE_YAW_MAX_DEG,
    FULL_PROFILE_YAW_MIN_DEG,
    VERTICAL_PITCH_MAX_DEG,
    VERTICAL_PITCH_MIN_DEG,
    pitch_matches_vertical_target,
    yaw_matches_full_profile_target,
)
from smartcampus.enrollment_video import _pose_matches_target
from smartcampus.types import FacePose


ROOT = Path(__file__).resolve().parents[1]


def _browser_pitch_range(bucket: str) -> tuple[float, float]:
    source = (ROOT / "web" / "src" / "faceGuidance.ts").read_text(encoding="utf-8")
    match = re.search(
        rf'\{{ bucket: "{bucket}"[^\n]+pitch: \[(-?\d+(?:\.\d+)?), (-?\d+(?:\.\d+)?)\]',
        source,
    )
    assert match is not None, f"Missing browser pose target for {bucket}"
    return float(match.group(1)), float(match.group(2))


def test_browser_and_backend_vertical_ranges_are_identical() -> None:
    assert _browser_pitch_range("up") == (VERTICAL_PITCH_MIN_DEG, VERTICAL_PITCH_MAX_DEG)
    assert _browser_pitch_range("down") == (DOWN_PITCH_MIN_DEG, DOWN_PITCH_MAX_DEG)
    assert EnrollmentPoseConfig().vertical_pitch_min_deg == VERTICAL_PITCH_MIN_DEG


def test_vertical_targets_accept_moderate_pitch_and_reject_shallow_or_extreme_pitch() -> None:
    assert pitch_matches_vertical_target(16.0, "vertical") is True
    assert pitch_matches_vertical_target(22.0, "vertical") is True
    assert pitch_matches_vertical_target(28.0, "vertical") is True
    assert pitch_matches_vertical_target(15.9, "vertical") is False
    assert pitch_matches_vertical_target(28.1, "vertical") is False

    assert pitch_matches_vertical_target(-28.0, "down") is True
    assert pitch_matches_vertical_target(-22.0, "down") is True
    assert pitch_matches_vertical_target(-16.0, "down") is True
    assert pitch_matches_vertical_target(-28.1, "down") is False
    assert pitch_matches_vertical_target(-15.9, "down") is False


def test_backend_full_profile_range_matches_browser_sweep() -> None:
    source = (ROOT / "web" / "src" / "App.tsx").read_text(encoding="utf-8")
    assert "match: yaw >= -65 && yaw <= -38" in source
    assert "match: yaw >= 38 && yaw <= 65" in source
    assert FULL_PROFILE_YAW_MIN_DEG == 38.0
    assert FULL_PROFILE_YAW_MAX_DEG == 65.0

    assert yaw_matches_full_profile_target(-65.0, "left") is True
    assert yaw_matches_full_profile_target(-59.3, "left") is True
    assert yaw_matches_full_profile_target(-37.9, "left") is False
    assert yaw_matches_full_profile_target(-65.1, "left") is False
    assert yaw_matches_full_profile_target(38.0, "right") is True
    assert yaw_matches_full_profile_target(65.0, "right") is True
    assert yaw_matches_full_profile_target(65.1, "right") is False


def test_backend_pose_acceptance_distinguishes_up_down_and_frontal() -> None:
    def pose(pitch: float) -> FacePose:
        return FacePose(
            yaw_deg=0.0,
            pitch_deg=pitch,
            roll_deg=0.0,
            face_size=96,
            bucket="vertical",
            verified=True,
            reason="vertical",
        )

    assert _pose_matches_target(pose(22.0), "vertical") is True
    assert _pose_matches_target(pose(22.0), "down") is False
    assert _pose_matches_target(pose(-22.0), "vertical") is False
    assert _pose_matches_target(pose(-22.0), "down") is True
    assert _pose_matches_target(pose(-14.0), "down") is False
    assert _pose_matches_target(pose(-32.0), "down") is False
