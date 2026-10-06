from __future__ import annotations



from pipeline.production.recognition.enrollment_pose_targets import (
    BACKEND_DOWN_PITCH_MAX_DEG,
    BACKEND_DOWN_PITCH_MIN_DEG,
    BACKEND_VERTICAL_PITCH_MAX_DEG,
    BACKEND_VERTICAL_PITCH_MIN_DEG,
    DOWN_PITCH_MAX_DEG,
    DOWN_PITCH_MIN_DEG,
    VERTICAL_PITCH_MAX_DEG,
    VERTICAL_PITCH_MIN_DEG,
    pitch_matches_backend_vertical_target,
    pitch_matches_vertical_target,
    yaw_matches_full_profile_target,
)
from pipeline.production.recognition.enrollment_video import _pose_matches_target
from pipeline.production.types import FacePose








def test_vertical_targets_accept_moderate_pitch_and_reject_shallow_or_extreme_pitch() -> None:
    assert pitch_matches_vertical_target(16.0, "vertical") is True
    assert pitch_matches_vertical_target(22.0, "vertical") is True
    assert pitch_matches_vertical_target(28.0, "vertical") is True
    assert pitch_matches_vertical_target(15.9, "vertical") is False
    assert pitch_matches_vertical_target(28.1, "vertical") is False

    assert pitch_matches_vertical_target(-20.0, "down") is True
    assert pitch_matches_vertical_target(-17.0, "down") is True
    assert pitch_matches_vertical_target(-14.0, "down") is True
    assert pitch_matches_vertical_target(-20.1, "down") is False
    assert pitch_matches_vertical_target(-13.9, "down") is False


def test_backend_vertical_tolerance_contains_browser_target_without_becoming_unbounded() -> None:
    assert BACKEND_VERTICAL_PITCH_MIN_DEG < VERTICAL_PITCH_MIN_DEG
    assert BACKEND_VERTICAL_PITCH_MAX_DEG > VERTICAL_PITCH_MAX_DEG
    assert BACKEND_DOWN_PITCH_MIN_DEG < DOWN_PITCH_MIN_DEG
    assert BACKEND_DOWN_PITCH_MAX_DEG > DOWN_PITCH_MAX_DEG

    assert pitch_matches_backend_vertical_target(10.0, "vertical") is True
    assert pitch_matches_backend_vertical_target(34.0, "vertical") is True
    assert pitch_matches_backend_vertical_target(9.9, "vertical") is False
    assert pitch_matches_backend_vertical_target(34.1, "vertical") is False
    assert pitch_matches_backend_vertical_target(-34.0, "down") is True
    assert pitch_matches_backend_vertical_target(-10.989, "down") is True
    assert pitch_matches_backend_vertical_target(-9.9, "down") is False
    assert pitch_matches_backend_vertical_target(-34.1, "down") is False


def test_backend_full_profile_range_matches_browser_sweep() -> None:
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
    assert _pose_matches_target(pose(-14.0), "down") is True
    assert _pose_matches_target(pose(-32.0), "down") is True
    assert _pose_matches_target(pose(-9.9), "down") is False
    assert _pose_matches_target(pose(-34.1), "down") is False

    jetson_down = FacePose(
        yaw_deg=-4.468,
        pitch_deg=-10.989,
        roll_deg=0.055,
        face_size=96,
        bucket="frontal",
        verified=False,
        reason="backend variance",
    )
    assert _pose_matches_target(jetson_down, "down") is True
    assert _pose_matches_target(jetson_down, "vertical") is False

    off_axis_down = FacePose(
        yaw_deg=20.0,
        pitch_deg=-20.0,
        roll_deg=0.0,
        face_size=96,
        bucket="vertical",
        verified=False,
        reason="off axis",
    )
    assert _pose_matches_target(off_axis_down, "down") is False
