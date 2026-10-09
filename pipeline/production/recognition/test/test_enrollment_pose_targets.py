from __future__ import annotations



from pipeline.production.recognition.enrollment_video import _pose_matches_target
from pipeline.production.types import FacePose

def test_enrollment_pose_acceptance_distinguishes_supported_views() -> None:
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

    left = FacePose(
        yaw_deg=-48.0,
        pitch_deg=0.0,
        roll_deg=0.0,
        face_size=96,
        bucket="left",
        verified=True,
        reason="left",
    )
    too_far_left = FacePose(
        yaw_deg=-70.0,
        pitch_deg=0.0,
        roll_deg=0.0,
        face_size=96,
        bucket="left",
        verified=True,
        reason="left",
    )
    assert _pose_matches_target(left, "left") is True
    assert _pose_matches_target(too_far_left, "left") is False
