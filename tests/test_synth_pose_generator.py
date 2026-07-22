import pytest

from smartcampus.synth_pose_generator import (
    GaitDynamicsConfig,
    SyntheticPoseTrajectoryGenerator,
)


def test_generator_creates_valid_samples() -> None:
    generator = SyntheticPoseTrajectoryGenerator()
    samples = generator.generate_primitive_sequence("approach_facing_cam", duration_seconds=1.0)
    assert len(samples) > 0
    first = samples[0]
    assert first.keypoints_2d.shape == (17, 3)
    assert first.movement_primitive == "approach_facing_cam"
    assert first.is_facing_camera is True


def test_profile_occlusion_lowers_confidence() -> None:
    generator = SyntheticPoseTrajectoryGenerator()
    samples = generator.generate_primitive_sequence("pass_by_left", duration_seconds=1.0)
    assert len(samples) > 0
    first = samples[0]
    # In profile left (yaw 90), right ear (idx 4) should be occluded
    r_ear_conf = first.keypoints_2d[4][2]
    assert r_ear_conf < 0.25


def test_turn_around_pivot_updates_facing() -> None:
    generator = SyntheticPoseTrajectoryGenerator()
    samples = generator.generate_primitive_sequence("turn_around_pivot", duration_seconds=2.0)
    assert len(samples) >= 10
    first = samples[0]
    last = samples[-1]
    assert first.is_facing_camera is True
    assert last.is_facing_camera is False
