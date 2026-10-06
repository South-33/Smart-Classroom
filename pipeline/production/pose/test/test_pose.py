from __future__ import annotations

import pytest

from pipeline.production.config import EnrollmentPoseConfig
from pipeline.production.pose.pose import _canonical_pitch_deg, _classify_orientation_pose


@pytest.mark.parametrize(
    ("raw_pitch", "expected"),
    [
        (173.5, 6.5),
        (153.75, 26.25),
        (-160.5, -19.5),
        (22.0, 22.0),
        (-22.0, -22.0),
    ],
)
def test_canonical_pitch_folds_equivalent_solvepnp_rotations(
    raw_pitch: float,
    expected: float,
) -> None:
    assert _canonical_pitch_deg(raw_pitch) == pytest.approx(expected)


def test_canonical_pitch_restores_normal_enrollment_pose_classification() -> None:
    config = EnrollmentPoseConfig(vertical_pitch_min_deg=16.0)

    assert _classify_orientation_pose(1.0, _canonical_pitch_deg(173.5), 0.0, config)[:2] == (
        "frontal",
        True,
    )
    assert _classify_orientation_pose(-23.0, _canonical_pitch_deg(178.0), 2.0, config)[:2] == (
        "left",
        True,
    )
    assert _classify_orientation_pose(2.0, _canonical_pitch_deg(153.75), 1.0, config)[:2] == (
        "vertical",
        True,
    )
    assert _classify_orientation_pose(-3.0, _canonical_pitch_deg(-160.5), 1.0, config)[:2] == (
        "vertical",
        True,
    )
