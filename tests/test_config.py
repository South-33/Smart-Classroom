from __future__ import annotations

import pytest

from smartcampus.config import load_config_payload


def test_config_defaults_to_unlimited_face_checks() -> None:
    config = load_config_payload(None)

    assert config.face.max_face_checks_per_track is None
    assert config.face.enrollment_pose.enabled is True


def test_config_rejects_invalid_doorway_boundaries() -> None:
    with pytest.raises(ValueError):
        load_config_payload(
            {
                "doorway": {
                    "axis": "x",
                    "outside_max": 0.7,
                    "inside_min": 0.6,
                    "stable_frames": 3
                }
            }
        )


def test_config_rejects_invalid_pose_thresholds() -> None:
    with pytest.raises(ValueError):
        load_config_payload(
            {
                "face": {
                    "enrollment_pose": {
                        "enabled": True,
                        "frontal_yaw_max_deg": -1
                    }
                }
            }
        )
