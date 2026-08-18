from __future__ import annotations

from smartcampus.backends.rtmpose_topdown import RTMPoseTopDownTracker


def test_cached_pose_remaps_with_track_bbox() -> None:
    keypoints = (
        (10.0, 20.0, 0.9),
        (50.0, 50.0, 0.8),
        (90.0, 80.0, 0.7),
    )
    remapped = RTMPoseTopDownTracker._remap_keypoints(
        keypoints,
        (0.0, 0.0, 100.0, 100.0),
        (100.0, 200.0, 300.0, 500.0),
    )
    assert remapped == (
        (120.0, 260.0, 0.9),
        (200.0, 350.0, 0.8),
        (280.0, 440.0, 0.7),
    )


def test_cached_pose_preserves_confidence() -> None:
    keypoints = ((5.0, 5.0, 0.456),)
    remapped = RTMPoseTopDownTracker._remap_keypoints(
        keypoints,
        (0.0, 0.0, 10.0, 10.0),
        (10.0, 20.0, 30.0, 40.0),
    )
    assert remapped[0][2] == 0.456
