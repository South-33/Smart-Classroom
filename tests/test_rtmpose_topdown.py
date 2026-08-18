from __future__ import annotations

import numpy as np

from smartcampus.backends.rtmpose_topdown import RTMPoseCudaRunner, RTMPoseTopDownTracker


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


def _pose_gate_tracker(ratio: float | None) -> RTMPoseTopDownTracker:
    tracker = object.__new__(RTMPoseTopDownTracker)
    tracker.pose_gate_floor_ratios = {0: ratio}
    return tracker


def test_pose_gate_skips_only_clearly_distant_inside_group() -> None:
    tracker = _pose_gate_tracker(0.76)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    rois = {
        1: ((350.0, 420.0, 550.0, 740.0), 0.9),
        2: ((800.0, 470.0, 980.0, 830.0), 0.9),
    }
    assert tracker._stream_pose_eligible(0, frame, rois) is True

    far_rois = {
        1: ((350.0, 420.0, 550.0, 740.0), 0.9),
        2: ((800.0, 420.0, 980.0, 760.0), 0.9),
    }
    assert tracker._stream_pose_eligible(0, frame, far_rois) is False


def test_pose_gate_fails_open_for_partial_edge_track() -> None:
    tracker = _pose_gate_tracker(0.76)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    rois = {1: ((0.0, 500.0, 90.0, 770.0), 0.9)}
    assert tracker._stream_pose_eligible(0, frame, rois) is True


def test_rtmpose_batch_plan_uses_fixed_graph_sizes() -> None:
    assert RTMPoseCudaRunner._batch_plan(0) == ()
    assert RTMPoseCudaRunner._batch_plan(1) == (1,)
    assert RTMPoseCudaRunner._batch_plan(2) == (2,)
    assert RTMPoseCudaRunner._batch_plan(3) == (2, 1)
    assert RTMPoseCudaRunner._batch_plan(4) == (4,)
    assert RTMPoseCudaRunner._batch_plan(5) == (4, 1)
    assert RTMPoseCudaRunner._batch_plan(6) == (4, 2)
    assert RTMPoseCudaRunner._batch_plan(7) == (4, 2, 1)
    assert RTMPoseCudaRunner._batch_plan(8) == (4, 4)


def test_pose_gate_disabled_stream_runs_pose_for_any_track() -> None:
    tracker = _pose_gate_tracker(None)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    rois = {1: ((400.0, 300.0, 500.0, 500.0), 0.9)}
    assert tracker._stream_pose_eligible(0, frame, rois) is True
