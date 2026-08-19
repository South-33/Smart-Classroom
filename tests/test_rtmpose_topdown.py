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


def test_pose_gate_keeps_near_edge_and_direct_overlap_only() -> None:
    tracker = object.__new__(RTMPoseTopDownTracker)
    tracker.pose_gate_floor_ratios = {0: 0.76}
    rois = {
        1: ((700.0, 400.0, 1000.0, 900.0), 0.9),  # near
        2: ((1005.0, 430.0, 1100.0, 730.0), 0.8),  # near-contact neighbor
        3: ((1080.0, 450.0, 1220.0, 700.0), 0.7),  # overlaps 2 only
        4: ((0.0, 420.0, 120.0, 720.0), 0.6),  # edge clipped
        5: ((1300.0, 350.0, 1450.0, 700.0), 0.5),  # far
    }
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    assert tracker._pose_eligible_track_ids(0, frame, rois) == {1, 2, 4}
    assert tracker._pose_eligible_track_ids(1, frame, rois) == set(rois)


def test_rtmpose_batch_plan_uses_fixed_graph_sizes() -> None:
    assert RTMPoseCudaRunner._batch_plan(0) == ()
    assert RTMPoseCudaRunner._batch_plan(1) == (1,)
    assert RTMPoseCudaRunner._batch_plan(2) == (2,)
    assert RTMPoseCudaRunner._batch_plan(3) == (2, 1)
    assert RTMPoseCudaRunner._batch_plan(4) == (4,)
    assert RTMPoseCudaRunner._batch_plan(5) == (4, 1)
    assert RTMPoseCudaRunner._batch_plan(6) == (4, 2)
    assert RTMPoseCudaRunner._batch_plan(7) == (4, 2, 1)
    assert RTMPoseCudaRunner._batch_plan(8) == (8,)
    assert RTMPoseCudaRunner._batch_plan(10) == (8, 2)
    assert RTMPoseCudaRunner._batch_plan(11) == (8, 2, 1)
    assert RTMPoseCudaRunner._batch_plan(16) == (8, 8)
