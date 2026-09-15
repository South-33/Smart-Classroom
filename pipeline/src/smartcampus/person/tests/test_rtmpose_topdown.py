from __future__ import annotations

import numpy as np

from smartcampus.person.rtmpose_topdown import RTMPoseCudaRunner, TopDownPoseTracker
from smartcampus.types import PersonTrack


def test_cached_pose_remaps_with_track_bbox() -> None:
    keypoints = (
        (10.0, 20.0, 0.9),
        (50.0, 50.0, 0.8),
        (90.0, 80.0, 0.7),
    )
    remapped = TopDownPoseTracker._remap_keypoints(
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
    remapped = TopDownPoseTracker._remap_keypoints(
        keypoints,
        (0.0, 0.0, 10.0, 10.0),
        (10.0, 20.0, 30.0, 40.0),
    )
    assert remapped[0][2] == 0.456


def test_pose_enrichment_preserves_tracker_association_evidence() -> None:
    base_track = PersonTrack(
        track_id=17,
        bbox=(100, 120, 300, 620),
        confidence=0.91,
        class_id=0,
        class_name="person",
        association_stage="high",
        association_cost=0.12,
        association_margin=0.03,
        association_reciprocal=False,
    )

    enriched = TopDownPoseTracker._with_pose(
        base_track,
        track_id=17,
        bbox=(102, 122, 302, 622),
        confidence=0.89,
        keypoints=None,
    )

    assert enriched.track_id == 17
    assert enriched.bbox == (102, 122, 302, 622)
    assert enriched.confidence == 0.89
    assert enriched.association_stage == "high"
    assert enriched.association_cost == 0.12
    assert enriched.association_margin == 0.03
    assert enriched.association_reciprocal is False


def test_pose_gate_keeps_bottom_edge_and_direct_top_quarter_neighbor_only() -> None:
    tracker = object.__new__(TopDownPoseTracker)
    tracker.pose_gate_floor_ratios = {0: 0.99}
    rois = {
        1: ((700.0, 300.0, 1000.0, 1075.0), 0.9),  # touches bottom edge
        2: ((760.0, 250.0, 930.0, 430.0), 0.8),  # overlaps direct top quarter
        3: ((780.0, 520.0, 950.0, 700.0), 0.7),  # overlaps lower body only
        4: ((0.0, 420.0, 120.0, 720.0), 0.6),  # side edge alone is irrelevant
        5: ((820.0, 180.0, 900.0, 300.0), 0.5),  # touches neighbor 2 only
    }
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    assert tracker._pose_eligible_track_ids(0, frame, rois) == {1, 2}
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


def test_topdown_tracker_accepts_an_injected_pose_runner() -> None:
    class Base:
        task = "detect"
        trackers = []
        tracker_type = "fasttrack"
        frame_rates = (30, 30)
        appearance_encoder = None

    class PoseRunner:
        backend_name = "yolo_pose_grid"
        forensic_trace_enabled = False
        last_timeline = None
        last_preprocess_worker_timelines = []

        def close(self) -> None:
            pass

    runner = PoseRunner()
    tracker = TopDownPoseTracker(
        Base(),
        pose_runner=runner,
        detect_every=1,
        pose_schedule="all",
    )

    assert tracker.pose is runner
    assert tracker.pose_backend == "yolo_pose_grid"
