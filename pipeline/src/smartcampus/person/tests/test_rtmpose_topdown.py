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
