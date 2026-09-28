from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from smartcampus.person.topdown_pose import TopDownPoseTracker
from smartcampus.person.ultralytics_batched import BatchedTrackResult
from smartcampus.person.yolo_pose_frame import PoseFrameDetections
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

    assert enriched is base_track
    assert enriched.track_id == 17
    assert enriched.bbox == (102, 122, 302, 622)
    assert enriched.confidence == 0.89
    assert enriched.association_stage == "high"
    assert enriched.association_cost == 0.12
    assert enriched.association_margin == 0.03
    assert enriched.association_reciprocal is False


def test_topdown_tracker_accepts_an_injected_pose_runner() -> None:
    class Base:
        task = "detect"
        trackers = []
        tracker_type = "fasttrack"
        frame_rates = (30, 30)
        appearance_encoder = None

    class PoseRunner:
        backend_name = "yolo_pose_frame"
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
    assert tracker.pose_backend == "yolo_pose_frame"


def test_full_frame_pose_runs_for_small_far_tracked_person() -> None:
    tracked = SimpleNamespace(
        track_id=7,
        xyxy=np.asarray((100.0, 100.0, 140.0, 180.0), dtype=np.float32),
        score=0.88,
        frame_id=1,
        is_activated=True,
    )
    tracker_state = SimpleNamespace(
        frame_id=1,
        tracked_stracks=[tracked],
        lost_stracks=[],
    )

    class Base:
        task = "detect"
        trackers = [tracker_state]
        tracker_type = "sfsort"
        frame_rates = (30,)
        appearance_encoder = None
        detector_max_side = 640
        last_prepared_model_input = None

        def track_frames(self, frames, *, stream_indices=None, detector_frames=None, **_kwargs):
            return [BatchedTrackResult(person_tracks=[], detector_imgsz=(384, 640))]

    class PoseRunner:
        backend_name = "yolo_pose_frame"
        forensic_trace_enabled = False
        last_timeline = None
        last_preprocess_worker_timelines = []

        def __init__(self) -> None:
            self.calls = 0

        def infer_frames(self, frames, *, model_input=None):
            self.calls += 1
            assert len(frames) == 1
            empty = PoseFrameDetections(
                boxes=np.empty((0, 4), dtype=np.float32),
                confidences=np.empty((0,), dtype=np.float32),
                keypoints=np.empty((0, 17, 3), dtype=np.float32),
            )
            return ([empty], 0.0, 0.0, 0.0)

        def close(self) -> None:
            pass

    runner = PoseRunner()
    tracker = TopDownPoseTracker(
        Base(),
        pose_runner=runner,
        detect_every=1,
        pose_schedule="all",
    )
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    result = tracker.track_frames([frame], stream_indices=[0], detector_frames=[frame])

    assert runner.calls == 1
    assert [track.track_id for track in result[0].person_tracks] == [7]
