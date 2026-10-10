from __future__ import annotations

from types import SimpleNamespace
import threading
import time

import numpy as np
import pytest

from pipeline.production.pose.topdown_pose import PoseEnricher
from pipeline.production.tracking.tracker import BatchedTrackResult
from pipeline.production.pose.yolo_pose_frame import PoseFrameDetections
from pipeline.production.types import PersonTrack
from pipeline.production.gpu_queue import LowPriorityGpuQueue


@pytest.mark.parametrize("active_cameras,maximum", [((), 2), ((0,), 2), ((1,), 2), ((0, 1), 2), ((0, 1), 4), ((0,), 3)])
def test_enrollment_fills_spare_pose_slots_without_publishing_student_tracks(active_cameras, maximum) -> None:
    class Base:
        task = "detect"
        last_prepared_model_input = None
        trackers = [
            SimpleNamespace(frame_id=1, lost_stracks=[], tracked_stracks=[
                SimpleNamespace(track_id=index + 1, xyxy=np.asarray((100, 100, 200, 300)), score=.9, frame_id=1, is_activated=True)
            ] if index in active_cameras else [])
            for index in range(2)
        ]

        def track_frames(self, frames, **kwargs):
            return [BatchedTrackResult(
                person_tracks=[PersonTrack(index + 1, (100, 100, 200, 300), .9)]
                if index in active_cameras else [],
                detector_imgsz=(384, 640),
            ) for index, _ in enumerate(frames)]

    class PoseRunner:
        last_timeline = None
        last_preprocess_worker_timelines = []

        def __init__(self):
            self.batch_sizes = []
            self.camera_indices = []

        def prepare_mixed_input(self, shared_input, indices, enrollment_frames):
            self.camera_indices.append(indices)
            return None

        def infer_frames(self, frames, **kwargs):
            self.batch_sizes.append(len(frames))
            return [PoseFrameDetections(
                boxes=np.empty((0, 4), dtype=np.float32),
                confidences=np.asarray([frame[0, 0, 0]], dtype=np.float32),
                keypoints=np.empty((0, 17, 3), dtype=np.float32),
            ) for frame in frames], 0.0, 0.0, 0.0

    queue = LowPriorityGpuQueue()
    pose = PoseRunner()
    tracker = PoseEnricher(Base(), pose_runner=pose)
    tracker.enrollment_gpu_queue = queue
    tracker.enrollment_pose_capacity = lambda camera_count: maximum - camera_count
    student_frames = [np.full((384, 640, 3), value, dtype=np.uint8) for value in (201, 202)]
    reviewed = []
    worker = threading.Thread(target=lambda: reviewed.extend(queue.call("pose", student_frames, timeout=2)))
    worker.start()
    deadline = time.monotonic() + 1
    while queue._pending is None and time.monotonic() < deadline:
        time.sleep(.001)
    assert queue._pending is not None
    camera_frames = [np.full((384, 640, 3), index, dtype=np.uint8) for index in (0, 1)]
    outputs = tracker.track_frames(camera_frames, detector_frames=camera_frames)
    assert [len(output.person_tracks) for output in outputs] == [int(index in active_cameras) for index in (0, 1)]
    if len(active_cameras) == 1 and maximum == 2:
        assert worker.is_alive()  # Only one of the two JPEGs fit this camera batch.
        tracker.track_frames(camera_frames, detector_frames=camera_frames)
        assert pose.camera_indices == [list(active_cameras), list(active_cameras)]
    elif len(active_cameras) == 2 and maximum == 2:
        assert worker.is_alive()
        assert queue.process_one(None, pose_runner=pose) == "pose"
    worker.join(timeout=1)
    assert not worker.is_alive()
    assert [float(result.confidences[0]) for result in reviewed] == [201, 202]
    assert pose.batch_sizes == ([2, 2] if active_cameras and maximum == 2 else [len(active_cameras) + 2])


def test_cached_pose_remaps_with_track_bbox() -> None:
    keypoints = (
        (10.0, 20.0, 0.9),
        (50.0, 50.0, 0.8),
        (90.0, 80.0, 0.7),
    )
    remapped = PoseEnricher._remap_keypoints(
        keypoints,
        (0.0, 0.0, 100.0, 100.0),
        (100.0, 200.0, 300.0, 500.0),
    )
    assert remapped == (
        (120.0, 260.0, 0.9),
        (200.0, 350.0, 0.8),
        (280.0, 440.0, 0.7),
    )


def test_pose_does_not_resurrect_a_track_absent_from_detector_output() -> None:
    class Base:
        task = "detect"
        trackers = [SimpleNamespace(frame_id=2, tracked_stracks=[
            SimpleNamespace(track_id=7, xyxy=np.asarray((100, 100, 200, 300)), score=.9,
                            frame_id=1, is_activated=True),
        ], lost_stracks=[])]

        def track_frames(self, frames, **kwargs):
            return [BatchedTrackResult(person_tracks=[], detector_imgsz=(384, 640))]

    pose = SimpleNamespace(last_timeline=None, last_preprocess_worker_timelines=[])
    tracker = PoseEnricher(Base(), pose_runner=pose)
    result = tracker.track_frames([np.zeros((384, 640, 3), dtype=np.uint8)])
    assert result[0].person_tracks == []
    assert tracker.last_topdown_pose_batch_size == 0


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

    enriched = PoseEnricher._with_pose(
        base_track,
        keypoints=None,
    )

    assert enriched is base_track
    assert enriched.track_id == 17
    assert enriched.bbox == (100, 120, 300, 620)
    assert enriched.confidence == 0.91
    assert enriched.association_stage == "high"
    assert enriched.association_cost == 0.12
    assert enriched.association_margin == 0.03
    assert enriched.association_reciprocal is False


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
        tracker_type = "tracktrack"
        frame_rates = (30,)
        appearance_encoder = None
        detector_max_side = 640
        last_prepared_model_input = None
        detection_rows = np.asarray([[100, 100, 140, 180, .88, 0]], dtype=np.float32)

        def track_frames(self, frames, *, stream_indices=None, detector_frames=None, **_kwargs):
            return [BatchedTrackResult(
                person_tracks=[PersonTrack(7, (100, 100, 140, 180), .88)],
                detector_imgsz=(384, 640),
                detection_rows=self.detection_rows, detection_frame_shape=(384, 640),
            )]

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
    tracker = PoseEnricher(
        Base(),
        pose_runner=runner,
    )
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    result = tracker.track_frames([frame], stream_indices=[0], detector_frames=[frame])

    assert runner.calls == 1
    assert [track.track_id for track in result[0].person_tracks] == [7]
    assert result[0].detection_rows is tracker.base.detection_rows
    assert result[0].detection_frame_shape == (384, 640)


def test_pose_inference_overlaps_same_frame_tracking() -> None:
    pose_started = threading.Event()
    tracking_started = threading.Event()

    class Base:
        task = "detect"
        trackers = []
        tracker_type = "tracktrack"
        frame_rates = (30,)
        appearance_encoder = None
        detector_max_side = 640
        last_prepared_model_input = None

        def track_frames(
            self,
            frames,
            *,
            stream_indices=None,
            detector_frames=None,
            detections_ready_callback=None,
            **_kwargs,
        ):
            assert detections_ready_callback is not None
            detections_ready_callback([SimpleNamespace(boxes=[object()])])
            tracking_started.set()
            assert pose_started.wait(timeout=1)
            return [
                BatchedTrackResult(
                    person_tracks=[PersonTrack(7, (100, 100, 140, 180), .88)],
                    detector_imgsz=(384, 640),
                )
            ]

    class PoseRunner:
        backend_name = "yolo_pose_frame"
        forensic_trace_enabled = False
        last_timeline = None
        last_preprocess_worker_timelines = []

        def infer_frames(self, frames, *, model_input=None):
            pose_started.set()
            assert tracking_started.wait(timeout=1)
            empty = PoseFrameDetections(
                boxes=np.empty((0, 4), dtype=np.float32),
                confidences=np.empty((0,), dtype=np.float32),
                keypoints=np.empty((0, 17, 3), dtype=np.float32),
            )
            return ([empty], 0.0, 0.0, 0.0)

        def close(self) -> None:
            pass

    tracker = PoseEnricher(
        Base(),
        pose_runner=PoseRunner(),
    )
    frame = np.zeros((384, 640, 3), dtype=np.uint8)
    try:
        result = tracker.track_frames(
            [frame],
            stream_indices=[0],
            detector_frames=[frame],
        )
    finally:
        tracker.close()

    assert pose_started.is_set()
    assert tracking_started.is_set()
    assert [track.track_id for track in result[0].person_tracks] == [7]


def test_pose_starts_from_input_ready_only_after_same_stream_was_populated() -> None:
    pose_started = threading.Event()
    early_callback_seen = threading.Event()

    class Base:
        task = "detect"
        trackers = []
        tracker_type = "tracktrack"
        frame_rates = (30,)
        appearance_encoder = None
        detector_max_side = 640
        last_prepared_model_input = None
        last_detection_counts = (1,)

        def __init__(self) -> None:
            self.calls = 0

        def track_frames(
            self,
            frames,
            *,
            stream_indices=None,
            detector_frames=None,
            input_ready_callback=None,
            detections_ready_callback=None,
        ):
            self.calls += 1
            assert detections_ready_callback is not None
            if self.calls == 1:
                # The first tick has no proven prior stream identity, so it
                # preserves the existing post-detector launch.
                assert input_ready_callback is None
                detections_ready_callback([SimpleNamespace(boxes=[object()])])
            else:
                assert input_ready_callback is not None
                input_ready_callback()
                assert pose_started.wait(timeout=1)
                early_callback_seen.set()
                # The later detector callback must not launch a second pose.
                detections_ready_callback([SimpleNamespace(boxes=[object()])])
            self.last_detection_counts = (1,)
            return [
                BatchedTrackResult(
                    person_tracks=[PersonTrack(7, (100, 100, 140, 180), .88)],
                    detector_imgsz=(384, 640),
                )
            ]

    class PoseRunner:
        backend_name = "yolo_pose_frame"
        forensic_trace_enabled = False
        last_timeline = None
        last_preprocess_worker_timelines = []

        def __init__(self) -> None:
            self.calls = 0

        def infer_frames(self, frames, *, model_input=None):
            self.calls += 1
            pose_started.set()
            empty = PoseFrameDetections(
                boxes=np.empty((0, 4), dtype=np.float32),
                confidences=np.empty((0,), dtype=np.float32),
                keypoints=np.empty((0, 17, 3), dtype=np.float32),
            )
            return ([empty], 0.0, 0.0, 0.0)

        def close(self) -> None:
            pass

    base = Base()
    runner = PoseRunner()
    tracker = PoseEnricher(base, pose_runner=runner)
    frame = np.zeros((384, 640, 3), dtype=np.uint8)
    try:
        tracker.track_frames([frame], stream_indices=[0], detector_frames=[frame])
        pose_started.clear()
        tracker.track_frames([frame], stream_indices=[0], detector_frames=[frame])
    finally:
        tracker.close()

    assert early_callback_seen.is_set()
    assert runner.calls == 2


def test_pending_enrollment_pose_keeps_post_detector_launch() -> None:
    pose_started = threading.Event()

    class PendingQueue:
        def has_pending(self, method=None):
            return method in (None, "pose")

        def claim_batch(self, method, capacity):
            return None

    class Base:
        task = "detect"
        trackers = []
        tracker_type = "tracktrack"
        frame_rates = (30,)
        appearance_encoder = None
        detector_max_side = 640
        last_prepared_model_input = None
        last_detection_counts = (1,)

        def __init__(self) -> None:
            self.calls = 0

        def track_frames(
            self,
            frames,
            *,
            stream_indices=None,
            detector_frames=None,
            input_ready_callback=None,
            detections_ready_callback=None,
        ):
            self.calls += 1
            assert detections_ready_callback is not None
            if self.calls == 1:
                assert input_ready_callback is None
            else:
                assert input_ready_callback is not None
                input_ready_callback()
                # Pending enrollment pose work must suppress the early launch.
                assert not pose_started.is_set()
            detections_ready_callback([SimpleNamespace(boxes=[object()])])
            self.last_detection_counts = (1,)
            return [
                BatchedTrackResult(
                    person_tracks=[PersonTrack(7, (100, 100, 140, 180), .88)],
                    detector_imgsz=(384, 640),
                )
            ]

    class PoseRunner:
        backend_name = "yolo_pose_frame"
        forensic_trace_enabled = False
        last_timeline = None
        last_preprocess_worker_timelines = []

        def infer_frames(self, frames, *, model_input=None):
            pose_started.set()
            empty = PoseFrameDetections(
                boxes=np.empty((0, 4), dtype=np.float32),
                confidences=np.empty((0,), dtype=np.float32),
                keypoints=np.empty((0, 17, 3), dtype=np.float32),
            )
            return ([empty], 0.0, 0.0, 0.0)

        def close(self) -> None:
            pass

    tracker = PoseEnricher(Base(), pose_runner=PoseRunner())
    tracker.enrollment_gpu_queue = PendingQueue()
    frame = np.zeros((384, 640, 3), dtype=np.uint8)
    try:
        tracker.track_frames([frame], stream_indices=[0], detector_frames=[frame])
        pose_started.clear()
        tracker.track_frames([frame], stream_indices=[0], detector_frames=[frame])
    finally:
        tracker.close()

    assert pose_started.is_set()


def test_new_detection_after_empty_tick_keeps_post_detector_pose_launch() -> None:
    pose_started = threading.Event()

    class Base:
        task = "detect"
        trackers = []
        tracker_type = "tracktrack"
        frame_rates = (30,)
        appearance_encoder = None
        detector_max_side = 640
        last_prepared_model_input = None
        last_detection_counts = (0,)

        def __init__(self) -> None:
            self.calls = 0

        def track_frames(
            self,
            frames,
            *,
            stream_indices=None,
            detector_frames=None,
            input_ready_callback=None,
            detections_ready_callback=None,
        ):
            self.calls += 1
            assert input_ready_callback is None
            assert detections_ready_callback is not None
            if self.calls == 1:
                self.last_detection_counts = (0,)
                detections_ready_callback([SimpleNamespace(boxes=[])])
                return [BatchedTrackResult(person_tracks=[], detector_imgsz=(384, 640))]
            self.last_detection_counts = (1,)
            detections_ready_callback([SimpleNamespace(boxes=[object()])])
            return [
                BatchedTrackResult(
                    person_tracks=[PersonTrack(9, (100, 100, 140, 180), .88)],
                    detector_imgsz=(384, 640),
                )
            ]

    class PoseRunner:
        backend_name = "yolo_pose_frame"
        forensic_trace_enabled = False
        last_timeline = None
        last_preprocess_worker_timelines = []

        def __init__(self) -> None:
            self.calls = 0

        def infer_frames(self, frames, *, model_input=None):
            self.calls += 1
            pose_started.set()
            empty = PoseFrameDetections(
                boxes=np.empty((0, 4), dtype=np.float32),
                confidences=np.empty((0,), dtype=np.float32),
                keypoints=np.empty((0, 17, 3), dtype=np.float32),
            )
            return ([empty], 0.0, 0.0, 0.0)

        def close(self) -> None:
            pass

    base = Base()
    runner = PoseRunner()
    tracker = PoseEnricher(base, pose_runner=runner)
    frame = np.zeros((384, 640, 3), dtype=np.uint8)
    try:
        first = tracker.track_frames([frame], stream_indices=[0], detector_frames=[frame])
        second = tracker.track_frames([frame], stream_indices=[0], detector_frames=[frame])
    finally:
        tracker.close()

    assert first[0].person_tracks == []
    assert [track.track_id for track in second[0].person_tracks] == [9]
    assert pose_started.is_set()
    assert runner.calls == 1
