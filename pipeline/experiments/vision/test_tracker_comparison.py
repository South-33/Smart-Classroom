from types import SimpleNamespace

import numpy as np

from pipeline.experiments.vision.tracker_comparison import ComparisonPersonTracker


def test_stateless_fasttrack_skips_detections_that_cannot_start_a_track() -> None:
    class NumericBoxes:
        def __init__(self) -> None:
            self.data = np.asarray(
                [[1.0, 2.0, 20.0, 30.0, 0.20, 0.0]],
                dtype=np.float32,
            )

        def __len__(self):
            return 1

        def cpu(self):
            return self

        def numpy(self):
            return self

    class FakeModel:
        def predict(self, _frames, **_kwargs):
            return [
                SimpleNamespace(
                    boxes=NumericBoxes(),
                    keypoints=None,
                    names={0: "person"},
                    speed={},
                )
            ]

    class EmptyFastTracker:
        tracked_stracks = []
        lost_stracks = []
        frame_id = 7
        args = SimpleNamespace(new_track_thresh=0.30)

        def update(self, _boxes, *, img):
            raise AssertionError("sub-threshold stateless update should be skipped")

    tracker = EmptyFastTracker()
    backend = object.__new__(ComparisonPersonTracker)
    backend.task = "detect"
    backend.tracker_type = "fasttrack"
    backend.model = FakeModel()
    backend.trackers = [tracker]
    backend.confidence = 0.18
    backend.detector_max_side = None
    backend.detector_iou = None
    backend.last_predict_ms = 0.0
    backend.last_predict_breakdown_ms = {}
    backend.last_pose_decode_ms = 0.0
    backend.last_tracking_ms = 0.0
    backend.last_tracking_ms_by_stream = ()
    backend.last_detection_counts = ()
    backend.last_tracker_state_counts = ()

    results = backend.track_frames([np.zeros((32, 32, 3), dtype=np.uint8)])

    assert results[0].person_tracks == []
    assert tracker.frame_id == 8
    assert backend.last_detection_counts == (1,)
    assert backend.last_tracking_ms_by_stream[0] >= 0.0

    tracker.tracked_stracks = [SimpleNamespace(track_id=1, is_activated=True)]
    updates: list[object] = []
    tracker.update = lambda boxes, *, img: updates.append(boxes) or np.empty(  # type: ignore[method-assign]
        (0, 7), dtype=np.float32
    )

    backend.track_frames([np.zeros((32, 32, 3), dtype=np.uint8)])

    assert len(updates) == 1



def test_fasttrack_does_not_receive_image_pixels() -> None:
    class OneBox:
        def __len__(self):
            return 1

        def cpu(self):
            return self

        def numpy(self):
            return self

    class FakeModel:
        def predict(self, _frames, **_kwargs):
            return [
                SimpleNamespace(
                    boxes=OneBox(),
                    keypoints=None,
                    names={0: "person"},
                    speed={"preprocess": 1.0, "inference": 2.0, "postprocess": 3.0},
                )
            ]

    class FakeTracker:
        tracked_stracks = [SimpleNamespace(track_id=1, is_activated=True)]
        lost_stracks = []

        def update(self, _boxes, *, img):
            assert img is None
            return np.empty((0, 7), dtype=np.float32)

    backend = object.__new__(ComparisonPersonTracker)
    backend.task = "detect"
    backend.tracker_type = "fasttrack"
    backend.model = FakeModel()
    backend.trackers = [FakeTracker()]
    backend.confidence = 0.25
    backend.detector_max_side = None
    backend.detector_iou = None
    backend.last_predict_ms = 0.0
    backend.last_predict_breakdown_ms = {}
    backend.last_pose_decode_ms = 0.0
    backend.last_tracking_ms = 0.0
    backend.last_tracking_ms_by_stream = ()
    backend.last_detection_counts = ()
    backend.last_tracker_state_counts = ()

    backend.track_frames([np.zeros((32, 32, 3), dtype=np.uint8)])



def test_botsort_receives_the_frame_and_dropout_withholds_boxes() -> None:
    class OneBox:
        def __len__(self):
            return 1

        def __getitem__(self, _item):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self

    class FakeModel:
        def predict(self, _frames, **_kwargs):
            return [
                SimpleNamespace(
                    boxes=OneBox(),
                    keypoints=None,
                    names={0: "person"},
                    speed={"preprocess": 1.0, "inference": 2.0, "postprocess": 3.0},
                )
            ]

    class FakeTracker:
        tracked_stracks = [SimpleNamespace(track_id=1, is_activated=True)]
        lost_stracks = []

        def update(self, boxes, *, img):
            assert isinstance(boxes, OneBox)
            assert img is not None
            return np.empty((0, 7), dtype=np.float32)

    backend = object.__new__(ComparisonPersonTracker)
    backend.task = "detect"
    backend.tracker_type = "botsort"
    backend.model = FakeModel()
    backend.trackers = [FakeTracker()]
    backend.confidence = 0.25
    backend.detector_max_side = None
    backend.detector_iou = None
    backend.last_predict_ms = 0.0
    backend.last_predict_breakdown_ms = {}
    backend.last_pose_decode_ms = 0.0
    backend.last_tracking_ms = 0.0
    backend.last_tracking_ms_by_stream = ()
    backend.last_detection_counts = ()
    backend.last_tracker_state_counts = ()

    results = backend.track_frames(
        [np.zeros((32, 32, 3), dtype=np.uint8)],
        suppress_detections=True,
    )

    assert results[0].person_tracks == []
    assert backend.last_detection_counts == (0,)

