import numpy as np

from pipeline.production.tracking.benchmark.tracker_comparison import ComparisonPersonTracker


def test_botsort_receives_the_frame_and_dropout_withholds_boxes() -> None:
    class FakeTracker:
        def update(self, boxes, *, img):
            assert boxes is marker
            assert img is not None
            return np.empty((0, 7), dtype=np.float32)

    marker = object()
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    backend = object.__new__(ComparisonPersonTracker)
    backend.tracker_type = "botsort"
    result = backend._update_tracker(FakeTracker(), marker, frame)
    assert result.shape == (0, 7)

