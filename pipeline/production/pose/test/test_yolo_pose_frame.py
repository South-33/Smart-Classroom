from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from pipeline.production.pose.yolo_pose_frame import (
    PoseFrameDetections,
    YoloPoseFrameRunner,
    decode_end2end_pose_rows,
    match_pose_to_tracks,
)


def test_pose_without_cuda_graphs_measures_cost_before_enrollment(monkeypatch):
    from itertools import count
    from pipeline.production.pose import yolo_pose_frame
    import ultralytics
    ticks = count(step=.001)
    monkeypatch.setattr(yolo_pose_frame,"time",SimpleNamespace(monotonic=lambda:next(ticks)))
    model = SimpleNamespace(predict=lambda *_,**__: [], predictor=SimpleNamespace(model=SimpleNamespace(end2end=False)))
    monkeypatch.setattr(ultralytics,"YOLO",lambda *_,**__: model)
    measured = set()
    def infer(self, frames, **_):
        measured.add(len(frames))
        return [],0,0,0
    monkeypatch.setattr(YoloPoseFrameRunner,"infer_frames",infer)
    runner = YoloPoseFrameRunner("unused",input_size=(640,384))
    assert measured == {1,2,3,4}
    assert all(cost > 0 for cost in runner.batch_seconds.values())


def test_mixed_pose_input_preserves_camera_b_and_uploads_only_the_new_image() -> None:
    runner = YoloPoseFrameRunner.__new__(YoloPoseFrameRunner)
    runner.enrollment_prepare_seconds = .001
    shared = torch.stack([torch.full((3, 2, 2), .1), torch.full((3, 2, 2), .7)])
    camera_b = shared[1].clone()
    enrollment = np.full((2, 2, 3), [25, 50, 100], dtype=np.uint8)
    mixed = runner.prepare_mixed_input(shared, [1], [enrollment])
    assert mixed.data_ptr() == shared.data_ptr()
    torch.testing.assert_close(mixed[0], camera_b)
    torch.testing.assert_close(mixed[1, :, 0, 0], torch.tensor([100, 50, 25]) / 255)


def test_mixed_pose_input_preserves_both_cameras_when_reordered() -> None:
    runner = YoloPoseFrameRunner.__new__(YoloPoseFrameRunner)
    runner.enrollment_prepare_seconds = .001
    shared = torch.stack([torch.full((3, 2, 2), .1), torch.full((3, 2, 2), .7)])
    mixed = runner.prepare_mixed_input(shared, [1, 0], [])
    assert mixed.data_ptr() == shared.data_ptr()
    torch.testing.assert_close(mixed[0], torch.full((3, 2, 2), .7))
    torch.testing.assert_close(mixed[1], torch.full((3, 2, 2), .1))


def test_mixed_pose_input_reorders_three_aliased_cameras_without_corruption() -> None:
    runner = YoloPoseFrameRunner.__new__(YoloPoseFrameRunner)
    runner.enrollment_prepare_seconds = .001
    for indices in ([2, 0, 1], [2, 1, 0], [0, 2, 1], [1, 2, 0]):
        shared = torch.stack([torch.full((3, 2, 2), float(i) / 3) for i in range(3)])
        expected = shared[indices].clone()
        result = runner.prepare_mixed_input(shared, indices, [])
        torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_mixed_pose_input_borrows_b2_buffer_for_a_single_camera_tensor() -> None:
    runner = YoloPoseFrameRunner.__new__(YoloPoseFrameRunner)
    runner.enrollment_prepare_seconds = .001
    target = torch.empty((2, 3, 2, 2))
    runner._cuda_graphs = SimpleNamespace(input_buffer=lambda shape, dtype: target)
    camera = torch.full((1, 3, 2, 2), .6)
    enrollment = np.full((2, 2, 3), 255, dtype=np.uint8)
    mixed = runner.prepare_mixed_input(camera, [0], [enrollment])
    assert mixed.data_ptr() == target.data_ptr()
    torch.testing.assert_close(mixed[0], camera[0])
    torch.testing.assert_close(mixed[1], torch.ones((3, 2, 2)))


def test_prelaunched_shared_pose_finishes_without_a_second_graph_launch() -> None:
    runner = YoloPoseFrameRunner.__new__(YoloPoseFrameRunner)
    backend = SimpleNamespace(end2end=True, fp16=False)
    runner.model = SimpleNamespace(predictor=SimpleNamespace(model=backend))
    prediction = torch.zeros((1, 2, 57), dtype=torch.float32)
    pending = object()
    calls = []

    class Graphs:
        def launch(self, model_input):
            calls.append(("launch", model_input.data_ptr()))
            return pending

        def finish(self, value):
            calls.append(("finish", value))
            return [prediction]

        def forward(self, _model_input):
            raise AssertionError("prelaunched pose must not launch a second graph")

    runner._cuda_graphs = Graphs()
    runner._pending_shared_inference = None
    runner._last_shared_inference_wall_ms = None
    model_input = torch.zeros((1, 3, 2, 2), dtype=torch.float32)

    assert runner.prelaunch_shared_tensor(model_input) is True
    result = runner._predict_shared_tensor(model_input)

    assert result is prediction
    assert calls[0] == ("launch", model_input.data_ptr())
    assert calls[1] == ("finish", pending)
    assert runner._pending_shared_inference is None
    assert runner._last_shared_inference_wall_ms is not None


def test_decode_end2end_pose_rows_filters_class_and_confidence() -> None:
    rows = np.zeros((4, 57), dtype=np.float32)
    rows[0, :6] = (10, 20, 110, 220, 0.8, 0)
    rows[0, 6:] = np.arange(51, dtype=np.float32)
    rows[1, :6] = (0, 0, 10, 10, 0.005, 0)
    rows[2, :6] = (0, 0, 10, 10, 0.9, 1)

    decoded = decode_end2end_pose_rows(rows)

    assert decoded.boxes.shape == (1, 4)
    np.testing.assert_allclose(decoded.confidences, [0.8])
    assert decoded.keypoints.shape == (1, 17, 3)


def test_match_pose_to_tracks_is_one_to_one_and_keeps_tracker_authority() -> None:
    points = np.zeros((2, 17, 3), dtype=np.float32)
    points[0, :, :] = (100.0, 100.0, 0.9)
    points[1, :, :] = (400.0, 100.0, 0.8)
    detections = PoseFrameDetections(
        boxes=np.asarray(
            [
                (80.0, 50.0, 220.0, 300.0),
                (360.0, 50.0, 500.0, 300.0),
            ],
            dtype=np.float32,
        ),
        confidences=np.asarray((0.9, 0.8), dtype=np.float32),
        keypoints=points,
    )
    tracks = {
        7: (240.0, 140.0, 660.0, 900.0),
        9: (1080.0, 140.0, 1500.0, 900.0),
    }

    matched = match_pose_to_tracks(
        detections,
        tracks,
        detector_shape=(384, 640),
        original_shape=(1080, 1920),
    )

    assert set(matched) == {7, 9}
    assert np.isclose(matched[7][0][2], 0.9)
    assert np.isclose(matched[9][0][2], 0.8)


def test_pose_candidate_cannot_create_a_track() -> None:
    detections = PoseFrameDetections(
        boxes=np.asarray([(10.0, 10.0, 100.0, 200.0)], dtype=np.float32),
        confidences=np.asarray((0.9,), dtype=np.float32),
        keypoints=np.zeros((1, 17, 3), dtype=np.float32),
    )

    assert match_pose_to_tracks(
        detections,
        {},
        detector_shape=(384, 640),
        original_shape=(1080, 1920),
    ) == {}


def test_ambiguous_pose_matches_keep_confidence_and_track_id_tie_order() -> None:
    points = np.zeros((2, 17, 3), dtype=np.float32)
    points[0, :, 0] = 10
    points[1, :, 0] = 20
    detections = PoseFrameDetections(
        boxes=np.asarray([(0, 0, 100, 200)] * 2, dtype=np.float32),
        confidences=np.asarray([.9, .8], dtype=np.float32),
        keypoints=points,
    )
    matched = match_pose_to_tracks(
        detections, {7: (0, 0, 100, 200), 9: (0, 0, 100, 200)},
        detector_shape=(200, 100), original_shape=(200, 100),
    )
    assert matched[9][0][0] == 10
    assert matched[7][0][0] == 20
    detections.boxes[:] = 0
    assert match_pose_to_tracks(
        detections, {7: (0, 0, 0, 0)},
        detector_shape=(200, 100), original_shape=(200, 100),
    ) == {}
