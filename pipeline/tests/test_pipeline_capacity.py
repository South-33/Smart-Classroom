from __future__ import annotations

import json
from argparse import Namespace
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import pipeline.validation.measure_pipeline_capacity as pipeline_capacity
from pipeline.validation.measure_pipeline_capacity import (
    _distribute_boxes,
    _grid_boxes,
    adaface_chunk_plan,
    _benchmark_detector,
    _detector_engine_batch_range,
    _plan,
    compose_cost,
    parse_counts,
)


def _point(key: str, value: int, cost: float) -> dict[str, object]:
    summary = {
        "count": 10,
        "p50_ms": cost,
        "p95_ms": cost,
        "p99_ms": cost,
        "mean_ms": cost,
        "min_ms": cost,
        "max_ms": cost,
    }
    return {key: value, "metrics": {"wall_ms": summary}}


def test_parse_counts_supports_lists_and_inclusive_ranges() -> None:
    assert parse_counts("0,1,4,8") == (0, 1, 4, 8)
    assert parse_counts("0:4") == (0, 1, 2, 3, 4)
    assert parse_counts("0:8:2") == (0, 2, 4, 6, 8)
    assert parse_counts("4,2,2,0") == (0, 2, 4)
    assert parse_counts("0 1 2 4") == (0, 1, 2, 4)


def test_parse_counts_rejects_invalid_ranges() -> None:
    with pytest.raises(ValueError):
        parse_counts("0:8:0")
    with pytest.raises(ValueError):
        parse_counts("0:8:-1")
    with pytest.raises(ValueError):
        parse_counts("-1,0")


def test_hard_limit_scenario_preset_matches_rare_overload(monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["measure_pipeline_capacity.py", "scenario", "--preset", "hard-limit"],
    )

    args = pipeline_capacity._arguments()

    assert args.people == 30
    assert args.pose_counts == "12"
    assert args.face_candidates == 6
    assert args.adaface_faces == 6
    assert args.anti_spoof_faces == 0
    assert args.anti_spoof_batch_sizes == "1,2,3,4"
    assert args.gpu_profile == "turbo"
    assert args.cpu_max_khz == 1_497_600


def test_camera_preparation_benchmark_rejects_changed_pixels(monkeypatch) -> None:
    frame = np.random.default_rng(3).integers(0, 256, (65, 97, 3), dtype=np.uint8)
    points = pipeline_capacity._benchmark_camera_prepare([frame, frame], 64, 0, 2)
    assert len(points) == 6
    assert all(point["pixel_parity"] for point in points)
    assert all(point["metrics"]["wall_ms"]["count"] == 2 for point in points)
    monkeypatch.setattr(pipeline_capacity, "prepare_detector_frame", lambda *_: np.zeros((1, 1, 3)))
    with pytest.raises(RuntimeError, match="differs from reference pixels"):
        pipeline_capacity._benchmark_camera_prepare([frame], 64, 0, 1)


def test_stress_pose_reuses_detector_storage_after_synthetic_tracking(monkeypatch) -> None:
    tensor = np.ones((2, 3, 32, 32), dtype=np.float32)

    class Base:
        last_prepared_model_input = None

        def __init__(self, **_kwargs):
            pass

        def predict_prepared_frames(self, _frames):
            self.last_prepared_model_input = tensor

        def track_frames(self, *_args, **_kwargs):
            self.last_prepared_model_input = None

        def reset(self):
            self.last_prepared_model_input = None

    class Pose:
        backend_name = "yolo_pose_frame"

        def infer_frames(self, _frames, *, model_input):
            assert model_input is not None
            assert np.shares_memory(model_input, tensor)

        def close(self):
            pass

    monkeypatch.setattr(pipeline_capacity, "ComparisonPersonTracker", Base)
    monkeypatch.setattr(pipeline_capacity, "_build_pose_runner", lambda _config: Pose())
    monkeypatch.setattr(sys, "argv", [
        "capacity", "scenario", "--people", "2", "--pose-counts", "2",
        "--face-candidates", "0", "--adaface-faces", "0", "--iterations", "2", "--warmup", "1",
    ])
    result = pipeline_capacity._scenario(pipeline_capacity._arguments())
    counts = result["points"][0]["pose_input_calls"]
    assert counts["shared_detector_tensor"] > 0
    assert counts["fallback"] == 0


def test_anti_spoof_benchmark_uses_requested_supported_batch_sizes() -> None:
    class Runner:
        max_batch_size = 6
        runtime_name = "fake"

        @staticmethod
        def predict_batch(crops):
            return [None] * len(crops)

    points = pipeline_capacity._benchmark_anti_spoof(
        Runner(),
        "tensorrt",
        (1, 2, 3, 4, 6, 8, 12),
        warmup=0,
        iterations=1,
    )

    assert [point["faces"] for point in points] == [1, 2, 3, 4, 6]


def test_synthetic_box_distribution_preserves_total_and_balances_streams() -> None:
    records = _distribute_boxes(9, 2, 1920, 1080)

    assert [len(stream) for stream in records] == [5, 4]
    assert sum(len(stream) for stream in records) == 9
    assert all(len(record) == 6 for stream in records for record in stream)


def test_grid_boxes_stay_inside_frame() -> None:
    boxes = _grid_boxes(36, 1920, 1080)

    assert len(boxes) == 36
    assert all(0 <= x1 < x2 <= 1920 for x1, _y1, x2, _y2 in boxes)
    assert all(0 <= y1 < y2 <= 1080 for _x1, y1, _x2, y2 in boxes)


def test_detector_engine_batch_range_reads_active_tensorrt_profile() -> None:
    class Engine:
        num_io_tensors = 1

        @staticmethod
        def get_tensor_name(_index: int) -> str:
            return "images"

        @staticmethod
        def get_tensor_profile_shape(_name: str, _profile: int):
            return (1, 3, 32, 32), (2, 3, 640, 640), (2, 3, 1600, 1600)

    base = type(
        "Base",
        (),
        {
            "model": type(
                "Model",
                (),
                {
                    "predictor": type(
                        "Predictor",
                        (),
                        {
                            "model": type(
                                "AutoBackend",
                                (),
                                {"backend": type("Backend", (), {"model": Engine()})()},
                            )()
                        },
                    )()
                },
            )()
        },
    )()

    assert _detector_engine_batch_range(base) == (1, 2)


def test_detector_benchmark_uses_production_prepared_frame_seam(monkeypatch) -> None:
    prepared = np.full((2, 3, 3), 7, dtype=np.uint8)
    monkeypatch.setattr(
        pipeline_capacity,
        "prepare_detector_frame",
        lambda _frame, _max_side: prepared.copy(),
    )

    calls: list[list[np.ndarray]] = []

    def predict_prepared_frames(frames):
        calls.append(list(frames))
        return []

    base = SimpleNamespace(
        detector_max_side=640,
        model=SimpleNamespace(predictor=None),
        predict_prepared_frames=predict_prepared_frames,
        last_predict_breakdown_ms={
            "preprocess": 1.0,
            "inference": 2.0,
            "postprocess": 0.5,
        },
    )
    frames = [np.zeros((4, 6, 3), dtype=np.uint8) for _ in range(2)]

    result = _benchmark_detector(base, frames, (2,), warmup=0, iterations=1)

    assert result[0]["supported"] is True
    assert len(calls) == 1
    assert all(np.array_equal(frame, prepared) for frame in calls[0])
    assert result[0]["metrics"]["yolo_preprocess_ms"]["p50_ms"] == 1.0
    assert result[0]["metrics"]["yolo_inference_ms"]["p50_ms"] == 2.0
    assert result[0]["metrics"]["yolo_postprocess_ms"]["p50_ms"] == 0.5


def test_adaface_chunk_plan_matches_production_max_batch_chunking() -> None:
    assert adaface_chunk_plan(0, 4) == ()
    assert adaface_chunk_plan(1, 4) == (1,)
    assert adaface_chunk_plan(4, 4) == (4,)
    assert adaface_chunk_plan(5, 4) == (4, 1)
    assert adaface_chunk_plan(6, 4) == (4, 2)
    assert adaface_chunk_plan(9, 4) == (4, 4, 1)


def test_compose_cost_builds_serial_budget_from_measured_curves() -> None:
    report = {
        "stages": {
            "detector": [_point("batch_size", 2, 7.0)],
            "tracker": [_point("people", 4, 2.0)],
            "pose": [_point("people", 4, 10.0)],
            "face": [_point("people", 4, 3.0)],
            "adaface": [_point("faces", 2, 13.0)],
            "match": [_point("identities", 8, 0.1)],
        }
    }

    pieces = compose_cost(
        report,
        detector_batch=2,
        people=4,
        pose_people=4,
        face_candidates=4,
        adaface_faces=2,
        identities=8,
        include_detector=True,
        percentile="p95_ms",
    )

    assert pieces == {
        "detector": 7.0,
        "tracker": 2.0,
        "pose": 10.0,
        "face_harvest": 3.0,
        "adaface": 13.0,
        "identity_match": 0.2,
        "estimated_total": 35.2,
    }


def test_plan_uses_sparse_measured_adaface_counts(tmp_path) -> None:
    report = {
        "stages": {
            "detector": [_point("batch_size", 2, 5.0)],
            "tracker": [_point("people", 4, 1.0)],
            "pose": [_point("people", 4, 2.0)],
            "face": [_point("people", 4, 3.0)],
            "adaface": [
                _point("faces", 0, 0.0),
                _point("faces", 1, 4.0),
                _point("faces", 2, 4.2),
                _point("faces", 4, 7.0),
            ],
            "match": [_point("identities", 8, 0.1)],
        }
    }
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    args = Namespace(
        report=report_path,
        budget_ms=20.0,
        percentile="p95_ms",
        detector_batch=2,
        include_detector=True,
        people=4,
        pose_people=4,
        face_candidates=4,
        identities=8,
        max_adaface_faces=4,
    )

    result = _plan(args)

    assert [item["adaface_faces"] for item in result["candidates"]] == [0, 1, 2, 4]
    assert result["largest_measured_adaface_count_within_budget"] == 4


def test_compose_cost_can_model_detector_skip_tick() -> None:
    report = {
        "stages": {
            "tracker": [_point("people", 0, 0.2)],
            "pose": [_point("people", 0, 0.0)],
            "face": [_point("people", 0, 0.0)],
            "adaface": [],
            "match": [_point("identities", 8, 0.1)],
        }
    }

    pieces = compose_cost(
        report,
        detector_batch=2,
        people=0,
        pose_people=0,
        face_candidates=0,
        adaface_faces=0,
        identities=8,
        include_detector=False,
        percentile="p95_ms",
    )

    assert pieces["estimated_total"] == pytest.approx(0.2)
