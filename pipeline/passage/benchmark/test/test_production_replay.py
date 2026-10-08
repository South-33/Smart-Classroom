from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

from pipeline.production.inference_batch import pop_pending_recognition_batch


import pipeline.passage.benchmark.replay as REPLAY

MODULE_PATH = Path(REPLAY.__file__)


def test_replay_applies_production_thread_limits_before_model_imports() -> None:
    for variable in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        assert os.environ[variable] == "1"


def test_gc_trace_attributes_collection_time_without_changing_policy(monkeypatch) -> None:
    ticks = iter((10, 2_000_010))
    monkeypatch.setattr(REPLAY.time, "perf_counter_ns", lambda: next(ticks))
    trace = REPLAY._GcPauseTrace()
    trace.callback("start", {"generation": 2})
    trace.callback("stop", {"generation": 2})
    assert trace.elapsed_ns == 2_000_000
    markers = {
        "start": {"wall_ns": 0, "process_cpu_ns": 0, "thread_cpu_ns": 0, "gc_elapsed_ns": 0},
        "end": {"wall_ns": 3_000_000, "process_cpu_ns": 3_000_000, "thread_cpu_ns": 3_000_000, "gc_elapsed_ns": trace.elapsed_ns},
    }
    assert REPLAY._timeline_trace(markers)["segments"][0]["gc_pause_ms"] == 2.0




def test_runtime_metadata_hashes_the_canonical_production_modules() -> None:
    metadata = REPLAY._runtime_metadata(
        SimpleNamespace(config=MODULE_PATH),
        SimpleNamespace(model=SimpleNamespace(adaface_model_path=MODULE_PATH)),
        SimpleNamespace(backend_id="test-backend"),
    )

    assert metadata["production_adapter_source_sha256"] is not None
    assert metadata["shared_execution_module_sha256"] is not None


def test_production_replay_uses_the_exact_deployed_face_path() -> None:
    production_config = SimpleNamespace(
        recognition=SimpleNamespace(face_path_mode="pose")
    )

    assert REPLAY._resolve_face_path("production", production_config) == "pose"
    assert REPLAY._resolve_face_path("hybrid", production_config) == "hybrid"


def test_pose_free_replay_uses_production_tracker_base_without_weakening_production(
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_tracker(**kwargs):
        captured.update(kwargs)
        return "base-tracker"

    monkeypatch.setattr(REPLAY, "BatchedPersonTracker", fake_tracker)
    monkeypatch.setattr(
        REPLAY,
        "preferred_runtime_artifact",
        lambda model, engine: f"resolved:{model}:{engine}",
    )
    config = SimpleNamespace(
        model=SimpleNamespace(
            topdown_pose_model=None,
            yolo_model="detector.pt",
            yolo_engine_path="detector.engine",
            tracker=str(Path(__file__).resolve().parents[3] / "production/tracking/tracktrack.yaml"),
            person_confidence=0.18,
            yolo_task="detect",
            detector_max_side=640,
            detector_iou=0.78,
        )
    )

    tracker = REPLAY._create_replay_person_tracker(config, frame_rates=[15.0, 12.5])

    assert tracker == "base-tracker"
    assert captured["model_name"] == "resolved:detector.pt:detector.engine"
    assert captured["tracker_name"] == config.model.tracker
    assert captured["frame_rates"] == [15.0, 12.5]



def test_pair_log_tracker_rows_preserve_available_association_evidence() -> None:
    track = SimpleNamespace(
        track_id=17,
        bbox=(10, 20, 110, 220),
        confidence=0.876543,
        pose_direction="front",
        pose_keypoints=((1.0, 2.0, 0.9),),
        association_stage="high",
        association_cost=0.12,
        association_margin=0.31,
        association_reciprocal=True,
    )

    serialized = REPLAY._serialize_tracker_track(track)

    assert serialized == {
        "track_id": 17,
        "bbox": [10, 20, 110, 220],
        "confidence": 0.87654,
        "pose_direction": "front",
        "pose_keypoints": ((1.0, 2.0, 0.9),),
        "association_stage": "high",
        "association_cost": 0.12,
        "association_margin": 0.31,
        "association_reciprocal": True,
    }


def test_pair_log_raw_person_rows_preserve_pretracker_boxes_only() -> None:
    serialized = REPLAY._serialize_raw_person_detections(
        (
            (10.2, 20.4, 110.6, 220.8, 0.348876, 0.0),
            (1.0, 2.0, 3.0, 4.0, 0.91, 67.0),
        )
    )

    assert serialized == [
        {
            "bbox": [10, 20, 111, 221],
            "confidence": 0.34888,
            "class_id": 0,
        }
    ]


def test_timing_reservoir_is_bounded_and_reproducible() -> None:
    first = REPLAY._ReservoirSamples(8, seed=17)
    second = REPLAY._ReservoirSamples(8, seed=17)

    for value in range(10_000):
        first.append(float(value))
        second.append(float(value))

    assert first.seen == 10_000
    assert len(first) == 8
    assert first.values == second.values


def test_timing_reservoir_summary_uses_retained_samples() -> None:
    samples = REPLAY._ReservoirSamples(4, seed=3)
    for value in (1.0, 2.0, 3.0, 4.0, 5.0):
        samples.append(value)

    summary = REPLAY._summary(samples)

    assert summary["mean_ms"] is not None
    assert 1.0 <= summary["p50_ms"] <= 5.0
    assert 1.0 <= summary["p95_ms"] <= 5.0


def test_cpu_utilization_is_derived_from_counter_deltas() -> None:
    previous = {"cpu0": (100, 0, 100, 700, 100)}
    current = {"cpu0": (150, 0, 150, 750, 100)}

    assert REPLAY._cpu_utilization(previous, current) == {"cpu0": 66.67}


def test_telemetry_summary_keeps_unavailable_values_null() -> None:
    summary = REPLAY._telemetry_summary(
        [
            {
                "memory": {"memory_available_bytes": 2 * 1024**3, "process_rss_bytes": None},
                "thermal": {"gpu_temp_c": None, "cpu_temp_c": 50.0, "oc3_count": 7},
                "clocks": {"gpu_clock_hz": None, "emc_clock_hz": 1_600_000_000},
                "gpu_utilization_pct": None,
                "cpu": {
                    "utilization_pct_by_core": {"cpu0": 25.0},
                    "process_cpu_pct": None,
                },
            }
        ]
    )

    assert summary["memory_available_mib"]["p50"] == 2048.0
    assert summary["process_rss_mib"]["p50"] is None
    assert summary["gpu_utilization_pct"]["p50"] is None
    assert summary["cpu_utilization_pct_by_core"]["cpu0"]["p50"] == 25.0
    assert summary["oc3_start"] == 7
    assert summary["oc3_end"] == 7


def test_jetson_power_reader_converts_ina3221_voltage_and_current(tmp_path: Path) -> None:
    hwmon = tmp_path / "hwmon0"
    hwmon.mkdir()
    (hwmon / "name").write_text("ina3221\n", encoding="utf-8")
    (hwmon / "in1_label").write_text("VDD_IN\n", encoding="utf-8")
    (hwmon / "in1_input").write_text("5000\n", encoding="utf-8")
    (hwmon / "curr1_input").write_text("2000\n", encoding="utf-8")

    snapshot = REPLAY._read_jetson_power(tmp_path)

    assert snapshot["board_power_w"] == 10.0
    assert snapshot["rails"]["VDD_IN"] == {
        "voltage_mv": 5000,
        "current_ma": 2000,
        "power_w": 10.0,
    }


def test_timeline_trace_exposes_wall_and_cpu_share_per_stage() -> None:
    trace = REPLAY._timeline_trace(
        {
            "start": {
                "wall_ns": 1_000_000_000,
                "process_cpu_ns": 500_000_000,
                "thread_cpu_ns": 400_000_000,
                "native_thread_id": 77,
                "cpu_core": 2,
                "voluntary_context_switches": 10,
                "involuntary_context_switches": 5,
                "minor_faults": 100,
                "major_faults": 1,
            },
            "gpu_end": {
                "wall_ns": 1_010_000_000,
                "process_cpu_ns": 502_000_000,
                "thread_cpu_ns": 401_000_000,
                "native_thread_id": 77,
                "cpu_core": 4,
                "voluntary_context_switches": 12,
                "involuntary_context_switches": 6,
                "minor_faults": 103,
                "major_faults": 1,
            },
        }
    )

    assert trace is not None
    assert trace["segments"] == [
        {
            "from": "start",
            "to": "gpu_end",
            "wall_ms": 10.0,
            "process_cpu_ms": 2.0,
            "thread_cpu_ms": 1.0,
            "process_cpu_per_wall": 0.2,
            "thread_cpu_per_wall": 0.1,
            "native_thread_id": 77,
            "cpu_core_start": 2,
            "cpu_core_end": 4,
            "cpu_migrated": True,
            "voluntary_context_switches": 2,
            "involuntary_context_switches": 1,
            "minor_faults": 3,
            "major_faults": 0,
            "gc_pause_ms": None,
        }
    ]


def test_deferred_recognition_batch_selector_is_fair_and_bounded() -> None:
    class FakePipeline:
        def __init__(self, values: list[str]) -> None:
            self.values = list(values)

        def pop_pending_candidate(self) -> str | None:
            return None if not self.values else self.values.pop(0)

    pipelines = [FakePipeline(["A1", "A2"]), FakePipeline(["B1"])]

    first, next_start = pop_pending_recognition_batch(
        pipelines,
        batch_size=2,
        start_index=0,
    )
    second, final_start = pop_pending_recognition_batch(
        pipelines,
        batch_size=2,
        start_index=next_start,
    )

    assert first == [(0, "A1"), (1, "B1")]
    assert second == [(0, "A2")]
    assert next_start == 1
    assert final_start == 0


def test_duration_normalized_follower_index_matches_legacy_passage_alignment() -> None:
    assert [
        REPLAY._duration_normalized_follower_index(index, 4, 6)
        for index in range(4)
    ] == [0, 2, 3, 5]


def test_window_timing_preserves_source_cadence_and_camera_skew(tmp_path: Path) -> None:
    timing = tmp_path / "timing.jsonl"
    rows = [
        {
            "video_index": 8,
            "sample_index": 20,
            "pair_source_offset_ms": 102.0,
            "pair_skew_ms": 2.0,
            "cameras": {
                "A": {"source_offset_ms": 102.0},
                "B": {"source_offset_ms": 100.0},
            },
        },
        {
            "video_index": 9,
            "sample_index": 21,
            "pair_source_offset_ms": 170.5,
            "pair_skew_ms": 1.5,
            "cameras": {
                "A": {"source_offset_ms": 170.5},
                "B": {"source_offset_ms": 169.0},
            },
        },
    ]
    timing.write_text(
        "\n".join(REPLAY.json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )

    selected = REPLAY._load_source_timing_window(
        timing, first_video_index=8, last_video_index_inclusive=9
    )

    assert selected[8]["timestamps_ms"] == [2.0, 0.0]
    assert selected[9]["timestamps_ms"] == [70.5, 69.0]
    assert selected[9]["pair_skew_ms"] == 1.5


def test_window_timing_fails_closed_when_an_index_is_missing(tmp_path: Path) -> None:
    timing = tmp_path / "timing.jsonl"
    timing.write_text(
        REPLAY.json.dumps({
            "video_index": 8,
            "cameras": {
                "A": {"source_offset_ms": 10.0},
                "B": {"source_offset_ms": 9.0},
            },
        }) + "\n",
        encoding="utf-8",
    )

    try:
        REPLAY._load_source_timing_window(
            timing, first_video_index=8, last_video_index_inclusive=9
        )
    except ValueError as exc:
        assert "missing video indices: 9" in str(exc)
    else:
        raise AssertionError("Expected an incomplete timing window to fail closed")


def test_windowed_replay_cli_uses_exact_window_count(monkeypatch) -> None:
    monkeypatch.setattr(
        REPLAY.sys,
        "argv",
        [
            "replay.py",
            "a.mp4",
            "b.mp4",
            "--config",
            "config.json",
            "--registry",
            "registry.json",
            "--sample-fps",
            "0",
            "--warmup-pairs",
            "0",
            "--first-video-index",
            "330",
            "--last-video-index-inclusive",
            "539",
            "--timing-jsonl",
            "timing.jsonl",
        ],
    )

    args = REPLAY._arguments()

    assert args.first_video_index == 330
    assert args.last_video_index_inclusive == 539
    assert args.max_pairs == 210


def test_windowed_replay_cli_rejects_frame_sampling(monkeypatch) -> None:
    monkeypatch.setattr(
        REPLAY.sys,
        "argv",
        [
            "replay.py",
            "a.mp4",
            "b.mp4",
            "--config",
            "config.json",
            "--registry",
            "registry.json",
            "--warmup-pairs",
            "0",
            "--first-video-index",
            "8",
            "--last-video-index-inclusive",
            "27",
            "--timing-jsonl",
            "timing.jsonl",
        ],
    )

    try:
        REPLAY._arguments()
    except SystemExit as exc:
        assert exc.code != 0
    else:
        raise AssertionError("Expected sampled windowed replay to fail closed")


def test_seek_capture_requires_exact_requested_index() -> None:
    class Capture:
        def __init__(self, *, lands_at: int):
            self.position = 0
            self.lands_at = lands_at

        def set(self, prop, value):
            assert prop == REPLAY.cv2.CAP_PROP_POS_FRAMES
            self.position = self.lands_at
            return True

        def get(self, prop):
            assert prop == REPLAY.cv2.CAP_PROP_POS_FRAMES
            return self.position

    REPLAY._seek_capture_to_index(Capture(lands_at=330), 330)
    try:
        REPLAY._seek_capture_to_index(Capture(lands_at=329), 330)
    except RuntimeError as exc:
        assert "expected 330" in str(exc)
    else:
        raise AssertionError("Expected an inexact video seek to fail closed")
