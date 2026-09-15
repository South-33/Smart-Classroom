from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

from smartcampus.runtime.inference_batch import pop_pending_recognition_batch


MODULE_PATH = Path(__file__).parents[1] / "validation" / "run_production_replay.py"
SPEC = importlib.util.spec_from_file_location("production_replay", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
REPLAY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REPLAY)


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


def test_replay_exposes_guarded_918_mhz_turbo_profile() -> None:
    assert REPLAY._GPU_PROFILE_CLOCK_MHZ["balanced"] == 612
    assert REPLAY._GPU_PROFILE_CLOCK_MHZ["boosted"] == 816
    assert REPLAY._GPU_PROFILE_CLOCK_MHZ["turbo"] == 918
    assert REPLAY._GPU_PROFILE_CLOCK_MHZ["maxn-gpu"] == 1020
    assert REPLAY._GPU_PROFILE_RANGES_MHZ == {
        "adaptive": (816, 918),
        "adaptive-wmark": (816, 918),
        "adaptive-ondemand": (816, 918),
    }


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


def test_replay_passage_defaults_to_production_config_and_fails_closed() -> None:
    disabled = SimpleNamespace(passage=SimpleNamespace(enabled=False))
    enabled = SimpleNamespace(passage=SimpleNamespace(enabled=True))

    assert REPLAY._resolve_passage_enabled(None, disabled) is False
    assert REPLAY._resolve_passage_enabled(None, enabled) is True
    assert REPLAY._resolve_passage_enabled(False, enabled) is False

    import pytest

    with pytest.raises(RuntimeError, match="passage.enabled=false"):
        REPLAY._resolve_passage_enabled(True, disabled)
    assert REPLAY._resolve_passage_enabled(True, enabled) is True


def test_disabled_optional_perception_stacks_do_not_import_their_modules(monkeypatch) -> None:
    import builtins

    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name in {
            "smartcampus.passage.model",
            "smartcampus.passage.features",
            "smartcampus.person.personvit_tensorrt",
            "smartcampus.person.body_reid",
        }:
            raise AssertionError(f"disabled path imported {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    config = SimpleNamespace(
        passage=SimpleNamespace(enabled=False),
        body_reid=SimpleNamespace(enabled=False),
    )

    assert REPLAY._resolve_passage_enabled(None, config) is False
    assert REPLAY._new_body_reid_model(config) is None
    assert REPLAY._new_body_reid_queue(config, passage_enabled=False) is None
    assert REPLAY._new_passage_feature_stream(
        passage_enabled=False, successor_loaded=None
    ) is None
    assert REPLAY._load_passage_successor(None) is None


def test_pair_log_tracker_rows_preserve_sfsort_association_evidence() -> None:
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


def test_replay_passage_uses_shared_production_cycle(monkeypatch) -> None:
    received = {}

    class FakeEvent:
        def payload(self):
            return {"event_id": "shared-v32"}

    class FakeResult:
        elapsed_ms = 4.5
        personvit_ms = 1.25
        personvit_batch_size = 2
        personvit_eligible_count = 3
        emitted = (FakeEvent(),)

    def fake_service(runtime, personvit, streams, *, continuity=None):
        received["runtime"] = runtime
        received["personvit"] = personvit
        received["streams"] = streams
        received["continuity"] = continuity
        return FakeResult()

    monkeypatch.setattr(REPLAY, "_run_passage_cycle", fake_service)
    runtime = SimpleNamespace(reconciler=SimpleNamespace())
    personvit = object()
    continuity = object()
    frames = [SimpleNamespace(shape=(1080, 1920, 3)), SimpleNamespace(shape=(720, 1280, 3))]

    evidence, emitted, timing = REPLAY._service_replay_passage(
        runtime,
        personvit,
        snapshots_by_stream=[[], []],
        frames=frames,
        batch_timestamps_ms=[1000.0, 1100.0],
        continuity=continuity,
    )

    assert evidence == []
    assert emitted == [{"event_id": "shared-v32"}]
    assert timing == {
        "elapsed_ms": 4.5,
        "personvit_ms": 1.25,
        "personvit_batch_size": 2,
        "personvit_eligible_count": 3,
    }
    assert received["runtime"] is runtime
    assert received["personvit"] is personvit
    assert received["continuity"] is continuity
    streams = received["streams"]
    assert [(stream.slot_id, stream.camera_role) for stream in streams] == [
        ("A", "inside"),
        ("B", "outside"),
    ]
    assert [stream.frame for stream in streams] == frames
    assert [stream.captured_at for stream in streams] == [1.0, 1.1]


def test_replay_body_reid_queue_is_disabled_while_frozen_v32_owns_personvit() -> None:
    policy = SimpleNamespace(
        enabled=True,
        refresh_ms=500.0,
        max_request_age_ms=250.0,
        max_pending=16,
    )
    config = SimpleNamespace(body_reid=policy)

    assert REPLAY._new_body_reid_queue(config, passage_enabled=True) is None
    queue = REPLAY._new_body_reid_queue(config, passage_enabled=False)
    assert queue is not None
    assert queue.refresh_ms == 500.0
    assert queue.max_request_age_ms == 250.0
    assert queue.max_pending == 16


def test_replay_body_reid_service_publishes_and_marks_completed() -> None:
    request = SimpleNamespace(
        continuity_id="run:A:1",
        timestamp_ms=1234.0,
        crop=object(),
    )

    class FakeQueue:
        pending_count = 1

        def __init__(self) -> None:
            self.completed = []

        def pop_batch(self, *, now_ms, max_batch_size):
            assert now_ms == 1300.0
            assert max_batch_size == 2
            self.pending_count = 0
            return (request,)

        def mark_completed(self, value):
            self.completed.append(value)

    class FakeModel:
        def embed_crops(self, crops):
            assert crops == [request.crop]
            return [[0.1, 0.2]]

    class FakeContinuity:
        def __init__(self) -> None:
            self.recorded = []

        def record_body_embedding(self, continuity_id, *, timestamp_ms, embedding):
            self.recorded.append((continuity_id, timestamp_ms, embedding))
            return True

    queue = FakeQueue()
    continuity = FakeContinuity()
    result = REPLAY._service_replay_body_reid(
        queue,
        FakeModel(),
        continuity,
        now_ms=1300.0,
        max_batch_size=2,
    )

    assert result["batch_size"] == 1
    assert result["published"] == 1
    assert result["pending_before"] == 1
    assert result["pending_after"] == 0
    assert continuity.recorded == [("run:A:1", 1234.0, [0.1, 0.2])]
    assert queue.completed == [request]


def test_replay_body_reid_service_respects_higher_priority_work() -> None:
    queue = SimpleNamespace(pending_count=2)
    result = REPLAY._service_replay_body_reid(
        queue,
        object(),
        object(),
        now_ms=1300.0,
        max_batch_size=2,
        allow=False,
    )

    assert result == {
        "batch_size": 0,
        "elapsed_ms": 0.0,
        "pending_before": 2,
        "pending_after": 2,
        "published": 0,
        "skipped_for_higher_priority_work": True,
    }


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


def test_passage_score_counts_extra_confirmed_event_as_false_positive() -> None:
    ground_truth = {
        "events": [
            {
                "event_id": "entry-1",
                "direction": "entry",
                "start_seconds": 1.0,
                "end_seconds": 2.0,
            }
        ]
    }
    actual = [
        {"event_id": "good", "direction": "entry", "timestamp_ms": 1500.0},
        {"event_id": "duplicate", "direction": "entry", "timestamp_ms": 1750.0},
    ]

    score = REPLAY._score_passage_events(actual, ground_truth)

    assert score is not None
    assert score["matched_events"] == 1
    assert len(score["false_events"]) == 1
    assert score["precision"] == 0.5
    assert score["recall"] == 1.0


def test_fragmentation_diagnostic_flags_new_track_id_same_state_nearby() -> None:
    timeline = [
        {
            "slot_id": "A",
            "track_id": 10,
            "state": "approach_handoff",
            "timestamp_ms": 1000.0,
        },
        {
            "slot_id": "A",
            "track_id": 11,
            "state": "approach_handoff",
            "timestamp_ms": 1400.0,
        },
        {
            "slot_id": "B",
            "track_id": 4,
            "state": "approach_handoff",
            "timestamp_ms": 1500.0,
        },
    ]

    candidates = REPLAY._fragmentation_evidence_candidates(timeline)

    assert len(candidates) == 1
    assert candidates[0]["previous"]["track_id"] == 10
    assert candidates[0]["current"]["track_id"] == 11


def test_duration_normalized_follower_index_matches_legacy_passage_alignment() -> None:
    assert [
        REPLAY._duration_normalized_follower_index(index, 4, 6)
        for index in range(4)
    ] == [0, 2, 3, 5]
