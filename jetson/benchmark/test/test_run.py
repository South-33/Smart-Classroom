"""Keep benchmark claims honest and protect pilot restoration."""

import gzip
import json
import math
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from jetson.benchmark import run as benchmark
from jetson.benchmark.report import (
    compare_runs,
    counted_throughput,
    enrollment_work_summary,
    process_cpu_summary,
    service_cgroup_summary,
    stage_interval_stats_by_exposure_metering_source,
    stage_interval_stats_by_slot,
    report_run,
    recording_mode_coverage,
    resource_rows,
    summarize,
)
from pipeline.runtime.config import PRODUCTION_CONFIG_PATH, load_production_config
from pipeline.pose.yolo_pose_frame import decode_end2end_pose_rows
from pipeline.recognition.pose_face_crop import PoseEnrollmentDetector, PoseFaceCalibration


def test_source_provenance_tracks_active_launcher_without_inactive_trials(tmp_path, monkeypatch):
    from pipeline.runtime.runtime_provenance import build_source_manifest

    sources = [
        "pipeline/runtime/engine.py", "jetson/benchmark/run.py", "jetson/deploy/soak.py",
        "ui/dashboard/server/server.py", "ui/dashboard/terminal/app.py",
        "pipeline/runtime/experiment/active/run.py", "pipeline/runtime/config.json",
    ]
    inactive = [
        "jetson/benchmark/experiment/old/run.py", "jetson/benchmark/output/generated.py",
        "pipeline/runtime/experiment/other/run.py",
    ]
    for relative in sources + inactive:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("before")
    launcher = tmp_path / "pipeline/runtime/experiment/active/run.py"
    config = tmp_path / "pipeline/runtime/config.json"
    monkeypatch.setattr(sys, "argv", [str(launcher), "run"])

    def manifest():
        return build_source_manifest(
            source_root=tmp_path / "pipeline", repo_root=tmp_path,
            extra_files=benchmark.benchmark_source_files(tmp_path, config),
        )

    first = manifest()
    assert first["complete"]
    assert {row["path"] for row in first["files"]} == set(sources)
    for relative in inactive:
        (tmp_path / relative).write_text("changed inactive source")
    assert manifest()["digest_sha256"] == first["digest_sha256"]
    launcher.write_text("changed active launcher")
    assert manifest()["digest_sha256"] != first["digest_sha256"]
    launcher.unlink()
    assert not manifest()["complete"]
    assert "pipeline/runtime/experiment/active/run.py" in manifest()["missing"]


def test_source_provenance_keeps_unreadable_extra_owner_explicit(tmp_path, monkeypatch):
    from pipeline.runtime.runtime_provenance import build_source_manifest

    package = tmp_path / "pipeline"
    package.mkdir()
    source = package / "engine.py"
    source.write_text("before")
    monkeypatch.setattr(sys, "argv", ["-c"])
    manifest = build_source_manifest(
        source_root=package, repo_root=tmp_path,
        extra_files=benchmark.benchmark_source_files(tmp_path, source),
    )
    assert not manifest["complete"]
    assert "ui/dashboard/terminal" in manifest["missing"]


SCENARIO = Path(benchmark.__file__).with_name("scenarios.json")


def test_full_gc_trace_preserves_collecting_thread_and_avoids_observer_locks(tmp_path):
    import gc

    before = list(gc.callbacks)
    trace = benchmark.Trace(tmp_path)
    trace.observe_gc(SimpleNamespace(phase=lambda: {"name": "busy"}))
    callback = trace._gc_callback
    thread_id = []

    def collect():
        thread_id.append(threading.get_native_id())
        # A GC callback can interrupt either of these non-reentrant locks.
        with trace.count_lock, trace.events.mutex:
            callback("start", {"generation": 0})
            callback("stop", {"generation": 0})
            callback("start", {"generation": 2})
            callback("stop", {"generation": 2, "collected": 7, "uncollectable": 0})

    worker = threading.Thread(target=collect, name="gc-origin", daemon=True)
    try:
        worker.start()
        worker.join(timeout=2)
        assert not worker.is_alive()
    finally:
        trace.close()
    assert gc.callbacks == before
    events = [json.loads(line) for line in (tmp_path / "stages.jsonl").read_text().splitlines()]
    assert len(events) == 1
    event = events[0]
    assert (event["stage"], event["phase"], event["collected"]) == ("python_gc", "busy", 7)
    assert event["tid"] == thread_id[0] and event["thread_name"] == "gc-origin"
    assert any(site["function"] == "collect" and Path(site["file"]).name == Path(__file__).name
               for site in event["trigger_stack"])
    assert event["end"]["wall_ns"] >= event["start"]["wall_ns"]
    assert event["work_id"] == f"{os.getpid()}:{thread_id[0]}:{event['start']['wall_ns']}"
    assert trace.snapshot()["python_gc"] == 1


@pytest.mark.parametrize("saved_result,report_fails", [(True, False), (True, True), (False, False)])
def test_stopped_compute_run_reports_saved_evidence_without_masking_failure(tmp_path, monkeypatch, saved_result, report_fails):
    from jetson.benchmark import __main__ as cli
    from jetson.benchmark import report

    root = tmp_path / "stopped-run"
    observed = []
    monkeypatch.setattr(sys, "argv", ["benchmark", "run", "--scenario", str(SCENARIO), "--output", str(root)])
    monkeypatch.setattr(os, "setsid", lambda: None, raising=False)
    monkeypatch.setattr(os, "getpgrp", os.getpid, raising=False)
    def stop(*_args, **_kwargs):
        root.mkdir()
        if saved_result:
            (root / "result.json").write_text('{}')
        raise RuntimeError("hardware protection stopped the run")
    def build_report(path):
        observed.append(path)
        if report_fails:
            raise OSError("report storage unavailable")
        return {"workload_complete": False}
    monkeypatch.setattr(benchmark, "run", stop)
    monkeypatch.setattr(report, "report_run", build_report)
    printed = []
    monkeypatch.setattr(cli, "show_brief", printed.append)

    with pytest.raises(RuntimeError, match="hardware protection stopped the run"):
        cli.main()
    assert observed == ([root] if saved_result else [])
    assert printed == ([{"workload_complete": False}] if saved_result and not report_fails else [])


def test_stage_interval_stats_by_slot_splits_existing_trace_rows() -> None:
    events = [
        {
            "slot_id": "A",
            "start": {"wall_ns": 1_000_000, "thread_cpu_ns": 100_000},
            "end": {"wall_ns": 4_000_000, "thread_cpu_ns": 2_100_000},
        },
        {
            "slot_id": "B",
            "start": {"wall_ns": 10_000_000, "thread_cpu_ns": 5_000_000},
            "end": {"wall_ns": 11_000_000, "thread_cpu_ns": 5_500_000},
        },
        {
            "slot_id": "A",
            "start": {"wall_ns": 20_000_000, "thread_cpu_ns": 8_000_000},
            "end": {"wall_ns": 25_000_000, "thread_cpu_ns": 11_000_000},
        },
        {
            "start": {"wall_ns": 30_000_000, "thread_cpu_ns": 12_000_000},
            "end": {"wall_ns": 31_000_000, "thread_cpu_ns": 12_500_000},
        },
    ]

    summary = stage_interval_stats_by_slot(events)

    assert set(summary) == {"A", "B"}
    assert summary["A"]["interval_samples"] == 2
    assert summary["A"]["wall_ms"]["mean"] == pytest.approx(4.0)
    assert summary["A"]["thread_cpu_ms"]["mean"] == pytest.approx(2.5)
    assert summary["A"]["off_cpu_ms"]["mean"] == pytest.approx(1.5)
    assert summary["B"]["interval_samples"] == 1
    assert summary["B"]["wall_ms"]["mean"] == pytest.approx(1.0)
    assert summary["B"]["thread_cpu_ms"]["mean"] == pytest.approx(0.5)


def test_stage_interval_stats_by_exposure_metering_source_splits_existing_trace_rows() -> None:
    events = [
        {
            "slot_id": "A",
            "exposure_metering_source": "scene",
            "exposure_control_source": "scene",
            "exposure_roi_count": 0,
            "exposure_close_face_count": 0,
            "start": {"wall_ns": 1_000_000, "thread_cpu_ns": 100_000},
            "end": {"wall_ns": 4_000_000, "thread_cpu_ns": 2_100_000},
        },
        {
            "slot_id": "A",
            "exposure_metering_source": "face",
            "exposure_control_source": "scene",
            "exposure_roi_count": 6,
            "exposure_close_face_count": 1,
            "start": {"wall_ns": 10_000_000, "thread_cpu_ns": 5_000_000},
            "end": {"wall_ns": 18_000_000, "thread_cpu_ns": 11_000_000},
        },
        {
            "slot_id": "B",
            "exposure_metering_source": "subject_hold",
            "exposure_control_source": "subject_hold",
            "exposure_roi_count": 0,
            "exposure_close_face_count": 0,
            "start": {"wall_ns": 20_000_000, "thread_cpu_ns": 8_000_000},
            "end": {"wall_ns": 20_100_000, "thread_cpu_ns": 8_050_000},
        },
    ]

    summary = stage_interval_stats_by_exposure_metering_source(events)

    assert summary["A"]["scene"]["wall_ms"]["mean"] == pytest.approx(3.0)
    assert summary["A"]["face"]["thread_cpu_ms"]["mean"] == pytest.approx(6.0)
    assert summary["A"]["face"]["roi_count"]["mean"] == pytest.approx(6.0)
    assert summary["A"]["face"]["close_face_count"]["mean"] == pytest.approx(1.0)
    assert summary["A"]["face"]["control_sources"] == {"scene": 1}
    assert summary["B"]["subject_hold"]["interval_samples"] == 1


def test_enrollment_work_summary_exposes_reduced_fixed_phase_work() -> None:
    events = [
        {
            "count": 8,
            "requested": 8,
            "completed_embeddings": 8,
            "finished_phase": "busy",
            "timed_out": False,
            "interrupted": False,
        },
        {
            "count": 0,
            "requested": 8,
            "completed_embeddings": 3,
            "finished_phase": "busy",
            "timed_out": True,
            "interrupted": False,
        },
        {
            "count": 8,
            "requested": 8,
            "completed_embeddings": 8,
            "finished_phase": "overload",
            "timed_out": False,
            "interrupted": False,
        },
    ]

    assert enrollment_work_summary(events, "busy") == {
        "requests_started": 3,
        "requested_images": 24,
        "requests_succeeded": 2,
        "successful_images": 16,
        "requests_succeeded_in_phase": 1,
        "completed_embeddings": 19,
        "timed_out_requests": 1,
        "interrupted_requests": 0,
    }


def test_enrollment_request_schedule_is_fixed_and_short_runs_keep_nominal_cadence() -> None:
    definition = json.loads(SCENARIO.read_text())

    schedule = benchmark.enrollment_request_schedule(definition)
    assert len(schedule) == 21
    assert sum(item["images"] for item in schedule) == 176
    assert {
        name: sum(item["phase"] == name for item in schedule)
        for name in ("enrollment_only", "enrollment", "busy", "overload")
    } == {
        "enrollment_only": 13,
        "enrollment": 3,
        "busy": 3,
        "overload": 2,
    }

    short = json.loads(json.dumps(definition))
    short["phase_seconds"] = 8
    short_schedule = benchmark.enrollment_request_schedule(short)
    assert {
        name: sum(item["phase"] == name for item in short_schedule)
        for name in ("enrollment_only", "enrollment", "busy", "overload")
    } == {
        "enrollment_only": 4,
        "enrollment": 1,
        "busy": 1,
        "overload": 1,
    }
    assert sum(item["images"] for item in short_schedule) == 60


def test_recorder_io_probe_times_pipe_writes_and_fsync_and_restores(monkeypatch, tmp_path):
    from pipeline.recording import ipc as recording_ipc
    from pipeline.recording import recorder as recording_recorder
    from pipeline.recording import writer as recording_writer

    calls = []

    def fake_write(video_writer, frame):
        calls.append(("write", video_writer.path, frame.nbytes))

    def fake_fsync(fd):
        calls.append(("fsync", fd))

    def fake_read(_reader, *args, **kwargs):
        calls.append(("read", args, kwargs))
        return SimpleNamespace(frame=np.zeros((2, 3, 3), dtype=np.uint8))

    def fake_track_metadata(_recorder, status):
        calls.append(("tracks", status))
        return {"A": {"tracks": []}}

    def fake_submit(_recorder, camera_a, camera_b, *, tracks=None):
        calls.append(("submit", camera_a, camera_b, tracks))
        return True

    def fake_observe(_summary, sample_index, tracks, **kwargs):
        calls.append(("observe", sample_index, tracks, kwargs))

    monkeypatch.setattr(recording_writer.FragmentedVideoWriter, "write", fake_write)
    monkeypatch.setattr(recording_ipc.RecordingStreamReader, "read", fake_read)
    monkeypatch.setattr(recording_recorder.AutomaticRecorder, "_track_metadata", fake_track_metadata)
    monkeypatch.setattr(recording_writer.DualPreviewRecorder, "submit", fake_submit)
    monkeypatch.setattr(recording_writer.RecordingReviewSummary, "observe", fake_observe)
    monkeypatch.setattr(benchmark.os, "fsync", fake_fsync)
    expected_write = recording_writer.FragmentedVideoWriter.write
    expected_read = recording_ipc.RecordingStreamReader.read
    expected_track_metadata = recording_recorder.AutomaticRecorder._track_metadata
    expected_submit = recording_writer.DualPreviewRecorder.submit
    expected_observe = recording_writer.RecordingReviewSummary.observe
    expected_fsync = benchmark.os.fsync
    video_writer = SimpleNamespace(path=tmp_path / "camera_a.mp4")
    frame = np.zeros((2, 3, 3), dtype=np.uint8)
    camera = SimpleNamespace(frame=frame)

    with benchmark.recorder_io_probe(tmp_path):
        recording_writer.FragmentedVideoWriter.write(video_writer, frame)
        recording_ipc.RecordingStreamReader.read(SimpleNamespace(), after_sequence=1)
        recording_recorder.AutomaticRecorder._track_metadata(SimpleNamespace(), {"ok": True})
        recording_writer.DualPreviewRecorder.submit(
            SimpleNamespace(), camera, camera, tracks={"A": {"tracks": []}}
        )
        recording_writer.RecordingReviewSummary.observe(
            SimpleNamespace(), 3, {"A": {"tracks": []}}, at_seconds=0.2
        )
        benchmark.os.fsync(123)

    assert calls[0] == ("write", video_writer.path, frame.nbytes)
    assert calls[1][0] == "read"
    assert calls[2] == ("tracks", {"ok": True})
    assert calls[3][0] == "submit"
    assert calls[4][0] == "observe"
    assert calls[5] == ("fsync", 123)
    assert recording_writer.FragmentedVideoWriter.write is expected_write
    assert recording_ipc.RecordingStreamReader.read is expected_read
    assert recording_recorder.AutomaticRecorder._track_metadata is expected_track_metadata
    assert recording_writer.DualPreviewRecorder.submit is expected_submit
    assert recording_writer.RecordingReviewSummary.observe is expected_observe
    assert benchmark.os.fsync is expected_fsync
    payload = json.loads((tmp_path / "recorder-io.json").read_text())
    assert payload["schema_version"] == 3
    assert "do not use this run as a capacity comparison" in payload["warning"]
    assert payload["summary"]["recording_stream_read"]["count"] == 1
    assert payload["summary"]["track_metadata"]["count"] == 1
    assert payload["summary"]["recorder_submit"]["count"] == 1
    assert payload["summary"]["review_summary_observe"]["count"] == 1
    assert payload["summary"]["encoder_pipe_write"]["count"] == 1
    assert payload["summary"]["fsync"]["count"] == 1
    assert payload["summary"]["fsync"]["thread_counts"] == {
        threading.current_thread().name: 1
    }
    assert [sample["operation"] for sample in payload["samples"]] == [
        "encoder_pipe_write",
        "recording_stream_read",
        "track_metadata",
        "recorder_submit",
        "review_summary_observe",
        "fsync",
    ]
    assert payload["samples"][0]["bytes"] == frame.nbytes
    assert payload["samples"][0]["path"] == str(video_writer.path)
    assert payload["samples"][1]["bytes"] == frame.nbytes
    assert payload["samples"][-1]["path"] is None
    assert all(sample["thread_name"] for sample in payload["samples"])
    assert all(sample["wall_ns"] >= 0 for sample in payload["samples"])
    assert all(sample["thread_cpu_ns"] >= 0 for sample in payload["samples"])


def test_clock_anchor_keeps_monotonic_and_utc_domains_explicit(monkeypatch):
    perf = iter((100, 140))
    monotonic = iter((200, 220))
    monkeypatch.setattr(benchmark.time, "perf_counter_ns", lambda: next(perf))
    monkeypatch.setattr(benchmark.time, "monotonic_ns", lambda: next(monotonic))
    monkeypatch.setattr(benchmark.time, "time_ns", lambda: 1_700_000_000_000_000_000)

    anchor = benchmark._clock_anchor("test")

    assert anchor == {
        "label": "test",
        "utc_ns": 1_700_000_000_000_000_000,
        "perf_counter_ns": 120,
        "perf_counter_uncertainty_ns": 40,
        "monotonic_ns": 210,
        "monotonic_uncertainty_ns": 20,
    }


def test_detector_gpu_timing_is_sampled_and_restored(monkeypatch):
    monkeypatch.setenv("SMARTCAMPUS_BENCHMARK_GPU_TIMING", "1")
    events = []
    samples = []
    trace = SimpleNamespace(
        should_measure=lambda name: samples.append(name) or True,
        add=lambda *_: None,
        put=events.append,
    )
    graphs = SimpleNamespace(measure_gpu_execution=False, last_gpu_execution_ms=None)

    def predict(frames):
        assert graphs.measure_gpu_execution
        graphs.last_gpu_execution_ms = 3.25
        graphs.last_gpu_input_wait_ms = 1.75
        graphs.last_gpu_completion_wait = {
            "wall_ms": 5.5,
            "thread_cpu_ms": 0.25,
            "voluntary_context_switches": 1,
            "involuntary_context_switches": 0,
        }
        owner.last_predict_breakdown_ms = {
            "preprocess": 0.5,
            "inference": 5.75,
            "postprocess": 0.75,
        }
        owner.last_predict_timeline = {
            "predict_start": {
                "wall_ns": 1_000_000,
                "thread_cpu_ns": 100_000,
                "cpu_core": 1,
                "voluntary_context_switches": 10,
                "involuntary_context_switches": 4,
                "sched_runqueue_wait_ns": 20_000,
            },
            "preprocess_end": {
                "wall_ns": 1_500_000,
                "thread_cpu_ns": 300_000,
                "cpu_core": 2,
                "voluntary_context_switches": 12,
                "involuntary_context_switches": 5,
                "sched_runqueue_wait_ns": 120_000,
            },
            "inference_end": {
                "wall_ns": 7_250_000,
                "thread_cpu_ns": 600_000,
                "cpu_core": 2,
                "voluntary_context_switches": 14,
                "involuntary_context_switches": 6,
                "sched_runqueue_wait_ns": 220_000,
            },
            "output_copy_end": {
                "wall_ns": 7_700_000,
                "thread_cpu_ns": 800_000,
                "cpu_core": 2,
                "voluntary_context_switches": 14,
                "involuntary_context_switches": 6,
                "sched_runqueue_wait_ns": 220_000,
            },
            "postprocess_end": {
                "wall_ns": 8_000_000,
                "thread_cpu_ns": 950_000,
                "cpu_core": 2,
                "voluntary_context_switches": 15,
                "involuntary_context_switches": 6,
                "sched_runqueue_wait_ns": 220_000,
            },
        }
        return frames

    owner = SimpleNamespace(
        _cuda_graphs=graphs,
        last_predict_breakdown_ms={},
        last_predict_timeline=None,
        forensic_trace_enabled=False,
        predict=predict,
    )
    owner.set_forensic_trace = lambda enabled: setattr(
        owner, "forensic_trace_enabled", bool(enabled)
    )
    scene = SimpleNamespace(
        model_inputs=SimpleNamespace(frames=None),
        phase=lambda: {"name": "busy"},
    )
    benchmark.wrap(trace, scene, owner, "predict", "detector")
    assert owner.predict([1, 2]) == [1, 2]
    assert not graphs.measure_gpu_execution
    assert scene.model_inputs.frames is None
    assert samples == ["detector", "detector_gpu_execution"]
    assert events[0]["gpu_execution_ms"] == 3.25
    assert events[0]["gpu_input_wait_ms"] == 1.75
    assert events[0]["gpu_completion_wait"]["wall_ms"] == 5.5
    assert events[0]["detector_breakdown_ms"]["inference"] == 5.75
    assert events[0]["detector_host_intervals"]["preprocess"] == {
        "wall_ms": 0.5,
        "thread_cpu_ms": 0.2,
        "off_cpu_ms": 0.3,
        "cpu_core_start": 1,
        "cpu_core_end": 2,
        "voluntary_context_switches": 2,
        "involuntary_context_switches": 1,
        "runqueue_wait_ms": 0.1,
    }
    assert not owner.forensic_trace_enabled
    assert "native_thread_id" in events[0]["start"]
    assert "native_thread_id" in events[0]["end"]


def test_detector_gpu_timing_is_disabled_by_default(monkeypatch):
    monkeypatch.delenv("SMARTCAMPUS_BENCHMARK_GPU_TIMING", raising=False)
    events = []
    samples = []
    trace = SimpleNamespace(
        should_measure=lambda name: samples.append(name) or True,
        add=lambda *_: None,
        put=events.append,
    )
    graphs = SimpleNamespace(measure_gpu_execution=False, last_gpu_execution_ms=9.0)

    def predict(frames):
        assert not graphs.measure_gpu_execution
        return frames

    owner = SimpleNamespace(_cuda_graphs=graphs, predict=predict)
    scene = SimpleNamespace(
        model_inputs=SimpleNamespace(frames=None),
        phase=lambda: {"name": "quiet"},
    )
    benchmark.wrap(trace, scene, owner, "predict", "detector")
    assert owner.predict([1]) == [1]
    assert samples == ["detector"]
    assert "gpu_execution_ms" not in events[0]
    assert "gpu_completion_wait" not in events[0]
    assert "voluntary_context_switches" not in events[0]["start"]


def test_pose_gpu_timing_uses_the_same_graph_probe(monkeypatch):
    monkeypatch.setenv("SMARTCAMPUS_BENCHMARK_GPU_TIMING", "1")
    events = []
    samples = []
    trace = SimpleNamespace(
        should_measure=lambda name: samples.append(name) or True,
        add=lambda *_: None,
        put=events.append,
    )
    graphs = SimpleNamespace(measure_gpu_execution=False, last_gpu_execution_ms=None)

    def infer_frames(frames, *, model_input=None):
        del model_input
        assert frames == [1, 2]
        assert graphs.measure_gpu_execution
        graphs.last_gpu_execution_ms = 4.25
        graphs.last_gpu_input_wait_ms = 0.5
        graphs.last_gpu_completion_wait = {
            "wall_ms": 4.75,
            "thread_cpu_ms": 0.2,
            "off_cpu_ms": 4.55,
        }
        return [], 0.1, 4.5, 0.2

    owner = SimpleNamespace(
        _cuda_graphs=graphs,
        input_size=(640, 384),
        infer_frames=infer_frames,
    )
    scene = SimpleNamespace(
        model_inputs=SimpleNamespace(
            frames=None,
            enrollment_tail=0,
            pending_enrollment_tail=0,
        ),
        phase=lambda: {"name": "busy"},
    )

    benchmark.wrap(trace, scene, owner, "infer_frames", "pose")
    assert owner.infer_frames([1, 2]) == ([], 0.1, 4.5, 0.2)
    assert not graphs.measure_gpu_execution
    assert scene.model_inputs.frames is None
    assert samples == ["pose", "pose_gpu_execution"]
    assert events[0]["gpu_execution_ms"] == 4.25
    assert events[0]["gpu_input_wait_ms"] == 0.5
    assert events[0]["gpu_completion_wait"]["wall_ms"] == 4.75
    assert events[0]["pose_breakdown_ms"] == {
        "preprocess": 0.1,
        "inference": 4.5,
        "postprocess": 0.2,
    }


def test_face_crop_batch_trace_keeps_attempt_and_usable_counts():
    events = []
    trace = SimpleNamespace(
        should_measure=lambda _name: True,
        add=lambda *_: None,
        put=events.append,
    )
    owner = SimpleNamespace(
        geometry_for_tracks=lambda tracks, _shape: [
            (object(), None) if index != 1 else (None, "rejected")
            for index, _track in enumerate(tracks)
        ]
    )
    scene = SimpleNamespace(
        model_inputs=SimpleNamespace(frames=None, enrollment_tail=0),
        phase=lambda: {"name": "overload"},
    )
    benchmark.wrap(trace, scene, owner, "geometry_for_tracks", "face_crop")

    output = owner.geometry_for_tracks([1, 2, 3], (720, 1280, 3))

    assert len(output) == 3
    assert events[0]["count"] == 3
    assert events[0]["usable_crop"] == 2


def test_stage_interval_excludes_trace_bookkeeping(monkeypatch):
    clock = {"wall_ns": 0}
    events = []

    def marker(*, scheduler_detail=False):
        del scheduler_detail
        return {
            "wall_ns": clock["wall_ns"],
            "process_cpu_ns": clock["wall_ns"],
            "thread_cpu_ns": clock["wall_ns"],
        }

    def add(*_args):
        clock["wall_ns"] = 1_000

    trace = SimpleNamespace(
        should_measure=lambda _name: True,
        add=add,
        put=events.append,
    )
    scene = SimpleNamespace(
        model_inputs=SimpleNamespace(frames=None),
        phase=lambda: {"name": "quiet"},
    )

    def predict(frames):
        clock["wall_ns"] = 100
        return frames

    owner = SimpleNamespace(predict=predict)
    monkeypatch.setattr(benchmark, "stage_marker", marker)
    benchmark.wrap(trace, scene, owner, "predict", "tracking_cpu")

    assert owner.predict([1]) == [1]
    assert events[0]["start"]["wall_ns"] == 0
    assert events[0]["end"]["wall_ns"] == 100


def test_shared_pose_wrapper_scopes_geometry_and_enrollment_tail():
    counts = {}
    finished = []
    trace = SimpleNamespace(
        should_measure=lambda _stage: False,
        add=lambda stage, count: counts.update({stage: count}),
        put=lambda *_args, **_kwargs: None,
    )
    scene = SimpleNamespace(
        model_inputs=SimpleNamespace(
            frames=None,
            enrollment_tail=0,
            pending_enrollment_tail=1,
        ),
        phase=lambda: {"name": "busy"},
    )
    model_input = SimpleNamespace(shape=(3, 3, 384, 640))

    def infer_frames(frames, *, model_input=None):
        assert frames is None
        assert model_input is not None
        assert [frame.shape for frame in scene.model_inputs.frames] == [
            (384, 640, 3),
            (384, 640, 3),
            (384, 640, 3),
        ]
        assert scene.model_inputs.enrollment_tail == 1
        return []

    owner = SimpleNamespace(input_size=(640, 384), infer_frames=infer_frames)
    benchmark.wrap(trace, scene, owner, "infer_frames", "pose",
                   context=lambda *_args, **_kwargs: {"dispatch_id": "batch-1", "frame_ids": ["A:1", "B:1"]},
                   on_finish=lambda: finished.append(True))

    assert owner.infer_frames(None, model_input=model_input) == []
    assert counts["pose"] == 3
    assert finished == [True]  # Two camera IDs must not reduce a three-item mixed batch.
    assert scene.model_inputs.frames is None
    assert scene.model_inputs.pending_enrollment_tail == 0


def test_pose_worker_keeps_scoped_geometry_through_output_adapter():
    """Nested model-output instrumentation must see the pose worker's geometry."""
    from concurrent.futures import ThreadPoolExecutor

    trace = SimpleNamespace(
        should_measure=lambda _stage: False,
        add=lambda *_args, **_kwargs: None,
        put=lambda *_args, **_kwargs: None,
    )
    scene = benchmark.Scene(
        {
            "seed": 1,
            "warmup_seconds": 0,
            "phase_seconds": 1,
            "phases": [{"name": "busy", "people": 0, "faces": 0}],
        },
        trace,
    )
    scene.started = 0.0
    copied = SimpleNamespace(copy=lambda output: output)

    def verify_scope(output, *_args, **_kwargs):
        frames = getattr(scene.model_inputs, "frames", None)
        assert frames is not None
        assert [frame.shape for frame in frames] == [
            (384, 640, 3),
            (384, 640, 3),
        ]
        return output

    benchmark.wrap(
        trace,
        scene,
        copied,
        "copy",
        "model_output_copy",
        verify_scope,
    )

    def infer_frames(frames, *, model_input=None):
        assert frames is None
        copied.copy(("buffer", ()))
        return []

    owner = SimpleNamespace(
        input_size=(640, 384),
        infer_frames=infer_frames,
    )
    benchmark.wrap(trace, scene, owner, "infer_frames", "pose")
    model_input = SimpleNamespace(shape=(2, 3, 384, 640))

    with ThreadPoolExecutor(max_workers=1) as executor:
        assert executor.submit(
            owner.infer_frames,
            None,
            model_input=model_input,
        ).result() == []


def test_warmup_waits_for_both_fresh_cameras_and_keeps_its_original_start():
    definition = json.loads(SCENARIO.read_text())
    definition.update(seed=1, warmup_seconds=20)
    scene = benchmark.Scene(definition, SimpleNamespace())
    status = {"engine_run_id": "pilot", "streams": {"A": {
        "processed": {"current_2s": 30}, "capture_health": {"latest_frame_age_ms": 10},
    }}}
    scene.start_when_ready(status, "benchmark", 0)
    assert scene.started is None
    status["engine_run_id"] = "benchmark"
    scene.start_when_ready(status, "benchmark", 10)
    assert scene.started is None
    status["streams"]["B"] = {
        "processed": {"current_2s": 30}, "capture_health": {"latest_frame_age_ms": None},
    }
    scene.start_when_ready(status, "benchmark", 20)
    assert scene.started is None
    status["streams"]["B"]["capture_health"]["latest_frame_age_ms"] = 1500
    scene.start_when_ready(status, "benchmark", 30)
    assert scene.started is None
    status["streams"]["B"]["capture_health"]["latest_frame_age_ms"] = 0
    scene.start_when_ready(status, "benchmark", 40)
    assert scene.started == 60
    status["streams"]["B"]["processed"]["current_2s"] = 0
    scene.start_when_ready(status, "benchmark", 80)
    assert scene.started == 60


def test_synthetic_enrollment_frames_reuse_distinct_contiguous_seeded_views() -> None:
    seed = 20261008
    source = benchmark._SyntheticEnrollmentFrames(seed, lanes=4)
    first = source.take(4)
    second = source.take(4)

    expected = np.random.default_rng(seed).integers(
        55, 190, size=(4, 384, 640, 3), dtype=np.uint8
    )
    for lane, frame in enumerate(first):
        assert frame.shape == (384, 640, 3)
        assert frame.dtype == np.uint8
        assert frame.flags.c_contiguous
        np.testing.assert_array_equal(frame, expected[lane])
    assert all(not np.shares_memory(first[a], first[b]) for a in range(4) for b in range(a))

    # The second batch is a row-rolled view of the same independent lanes,
    # preserving high-entropy pixels without another full-frame RNG allocation.
    for lane, frame in enumerate(second):
        assert frame.flags.c_contiguous
        np.testing.assert_array_equal(frame, np.roll(expected[lane], -97, axis=0))
        assert not np.array_equal(frame, first[lane])


def test_synthetic_enrollment_frames_reject_oversized_batch() -> None:
    source = benchmark._SyntheticEnrollmentFrames(7, lanes=4)
    with pytest.raises(ValueError, match="exceeds 4 lanes"):
        source.take(5)


def test_synthetic_enrollment_reaches_real_crop(tmp_path):
    trace = benchmark.Trace(tmp_path)
    try:
        scene = benchmark.Scene(json.loads(SCENARIO.read_text()),trace)
        selected = load_production_config(PRODUCTION_CONFIG_PATH)
        detector = PoseEnrollmentDetector(SimpleNamespace(input_size=(640,384)),selected.app.face,
            PoseFaceCalibration(),person_confidence=selected.app.model.person_confidence)
        frame = scene.frame(np.zeros((384,640,3),dtype=np.uint8),0)
        prepared = detector.prepare_detection_batch([frame])
        scene.model_inputs.frames = prepared
        scene.enrollment_frames.add(id(prepared[0]))
        rows = np.zeros((1, 300, 57), dtype=np.float16)
        scene.model_rows((None, rows))
        result = detector.finish_prepared_detection_batch([frame],prepared,
            [decode_end2end_pose_rows(rows[0])])
        assert result[0][0] is not None, result[0][1]
        assert result[0][0].aligned.shape == (112,112,3)
    finally:
        trace.close()


@pytest.mark.parametrize("people,faces", [(30, 3), (30, 30), (0, 0)])
def test_controlled_people_and_faces_pass_production_decoding(tmp_path, monkeypatch, people, faces):
    from pipeline.tracking.tracker import split_prepared_end2end_rows

    trace = benchmark.Trace(tmp_path)
    try:
        definition = {"seed": 1, "warmup_seconds": 0, "phase_seconds": 30, "phases": [
            {"name": "controlled", "seconds": 30, "people": people, "faces": faces}
        ]}
        scene = benchmark.Scene(definition, trace)
        scene.started = 10.0
        monkeypatch.setattr(benchmark.time, "monotonic", lambda: 10.125)
        expected_boxes, expected_points = [], []
        columns = min(8, max(1, people))
        rows = max(1, math.ceil(people / columns))
        for index in range(people):
            row, column = divmod(index, columns)
            x = 8 + column * (640 - 75) / max(1, columns - 1) + math.sin(.125 * .8 + index) * 3
            y = 5 + row * (384 - 145) / max(1, rows - 1)
            expected_boxes.append([x, y, min(639, x + 58), min(383, y + 135)])
            head = .99 if index < faces else 0
            expected_points.append([[x+29,y+22,head],[x+41,y+17,head],[x+17,y+17,head],
                                    [x+51,y+20,head],[x+7,y+20,head]] + [[x+29,y+60,.9]] * 12)
        for _ in range(2):  # A cached layout must retain the same geometry and confidence.
            boxes, points = scene.geometry((384, 640), people, faces)
            np.testing.assert_array_equal(boxes, np.asarray(expected_boxes, dtype=np.float32).reshape(-1, 4))
            np.testing.assert_array_equal(points, np.asarray(expected_points, dtype=np.float32).reshape(-1, 17, 3))
        prepared = [np.zeros((384, 640, 3), dtype=np.uint8) for _ in range(3)]
        scene.enrollment_frames.add(id(prepared[-1]))
        scene.model_inputs.frames = prepared
        for width in (6, 57):
            rows = np.full((3, 300, width), 10, dtype=np.float16)
            scene.model_rows((None, rows))
            for index, output in enumerate(rows):
                if width == 6:
                    detected, auxiliary = split_prepared_end2end_rows(output, confidence=.25)
                    assert len(detected) == people
                    assert len(auxiliary) == 0
                else:
                    decoded = decode_end2end_pose_rows(output)
                    assert len(decoded.boxes) == (1 if index == 2 else people)
                    eligible = np.all(decoded.keypoints[:, :3, 2] > .5, axis=1)
                    assert np.count_nonzero(eligible) == (1 if index == 2 else faces)
    finally:
        trace.close()


def test_moving_scene_preserves_source_and_prepared_pixels():
    from pipeline.detection.prepare import prepare_detector_frame

    definition = json.loads(SCENARIO.read_text())
    scene = benchmark.Scene(definition, SimpleNamespace(put=lambda _event: None))
    scene.started = 10.0
    for shape in ((37, 65, 3), (1080, 1920, 3), (1080, 1920, 2)):
        texture = np.random.default_rng([definition["seed"], *shape]).integers(
            55, 190, size=shape, dtype=np.uint8
        )
        saved = []
        for shift in (0, 1, shape[0] - 1, shape[0] + 1):
            captured_at = scene.started + (shift + .125) / 30
            frame = scene.frame(np.empty(shape, dtype=np.uint8), captured_at)
            expected = np.roll(texture, shift % shape[0], axis=0)
            assert frame.flags.c_contiguous
            assert not frame.flags.owndata
            np.testing.assert_array_equal(frame, expected)
            if shape[2] == 3:
                np.testing.assert_array_equal(
                    prepare_detector_frame(frame, 640), prepare_detector_frame(expected, 640)
                )
            saved.append((frame, expected))
        for frame, expected in saved:
            np.testing.assert_array_equal(frame, expected)


def test_semantic_adapter_keeps_actual_work(tmp_path):
    calls = []
    owner = SimpleNamespace(infer=lambda frames: calls.extend(frames) or [1])
    trace = benchmark.Trace(tmp_path)
    try:
        scene = benchmark.Scene(json.loads(SCENARIO.read_text()),trace)
        benchmark.wrap(trace,scene,owner,"infer","model",lambda output,*_: [output[0]+1])
        assert owner.infer(["a","b"]) == [2]
        assert calls == ["a","b"]
        assert trace.counts["model"] == 2
        assert trace.counts["synthetic_model"] == 2
    finally:
        trace.close()

    event = json.loads((tmp_path / "stages.jsonl").read_text().splitlines()[0])
    assert event["pid"] == os.getpid()
    assert event["tid"] == threading.get_native_id()
    assert event["work_id"] == f"{event['pid']}:{event['tid']}:{event['start']['wall_ns']}"


def test_wrapped_stage_keeps_context_in_saved_trace(tmp_path):
    owner = SimpleNamespace(update=lambda _frame: None)
    trace = benchmark.Trace(tmp_path)
    try:
        scene = benchmark.Scene(json.loads(SCENARIO.read_text()), trace)
        benchmark.wrap(
            trace,
            scene,
            owner,
            "update",
            "exposure_decision",
            context=lambda *_args, **_kwargs: {"slot_id": "A"},
        )
        owner.update(np.empty((2, 2, 3), dtype=np.uint8))
    finally:
        trace.close()

    event = json.loads((tmp_path / "stages.jsonl").read_text().splitlines()[0])
    assert event["stage"] == "exposure_decision"
    assert event["slot_id"] == "A"


def test_wrapped_stage_keeps_sampled_post_call_context(tmp_path):
    owner = SimpleNamespace(value="idle")

    def update(_frame):
        owner.value = "scene"

    owner.update = update
    post_calls = []
    trace = benchmark.Trace(tmp_path)
    try:
        scene = benchmark.Scene(json.loads(SCENARIO.read_text()), trace)
        benchmark.wrap(
            trace,
            scene,
            owner,
            "update",
            "exposure_decision",
            after_context=lambda _output, *_args, **_kwargs: (
                post_calls.append(owner.value)
                or {"exposure_metering_source": owner.value}
            ),
        )
        frame = np.empty((2, 2, 3), dtype=np.uint8)
        owner.update(frame)
        owner.update(frame)
    finally:
        trace.close()

    events = [json.loads(line) for line in (tmp_path / "stages.jsonl").read_text().splitlines()]
    assert len(events) == 1
    assert events[0]["exposure_metering_source"] == "scene"
    assert post_calls == ["scene"]


def test_wrapped_stage_samples_independently_by_scope(tmp_path):
    owner_a = SimpleNamespace(update=lambda _frame: None)
    owner_b = SimpleNamespace(update=lambda _frame: None)
    trace = benchmark.Trace(tmp_path)
    try:
        scene = benchmark.Scene(json.loads(SCENARIO.read_text()), trace)
        for owner, slot in ((owner_a, "A"), (owner_b, "B")):
            benchmark.wrap(
                trace,
                scene,
                owner,
                "update",
                "exposure_decision",
                context=lambda *_args, slot=slot, **_kwargs: {"slot_id": slot},
                sample_scope=lambda *_args, slot=slot, **_kwargs: slot,
            )
        frame = np.empty((2, 2, 3), dtype=np.uint8)
        for _ in range(benchmark.TRACE_SAMPLE_EVERY):
            owner_a.update(frame)
            owner_b.update(frame)
    finally:
        trace.close()

    events = [json.loads(line) for line in (tmp_path / "stages.jsonl").read_text().splitlines()]
    assert [event["slot_id"] for event in events] == ["A", "B"]


def test_capacity_trace_samples_plumbing_but_keeps_model_calls_complete(tmp_path, monkeypatch):
    monkeypatch.delenv("SMARTCAMPUS_BENCHMARK_GPU_TIMING", raising=False)
    trace = benchmark.Trace(tmp_path)
    try:
        plumbing = [trace.should_measure("tracking_cpu") for _ in range(9)]
        models = [trace.should_measure("pose") for _ in range(9)]
        assert plumbing == [True] + [False] * 7 + [True]
        assert models == [True] * 9
        assert trace.measurement_method() == {
            "stage_trace": "sampled",
            "deferred_job_lifecycle": "disabled",
            "stage_interval_scope": "wrapped_production_call",
            "sample_every_calls": 8,
            "fully_traced_stages": ["detector", "face_id", "model_batch", "pad", "pose"],
            "counts": "complete even when stage intervals are sampled",
            "detector_gpu_events_requested": False,
            "gpu_timing_stages": [],
            "python_gc": "not_observed",
        }
        monkeypatch.setenv("SMARTCAMPUS_BENCHMARK_GPU_TIMING", "1")
        method = trace.measurement_method()
        assert method["detector_gpu_events_requested"] is True
        assert method["gpu_timing_stages"] == ["detector", "pose"]
    finally:
        trace.close()


def test_service_resource_properties_keep_only_reproducible_controls(monkeypatch):
    unit = """
[Service]
Environment=SECRET_SHOULD_NOT_BE_SAVED=value
MemoryHigh=256M
MemoryMax=320M
MemorySwapMax=0
TasksMax=32
CPUQuota=50%
CPUWeight=1
IOWeight=1
Nice=19
CPUSchedulingPolicy=idle
IOSchedulingClass=idle
OOMScoreAdjust=900
KillMode=mixed
TimeoutStopSec=10
Restart=always
"""
    monkeypatch.setattr(
        benchmark.subprocess,
        "check_output",
        lambda *_args, **_kwargs: unit,
    )

    assert benchmark._service_resource_properties("smartcampus-recorder.service") == {
        "MemoryHigh": "256M",
        "MemoryMax": "320M",
        "MemorySwapMax": "0",
        "TasksMax": "32",
        "CPUQuota": "50%",
        "CPUWeight": "1",
        "IOWeight": "1",
        "Nice": "19",
        "CPUSchedulingPolicy": "idle",
        "IOSchedulingClass": "idle",
        "OOMScoreAdjust": "900",
        "KillMode": "mixed",
        "TimeoutStopSec": "10",
    }


def test_client_worker_command_reuses_saved_systemd_policy(tmp_path):
    settings = {
        "recorder": {
            "systemd_properties": {
                "CPUQuota": "50%",
                "CPUWeight": "1",
                "Nice": "19",
            }
        }
    }
    command = benchmark.client_worker_command(
        kind="recorder",
        settings=settings,
        unit="smartcampus-benchmark-recorder-test.service",
        config=tmp_path / "config.json",
        root=tmp_path / "run",
        ipc=tmp_path / "ipc",
        port=4321,
    )

    assert command[:6] == [
        "systemd-run",
        "--user",
        "--wait",
        "--collect",
        "--pipe",
        "--quiet",
    ]
    assert "--unit=smartcampus-benchmark-recorder-test.service" in command
    assert "--property=CPUQuota=50%" in command
    assert "--property=CPUWeight=1" in command
    assert "--property=Nice=19" in command
    assert command[-9:] == [
        sys.executable,
        "-m",
        "jetson.benchmark",
        "_worker",
        "recorder",
        str(tmp_path / "config.json"),
        str(tmp_path / "run"),
        str(tmp_path / "ipc"),
        "4321",
    ]


def test_benchmark_media_keeps_display_access_without_service_credentials(monkeypatch):
    from ui.dashboard.terminal.power import DisplayPower

    display_policy = {"mode": "daytime", "idle_seconds": 9,
                      "schedule": {"start": "07:00", "end": "19:00", "timezone": "Asia/Phnom_Penh"}}
    monkeypatch.setattr(DisplayPower, "snapshot", lambda _self: display_policy)
    monkeypatch.setattr(benchmark.subprocess, "check_output", lambda *_args, **_kwargs: b"0")
    monkeypatch.setattr(benchmark, "_service_resource_properties", lambda _unit: {})
    monkeypatch.setattr(benchmark, "_installed_service_environment", lambda *_args: [
        "DISPLAY=:7", "XAUTHORITY=/tmp/test-display-auth",
        "SMARTCAMPUS_JETSON_GPU_PROFILE=balanced", "MODEL_WORKER_TOKEN=private",
    ])

    settings = benchmark.service_settings()

    assert settings["media"]["environment"] == {
        "DISPLAY": ":7", "XAUTHORITY": "/tmp/test-display-auth",
        "SMARTCAMPUS_JETSON_GPU_PROFILE": "balanced",
    }
    assert settings["engine"]["environment"] == settings["recorder"]["environment"] == settings["remote"]["environment"] == {
        "SMARTCAMPUS_JETSON_GPU_PROFILE": "balanced",
    }
    assert settings["display_power"] == display_policy


def test_privileged_diagnostic_targets_installed_user_manager(tmp_path, monkeypatch):
    monkeypatch.setenv(benchmark.SERVICE_USER_ENV, "jetsonnum")
    monkeypatch.setattr(benchmark.os, "geteuid", lambda: 0, raising=False)
    settings = {"recorder": {"systemd_properties": {}}}

    command = benchmark.client_worker_command(
        kind="recorder",
        settings=settings,
        unit="smartcampus-benchmark-recorder-test.service",
        config=tmp_path / "config.json",
        root=tmp_path / "run",
        ipc=tmp_path / "ipc",
        port=4321,
    )

    assert command[:3] == [
        "systemd-run",
        "--user",
        "--machine=jetsonnum@.host",
    ]
    assert benchmark._user_manager_command("systemctl", "is-active", "unit.service") == [
        "systemctl",
        "--user",
        "--machine=jetsonnum@.host",
        "is-active",
        "unit.service",
    ]


def test_remote_worker_owns_shutdown_and_exits_cleanly():
    stopped = threading.Event()
    calls = []

    class Server:
        def serve_forever(self):
            stopped.wait(2)

        def shutdown(self, *, force=False):
            calls.append(force)
            stopped.set()

    shutdown_requested = threading.Event()
    shutdown_requested.set()

    benchmark._serve_remote_until_shutdown(Server(), shutdown_requested)

    assert calls == [False]


def test_appliance_clients_get_graceful_signal_before_systemd_stop(monkeypatch):
    systemctl: list[list[str]] = []

    class Child:
        def __init__(self, *, timeout_once=False):
            self.returncode = None
            self.timeout_once = timeout_once
            self.wait_calls = 0

        def wait(self, timeout=None):
            self.wait_calls += 1
            if self.timeout_once and self.wait_calls == 1:
                raise benchmark.subprocess.TimeoutExpired("client", timeout)
            self.returncode = 0
            return 0

        def terminate(self):
            raise AssertionError("systemd stop fallback should finish the client")

        def kill(self):
            raise AssertionError("systemd stop fallback should finish the client")

    monkeypatch.setattr(
        benchmark.subprocess,
        "run",
        lambda args, **_kwargs: systemctl.append(list(args)) or SimpleNamespace(returncode=0),
    )
    first = Child(timeout_once=True)
    second = Child()

    assert benchmark.stop_appliance_clients(
        [first, second], ["recorder.service", "remote.service"]
    ) == [0, 0]

    assert systemctl[:2] == [
        [
            "systemctl", "--user", "kill", "--signal=SIGTERM",
            "--kill-whom=main", "remote.service",
        ],
        [
            "systemctl", "--user", "kill", "--signal=SIGTERM",
            "--kill-whom=main", "recorder.service",
        ],
    ]
    assert systemctl[2] == ["systemctl", "--user", "stop", "recorder.service"]


@pytest.mark.parametrize("failed",[False,True])
@pytest.mark.parametrize("initial",[(benchmark.PAUSED_UNITS[0],benchmark.PASSIVE_UNITS[0]),(benchmark.PASSIVE_UNITS[0],)])
def test_restore_preserves_previous_service_state(tmp_path,monkeypatch,failed,initial):
    active = set(initial)
    previous = list(active)
    def systemctl(args,**_):
        action = args[2]
        if action == "is-active":
            return SimpleNamespace(returncode=0 if args[-1] in active else 3)
        if failed and action == "start" and initial[0] in args[3:]:
            return SimpleNamespace(returncode=1)
        if action == "start":
            active.update(args[3:])
            if benchmark.PASSIVE_UNITS[0] in args[3:]:active.add(benchmark.PAUSED_UNITS[0])
        else:
            active.difference_update(args[3:])
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(benchmark.subprocess,"run",systemctl)
    services = benchmark.PilotServices(tmp_path/"services.json")
    services.active = previous
    active.clear()
    if failed:
        with pytest.raises(RuntimeError,match="restore"):
            services.restore()
    else:
        services.restore()
        assert active == set(previous)
    assert json.loads(services.state_path.read_text())["restored"] is not failed


@pytest.mark.parametrize("mask_failure", [False, True])
def test_pause_handles_terminal_starting_engine(tmp_path,monkeypatch,mask_failure):
    active = set(benchmark.UNITS)
    masked = set()
    def systemctl(args,**_):
        action = args[2]
        if action == "is-active":
            return SimpleNamespace(returncode=0 if args[-1] in active else 3)
        if action == "mask":
            units = [value for value in args[3:] if not value.startswith("-")]
            if mask_failure:
                masked.add(units[0])
                raise benchmark.subprocess.CalledProcessError(1, args)
            masked.update(units)
            return SimpleNamespace(returncode=0)
        if action == "unmask":
            masked.difference_update(args[3:])
            return SimpleNamespace(returncode=0)
        units = args[3:]
        if action == "start":
            allowed = [unit for unit in units if unit not in masked]
            active.update(allowed)
            if benchmark.PASSIVE_UNITS[0] in allowed and benchmark.PAUSED_UNITS[0] not in masked:
                active.add(benchmark.PAUSED_UNITS[0])
        else:
            active.difference_update(units)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(benchmark.subprocess,"run",systemctl)
    monkeypatch.setattr(benchmark.os,"getpgrp",benchmark.os.getpid,raising=False)
    monkeypatch.setattr(benchmark,"process_identity",lambda _: 1)
    monkeypatch.setattr(benchmark.Path,"read_text",lambda *_: "test-boot")
    if mask_failure:
        with pytest.raises(benchmark.subprocess.CalledProcessError):
            with benchmark.PilotServices(tmp_path/"services.json"):
                pytest.fail("partially failed masking must abort the run")
    else:
        with benchmark.PilotServices(tmp_path/"services.json"):
            assert active == set(benchmark.PASSIVE_UNITS)
            assert masked == set(benchmark.PAUSED_UNITS)
            # An outside recovery/start attempt cannot steal the cameras or IPC.
            systemctl(["systemctl","--user","start",*benchmark.PAUSED_UNITS])
            assert active == set(benchmark.PASSIVE_UNITS)
    assert active == set(benchmark.UNITS)
    assert not masked


def test_recovery_unmasks_benchmark_pilot_before_restoring(tmp_path, monkeypatch):
    masked = set(benchmark.PAUSED_UNITS)
    active = set()
    services = benchmark.PilotServices(tmp_path/"services.json")
    services.active = list(benchmark.UNITS)
    services.state = {
        "active": list(benchmark.UNITS),
        "restored": False,
        "runtime_masked_units": list(benchmark.PAUSED_UNITS),
    }

    def systemctl(args, **_):
        action = args[2]
        if action == "unmask":
            masked.difference_update(args[3:])
            return SimpleNamespace(returncode=0)
        if action == "is-active":
            return SimpleNamespace(returncode=0 if args[-1] in active else 3)
        units = args[3:]
        if action == "start":
            assert not masked.intersection(units)
            active.update(units)
        elif action == "stop":
            active.difference_update(units)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(benchmark.subprocess, "run", systemctl)
    services.restore()
    assert not masked
    assert active == set(benchmark.UNITS)
    state = json.loads(services.state_path.read_text())
    assert state["runtime_masked_units"] == []
    assert state["restored"] is True


def empty_run(root,workload):
    root.mkdir()
    (root/"result.json").write_text(json.dumps({"scope":"synthetic", "counts":{},"scenario_sha256":workload,
        "semantic_replacements":[],"omitted":[],"added_costs":[]}))
    (root/"scenario.json").write_text(json.dumps({"phases":[{"name":"normal","faces":1,"enrollment_images":8}]}))
    (root/"services.json").write_text('{"restored":true}')
    (root/"resources.jsonl").write_text("")
    (root/"stages.jsonl").write_text("")
    return root


def test_empty_evidence_cannot_claim_coverage_or_comparison(tmp_path):
    first = empty_run(tmp_path/"reference","same")
    second = empty_run(tmp_path/"candidate","different")
    summary,_,_ = summarize(first)
    assert not summary["coverage_complete"]
    assert not summary["workload_complete"]
    assert any("enrollment" in item for item in summary["missing_work"])
    assert summary["purpose"] == "compute"
    assert not summary["loaded_30fps_met"]
    assert not summary["compute_target_met"]
    assert not compare_runs(first,second)["comparable"]


def test_gc_phase_cost_excludes_startup_and_shutdown_but_retains_raw_pauses(tmp_path, capsys):
    root = empty_run(tmp_path / "run", "same")
    result = json.loads((root / "result.json").read_text())
    result["measurement_start_wall_ns"] = 1_000_000_000
    result["measurement_method"] = {"stage_trace": "sampled"}
    (root / "result.json").write_text(json.dumps(result))
    scenario = json.loads((root / "scenario.json").read_text())
    scenario["phase_seconds"] = 1
    (root / "scenario.json").write_text(json.dumps(scenario))
    events = [{
        "stage": "python_gc", "phase": "normal", "count": 1,
        "start": {"wall_ns": at, "thread_cpu_ns": 0},
        "end": {"wall_ns": at + elapsed, "thread_cpu_ns": elapsed},
    } for at, elapsed in ((900_000_000, 50_000_000),
                          (1_010_000_000, 1_000_000),
                          (2_000_000_000, 100_000_000))]
    (root / "stages.jsonl").write_text("\n".join(json.dumps(event) for event in events))
    summary, _, raw = summarize(root)
    measured = summary["phases"]["normal"]["stages"]["python_gc"]
    assert measured["calls"] == 1 and not measured["intervals_sampled"]
    assert measured["wall_ms"]["max"] == 1
    assert len(raw) == 3
    assert measured["collections"][0]["trigger_stack"] is None  # Older evidence.

    events[1].update(
        generation=2, collected=0, uncollectable=0, thread_name="monitor",
        trigger_stack=[{"file": "/stdlib/json/decoder.py", "line": 353, "function": "raw_decode"}],
    )
    (root / "stages.jsonl").write_text("\n".join(json.dumps(event) for event in events))
    summary, _, _ = summarize(root)
    collection, = summary["phases"]["normal"]["stages"]["python_gc"]["collections"]
    assert collection["collected"] == 0 and collection["thread_name"] == "monitor"
    assert collection["trigger_stack"] == events[1]["trigger_stack"]
    summary["phases"]["normal"].update(
        gpu_clock_steps_hz=[612_000_000, 816_000_000],
        oc3_counter={"first": 16, "last": 17},
    )
    from jetson.benchmark.__main__ import show_summary
    show_summary(summary)
    printed = capsys.readouterr().out
    assert "longest trigger=decoder.py:353 raw_decode, collected=0" in printed
    assert "observed GPU MHz=612.000/816.000; OC3=16->17" in printed


def test_summary_rejects_less_than_scheduled_enrollment_demand(tmp_path):
    root = empty_run(tmp_path / "run", "same")
    result = json.loads((root / "result.json").read_text())
    result["counts"] = {
        "enrollment_requested": 8,
        "enrollment_completed": 8,
    }
    result["expected_enrollment_work"] = {
        "requests": 2,
        "images": 16,
        "by_phase": {"normal": {"requests": 2, "images": 16}},
    }
    (root / "result.json").write_text(json.dumps(result))
    event = {
        "stage": "enrollment_request",
        "phase": "normal",
        "count": 8,
        "requested": 8,
        "completed_embeddings": 8,
        "finished_phase": "normal",
        "timed_out": False,
        "interrupted": False,
        "start": {"wall_ns": 1, "thread_cpu_ns": 1},
        "end": {"wall_ns": 2, "thread_cpu_ns": 2},
    }
    (root / "stages.jsonl").write_text(json.dumps(event))

    summary, _, _ = summarize(root)

    assert "Enrollment: issued 8/16 scheduled image requests" in summary["missing_work"]
    assert "Enrollment: completed 8/16 scheduled images" in summary["missing_work"]
    assert not summary["workload_complete"]


def test_pose_gpu_wait_survives_summary_and_report(tmp_path):
    root = empty_run(tmp_path / "run", "same")
    scenario = json.loads((root / "scenario.json").read_text())
    scenario["phases"][0].update(people=4, viewers=1)
    scenario.update(warmup_seconds=0, phase_seconds=1)
    (root / "scenario.json").write_text(json.dumps(scenario))
    event = {
        "stage": "pose",
        "phase": "normal",
        "count": 2,
        "start": {
            "wall_ns": 1_000_000,
            "thread_cpu_ns": 100_000,
            "process_cpu_ns": 100_000,
            "sched_runqueue_wait_ns": 20_000,
            "voluntary_context_switches": 3,
            "involuntary_context_switches": 1,
        },
        "end": {
            "wall_ns": 11_000_000,
            "thread_cpu_ns": 1_100_000,
            "process_cpu_ns": 2_100_000,
            "sched_runqueue_wait_ns": 120_000,
            "voluntary_context_switches": 4,
            "involuntary_context_switches": 1,
        },
        "gpu_execution_ms": 4.25,
        "gpu_input_wait_ms": 0.5,
        "gpu_completion_wait": {
            "wall_ms": 4.75,
            "thread_cpu_ms": 0.2,
            "off_cpu_ms": 4.55,
        },
        "pose_breakdown_ms": {
            "preprocess": 0.1,
            "inference": 4.5,
            "postprocess": 0.2,
        },
    }
    (root / "stages.jsonl").write_text(json.dumps(event))

    summary = report_run(root, detail=True)
    pose = summary["phases"]["normal"]["stages"]["pose"]
    assert pose["gpu_sample_wall_ms"]["mean"] == 10.0
    assert pose["pose_off_cpu_ms"]["mean"] == 9.0
    assert pose["pose_runqueue_wait_ms"]["mean"] == 0.1
    assert pose["gpu_completion_wait_off_cpu_ms"]["mean"] == 4.55
    assert pose["pose_inference_ms"]["mean"] == 4.5
    assert "Pose wait diagnostic" in (root / "detail.html").read_text(encoding="utf-8")


def test_dispatched_fps_does_not_hide_disabled_camera_inference(tmp_path):
    root = empty_run(tmp_path / "run", "same")
    result = json.loads((root / "result.json").read_text())
    result.update(run_id="benchmark", measurement_start_wall_ns=0)
    (root / "result.json").write_text(json.dumps(result))
    scenario = json.loads((root / "scenario.json").read_text())
    scenario["phase_seconds"] = 30
    (root / "scenario.json").write_text(json.dumps(scenario))
    def sample(at, count):
        return {
        "wall_ns": at + 100_000_000, "status_published_at_ns": at,
        "status_run_id": "benchmark", "phase": "normal", "cpu_percent": 10, "gpu_percent": 10,
        "memory": {"memory_used_bytes": 100}, "streams": {
            "A": {"processed": {"current_2s": 30, "lifetime_count": count}, "detector_signal": {"usable": False}},
            "B": {"processed": {"current_2s": 30, "lifetime_count": count}, "detector_signal": {"usable": True}},
        },
        }
    samples = [sample(-1, 0), sample(1_000_000_000, 100), sample(1_000_000_000, 100), sample(11_000_000_000, 300)]
    (root / "resources.jsonl").write_text("\n".join(json.dumps(row) for row in samples))
    summary, _, _ = summarize(root)
    phase = summary["phases"]["normal"]
    assert phase["processed_fps"]["A"]["mean"] == 30
    assert phase["throughput"]["A"]["fps"] == 20
    assert phase["throughput"]["A"]["frames"] == 200
    assert phase["throughput"]["A"]["observed_seconds"] == 10
    assert phase["throughput"]["A"]["status_samples"] == 2
    assert phase["inference_usable"]["A"]["disabled_samples"] == 4
    assert not phase["coverage"]["inference_enabled_A"]
    assert phase["coverage"]["inference_enabled_B"]
    assert counted_throughput(samples + [sample(20_000_000_000, 1)], "A", 0, 30_000_000_000, "benchmark")["fps"] is None

    (root / "resources.jsonl").write_text(json.dumps({
        "wall_ns": 1, "phase": "normal", "cpu_percent": 10, "gpu_percent": 10,
        "memory": {"memory_used_bytes": 100},
        "streams": {"A": {"detector_signal": None}, "B": {}},
    }))
    phase = summarize(root)[0]["phases"]["normal"]
    assert all(not signal["known"] for signal in phase["inference_usable"].values())
    assert "inference_enabled_A" not in phase["coverage"]


def test_summary_marks_requested_native_yuyv_fallback_as_incomplete(tmp_path):
    root = empty_run(tmp_path / "run", "same")
    result = json.loads((root / "result.json").read_text())
    result.update(run_id="benchmark", measurement_start_wall_ns=0)
    (root / "result.json").write_text(json.dumps(result))
    scenario = json.loads((root / "scenario.json").read_text())
    scenario["phase_seconds"] = 1
    scenario["phases"][0].update(people=0, faces=0, viewers=0, enrollment_images=0)
    (root / "scenario.json").write_text(json.dumps(scenario))

    def sample(at: int, active: bool):
        return {
            "wall_ns": at,
            "status_published_at_ns": at,
            "status_run_id": "benchmark",
            "phase": "normal",
            "cpu_percent": 10,
            "gpu_percent": 10,
            "memory": {"memory_used_bytes": 100},
            "streams": {
                "A": {
                    "processed": {"current_2s": 30, "lifetime_count": 1},
                    "capture_health": {
                        "capture_info": {
                            "native_yuyv_requested": False,
                            "native_yuyv_active": False,
                        }
                    },
                },
                "B": {
                    "processed": {"current_2s": 30, "lifetime_count": 1},
                    "capture_health": {
                        "capture_info": {
                            "native_yuyv_requested": True,
                            "native_yuyv_active": active,
                        }
                    },
                },
            },
        }

    (root / "resources.jsonl").write_text("\n".join(
        json.dumps(row) for row in (sample(100_000_000, False), sample(900_000_000, False))
    ))
    summary = summarize(root)[0]
    phase = summary["phases"]["normal"]

    assert phase["capture_paths"]["B"]["native_yuyv_requested_samples"] == 2
    assert phase["capture_paths"]["B"]["native_yuyv_fallback_samples"] == 2
    assert phase["coverage"]["native_yuyv_B"] is False
    assert "normal: native_yuyv_B did not complete" in summary["missing_work"]
    assert summary["workload_complete"] is False


def test_face_model_activity_does_not_prove_unknown_track_acquisition(tmp_path):
    root = empty_run(tmp_path / "run", "same")
    start = {"wall_ns":100, "thread_cpu_ns":100}
    end = {"wall_ns":400, "thread_cpu_ns":300}
    (root / "stages.jsonl").write_text("\n".join(json.dumps({
        "stage":stage,"phase":"normal","count":amount,
        "start":start,"end":end,
        **({"usable_crop":usable} if usable is not None else {}),
    }) for stage,amount,usable in (
        ("face_crop",1,True),("face_crop",1,False),
        ("pad",1,None),("face_id",1,None),
    )))
    summary, _, _ = summarize(root)
    face = summary["phases"]["normal"]["face_work"]
    assert face["total_crop_attempts"] == 2
    assert face["usable_crop_attempts"] == 1
    assert face["pad_items"] == face["face_id_items"] == 1
    assert face["models_active"] is True


def test_batched_face_crop_summary_counts_attempts_inside_each_interval(tmp_path):
    root = empty_run(tmp_path / "run", "same")
    result = json.loads((root / "result.json").read_text())
    result["measurement_method"] = {
        "stage_trace": "complete",
        "fully_traced_stages": ["face_crop"],
    }
    (root / "result.json").write_text(json.dumps(result))
    marker = {"wall_ns": 100, "thread_cpu_ns": 100}
    events = [
        {
            "stage": "face_crop",
            "phase": "normal",
            "count": 3,
            "start": marker,
            "end": {"wall_ns": 200, "thread_cpu_ns": 150},
            "usable_crop": 2,
        },
        {
            "stage": "face_crop",
            "phase": "normal",
            "count": 2,
            "start": marker,
            "end": {"wall_ns": 220, "thread_cpu_ns": 160},
            "usable_crop": 1,
        },
    ]
    (root / "stages.jsonl").write_text(
        "\n".join(json.dumps(event) for event in events)
    )

    face = summarize(root)[0]["phases"]["normal"]["face_work"]
    assert face["total_crop_attempts"] == 5
    assert face["usable_crop_attempts"] == 3


def test_process_cpu_summary_groups_matching_processes_without_inventing_zeroes():
    summary = process_cpu_summary([
        {
            "process_cpu": [
                {"process":"ffmpeg", "parent_process":"python", "cpu_percent_one_core":31.0},
                {"process":"ffmpeg", "parent_process":"python", "cpu_percent_one_core":29.0},
                {"process":"Xorg", "parent_process":"gdm-x-session", "cpu_percent_one_core":12.0},
            ]
        },
        {
            "process_cpu": [
                {"process":"ffmpeg", "parent_process":"python", "cpu_percent_one_core":70.0},
            ]
        },
    ])

    assert summary[0]["process"] == "ffmpeg"
    assert summary[0]["role"] is None
    assert summary[0]["parent_process"] == "python"
    assert summary[0]["cpu_percent_one_core"]["mean"] == 65.0
    assert summary[0]["cpu_percent_one_core"]["samples"] == 2
    assert summary[0]["instance_count"]["mean"] == 1.5
    assert summary[1]["process"] == "Xorg"
    assert summary[1]["cpu_percent_one_core"]["mean"] == 12.0
    assert summary[1]["cpu_percent_one_core"]["samples"] == 1
    distinct = process_cpu_summary([{"process_cpu": [
        {"pid": 7, "start_ticks": 1, "process": "python", "role": "camera_A", "cpu_percent_one_core": 40},
        {"pid": 8, "start_ticks": 2, "process": "python", "cpu_percent_one_core": 30},
    ]}, {"process_cpu": [
        {"pid": 7, "start_ticks": 3, "process": "python", "role": "camera_A", "cpu_percent_one_core": 50},
    ]}])
    assert [(r["pid"], r["start_ticks"]) for r in distinct] == [(7, 3), (7, 1), (8, 2)]
    assert [r["role"] for r in distinct] == ["camera_A", "camera_A", None]


def test_benchmark_process_roles_uses_owned_worker_pids_without_proc_reads():
    camera_process = SimpleNamespace(pid=101)
    capture = SimpleNamespace(
        _reader_lock=threading.Lock(),
        _reader=SimpleNamespace(_process=camera_process),
    )
    engine = SimpleNamespace(
        streams={"A": SimpleNamespace(capture=capture)},
        passage_worker=SimpleNamespace(_process=SimpleNamespace(pid=202)),
    )

    roles = benchmark.benchmark_process_roles(engine)

    assert roles[os.getpid()] == "engine"
    assert roles[101] == "camera_A"
    assert roles[202] == "passage"


def test_service_cgroup_summary_includes_child_cost_and_missing_is_unknown():
    summary = service_cgroup_summary([
        {"service_cgroups": [
            {"service": "recorder", "unit": "recorder-a.service", "cpu_percent_one_core": 70.0, "memory_mib": 250.0},
            {"service": "terminal", "unit": "smartcampus-terminal.service", "cpu_percent_one_core": 16.0, "memory_mib": 80.0},
        ]},
        {"service_cgroups": [
            {"service": "recorder", "unit": "recorder-a.service", "cpu_percent_one_core": 74.0, "memory_mib": 254.0},
        ]},
    ])

    assert summary[0]["service"] == "recorder"
    assert summary[0]["cpu_percent_one_core"]["mean"] == 72.0
    assert summary[0]["memory_mib"]["mean"] == 252.0
    assert summary[1]["service"] == "terminal"
    assert summary[1]["cpu_percent_one_core"]["samples"] == 1


def test_sampled_report_keeps_call_costs_separate_from_total_work(tmp_path, capsys):
    root = empty_run(tmp_path / "run", "same")
    result = json.loads((root / "result.json").read_text())
    result["measurement_method"] = {
        "stage_trace": "sampled",
        "sample_every_calls": 8,
        "fully_traced_stages": ["detector", "face_id", "pad", "pose"],
    }
    (root / "result.json").write_text(json.dumps(result))
    scenario = json.loads((root / "scenario.json").read_text())
    scenario["phases"][0].update(people=12, viewers=1)
    scenario.update(warmup_seconds=20, phase_seconds=15)
    (root / "scenario.json").write_text(json.dumps(scenario))
    marker = {"wall_ns": 100, "thread_cpu_ns": 100}
    crop_event = {
        "stage": "face_crop",
        "phase": "normal",
        "count": 1,
        "start": marker,
        "end": {"wall_ns": 200, "thread_cpu_ns": 150},
        "usable_crop": True,
    }
    detector_event = {
        "stage": "detector", "phase": "normal", "count": 2,
        "start": {"wall_ns": 1_000_000, "thread_cpu_ns": 100_000,
                  "process_cpu_ns": 100_000},
        "end": {"wall_ns": 11_000_000, "thread_cpu_ns": 2_100_000,
                "process_cpu_ns": 3_100_000},
        "gpu_execution_ms": 3.0, "gpu_input_wait_ms": 0.5,
    }
    (root / "stages.jsonl").write_text(
        "\n".join(json.dumps(event) for event in (crop_event, detector_event))
    )
    (root / "status.jsonl").write_text("\n".join(json.dumps(row) for row in (
        {"wall_ns": 1, "phase": "normal", "process_cpu": [
            {"process": "encoder<1>", "parent_process": "python", "cpu_percent_one_core": 65}
        ]},
        {"wall_ns": 2, "phase": "normal", "process_cpu": []},
    )))

    summary = report_run(root, detail=True)
    assert summary["scenario_timing"] == {
        "warmup_seconds": 20, "phase_seconds": 15, "phase_names": ["normal"],
    }
    face = summary["phases"]["normal"]["face_work"]

    assert face["total_crop_attempts"] is None
    assert face["usable_crop_attempts"] is None
    assert face["crop_interval_samples"] == 1
    assert face["usable_crop_samples"] == 1
    detector = summary["phases"]["normal"]["stages"]["detector"]
    assert detector["wall_ms"]["mean"] == 10.0
    assert detector["thread_cpu_ms"]["mean"] == 2.0
    assert detector["off_cpu_ms"]["mean"] == 8.0
    from jetson.benchmark.__main__ import show_summary
    show_summary(summary)
    compact = capsys.readouterr().out
    assert "detector=2.000/10.000 ms [1/1 full]" in compact
    assert "face_crop=0.000/0.000 ms [?/1 sampled]" in compact
    assert "service CPU: ?" in compact
    assert f"{root}/summary.json" in compact
    assert "Nested stages overlap; do not add them" in compact
    assert "| published_rolling_rate |" in compact
    process = summary["phases"]["normal"]["process_cpu_percent_one_core"][0]
    assert process["cpu_percent_one_core"]["mean"] == 65.0
    assert process["cpu_percent_one_core"]["samples"] == 1
    report = (root / "detail.html").read_text(encoding="utf-8")
    assert "encoder&lt;1&gt;" in report
    assert "Mean off-CPU ms/call" in report
    assert "Detector wait diagnostic" in report

    assert "1 phases; 15 seconds per phase; 20 seconds warmup" in report
    # Earlier runs stored slow status in resource rows. Rebuilding their
    # report must retain measured CPU instead of turning it into missing data.
    legacy_rows = [json.loads(line) for line in (root / "status.jsonl").read_text().splitlines()]
    (root / "status.jsonl").unlink()
    for index, row in enumerate(legacy_rows):
        row.update(cpu_percent=10, gpu_percent=20,
                   memory={"memory_used_bytes": 100, "memory_total_bytes": 200},
                   global_stages={"recording_prepare_ms": {"current_2s": 3 + index * 2}})
    (root / "resources.jsonl").write_text("\n".join(json.dumps(row) for row in legacy_rows))
    legacy = report_run(root)["phases"]["normal"]
    assert legacy["process_cpu_percent_one_core"][0] == process
    assert legacy["recording_prepare_current_2s_ms"]["mean"] == 4.0


def test_stopped_report_leads_with_cause_and_keeps_full_warning_evidence(tmp_path, capsys):
    from jetson.benchmark.__main__ import show_summary

    root = empty_run(tmp_path / "run", "same")
    result = json.loads((root / "result.json").read_text())
    error = "RuntimeError: hardware protection stopped the run"
    result["error"] = error
    (root / "result.json").write_text(json.dumps(result))
    scenario = json.loads((root / "scenario.json").read_text())
    scenario["phases"][0].update(people=4, viewers=1)
    (root / "scenario.json").write_text(json.dumps(scenario))

    summary = report_run(root)
    show_summary(summary)
    output = capsys.readouterr().out
    assert summary["error"] == error
    assert output.index(f"Error: {error}") < output.index("Checks:")
    assert f"Missing work: {len(summary['missing_work'])} recorded" in output
    assert "more in summary.json" in output
    saved = json.loads((root / "summary.json").read_text())
    assert saved["missing_work"] == summary["missing_work"]
    assert error in saved["missing_work"]


def test_named_benchmark_output_stays_with_owner(tmp_path):
    from jetson.benchmark.__main__ import BENCHMARK_OUTPUT_DIR, _output_root

    assert _output_root(None, "default-run") == BENCHMARK_OUTPUT_DIR / "default-run"
    assert _output_root(Path("named-run"), "unused") == BENCHMARK_OUTPUT_DIR / "named-run"
    assert _output_root(Path("tmp/explicit-run"), "unused") == Path("tmp/explicit-run")
    explicit_absolute = tmp_path / "absolute-run"
    assert _output_root(explicit_absolute, "unused") == explicit_absolute


def test_report_keeps_per_track_recognition_progress_separate_from_model_counts(tmp_path):
    root = empty_run(tmp_path / "run", "same")
    (root / "status.jsonl").write_text("\n".join(json.dumps(row) for row in (
        {
            "wall_ns": 1,
            "phase": "normal",
            "streams": {
                "A": {
                    "recognition_progress": {
                        "oldest_queue_age_ms": 180.0,
                        "oldest_unadmitted_age_ms": 250.0,
                        "recent_retirements": [],
                        "tracks": [{
                            "track_id": 7,
                            "is_known": False,
                            "first_seen_frame_index": 10,
                            "first_eligible_frame_index": 11,
                            "first_admitted_frame_index": None,
                            "face_work_age_ms": 250.0,
                            "pad_frame_index": None,
                            "match_frame_index": None,
                            "admission_rejections": 2,
                        }],
                    },
                },
            },
        },
        {
            "wall_ns": 2,
            "phase": "normal",
            "streams": {
                "A": {
                    "recognition_progress": {
                        "oldest_queue_age_ms": 40.0,
                        "oldest_unadmitted_age_ms": None,
                        "recent_retirements": [],
                        "tracks": [{
                            "track_id": 7,
                            "is_known": False,
                            "first_seen_frame_index": 10,
                            "first_eligible_frame_index": 11,
                            "first_admitted_frame_index": 14,
                            "face_work_age_ms": 40.0,
                            "pad_frame_index": 14,
                            "match_frame_index": 14,
                            "admission_rejections": 2,
                        }],
                    },
                },
            },
        },
    )), encoding="utf-8")

    summary, _, _ = summarize(root)
    progress = summary["phases"]["normal"]["recognition_progress"]

    assert progress["eligible_tracks"] == 1
    assert progress["admitted_tracks"] == 1
    assert progress["eligible_without_admission"] == 0
    assert progress["pad_completed_tracks"] == 1
    assert progress["identity_completed_tracks"] == 1
    assert progress["tracks_with_admission_rejection"] == 1
    assert progress["oldest_unadmitted_age_ms"]["max"] == 250.0
    assert progress["max_track_work_age_ms"]["max"] == 250.0


def test_report_keeps_reused_tracker_ids_as_separate_lifetimes(tmp_path):
    root = empty_run(tmp_path / "run", "same")
    rows = []
    for wall_ns, first_seen in ((1, 10), (2, 90)):
        rows.append({
            "wall_ns": wall_ns,
            "phase": "normal",
            "streams": {
                "A": {
                    "recognition_progress": {
                        "oldest_queue_age_ms": None,
                        "oldest_unadmitted_age_ms": None,
                        "recent_retirements": [],
                        "tracks": [{
                            "track_id": 7,
                            "is_known": False,
                            "first_seen_frame_index": first_seen,
                            "first_eligible_frame_index": first_seen + 1,
                            "first_admitted_frame_index": first_seen + 2,
                            "face_work_age_ms": 10.0,
                            "pad_frame_index": first_seen + 2,
                            "match_frame_index": first_seen + 2,
                            "admission_rejections": 0,
                        }],
                    },
                },
            },
        })
    (root / "status.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
    )

    summary, _, _ = summarize(root)
    progress = summary["phases"]["normal"]["recognition_progress"]

    assert progress["tracks_observed"] == 2
    assert progress["eligible_tracks"] == 2
    assert progress["admitted_tracks"] == 2
    assert progress["pad_completed_tracks"] == 2
    assert progress["identity_completed_tracks"] == 2


def test_report_rejects_camera_stall_and_another_engine(tmp_path):
    root = empty_run(tmp_path/"run","same")
    result = json.loads((root/"result.json").read_text())
    result["run_id"] = "benchmark"
    (root/"result.json").write_text(json.dumps(result))
    resources = [{"wall_ns":index,"phase":"normal","cpu_percent":10,"gpu_percent":20,
                  "memory":{"memory_used_bytes":1},"status_run_id":owner,
                  "passage":{"inference_total":index,"worker":{"lag_ms":{"current_2s":7}}},
                  "streams":{"A":{"processed":{"current_2s":rate}, "capture_health":{
                      "capture":{"current_2s":15},
                      "capture_freshness":{"current_delivered_fps":30,"current_unique_fps":29.5}}},
                      "B":{"processed":{"current_2s":30}}}}
                 for index,owner,rate in ((1,"benchmark",30),(2,"pilot",0))]
    (root/"resources.jsonl").unlink()
    with gzip.open(root/"resources.jsonl.gz", "wt", encoding="utf-8") as handle:
        handle.write("\n".join(map(json.dumps,resources)))
    summary,_,_ = summarize(root)
    assert not summary["phases"]["normal"]["coverage"]["camera_A"]
    assert not summary["phases"]["normal"]["coverage"]["engine_owner"]
    assert summary["phases"]["normal"]["capture_fps"]["A"]["mean"] == 30
    assert summary["phases"]["normal"]["unique_frame_fps"]["A"]["mean"] == 29.5
    assert summary["phases"]["normal"]["prepared_fps"]["A"]["mean"] == 15
    assert summary["phases"]["normal"]["capture_fps"]["B"]["mean"] is None
    assert summary["phases"]["normal"]["coverage"]["passage"]
    assert summary["phases"]["normal"]["passage_inferences"] == 1
    assert summary["sampler_cpu_ms"]["mean"] is None  # Historical runs did not measure monitor cost.
    for row in resources:
        row["sampler_cost_previous"] = {"thread_cpu_ms":0.7,"wall_ms":1.1}
    (root/"resources.jsonl.gz").unlink()
    (root/"resources.jsonl").write_text("\n".join(map(json.dumps,resources)))
    summary,_,_ = summarize(root)
    assert summary["sampler_cpu_ms"]["mean"] == 0.7
    assert summary["phases"]["normal"]["sampler_wall_ms"]["mean"] == 1.1
    for row in resources:
        row["passage"]["inference_total"] = 1
    (root/"resources.jsonl").unlink()
    with gzip.open(root/"resources.jsonl.gz", "wt", encoding="utf-8") as handle:
        handle.write("\n".join(map(json.dumps,resources)))
    summary,_,_ = summarize(root)
    assert not summary["phases"]["normal"]["coverage"]["passage"]


def test_fast_resource_samples_join_slow_status_without_faking_device_data(tmp_path):
    root = empty_run(tmp_path/"run", "same")
    times = (1_000_000_000, 1_100_000_000, 1_200_000_000, 1_300_000_000)
    (root/"resources.jsonl").write_text("\n".join(json.dumps({
        "wall_ns": at, "phase": "normal", "cpu_percent": i * 10,
        "gpu_percent": i * 20,
        "memory": {"memory_used_bytes": 100 + i, "memory_total_bytes": 200},
        "sampler_cost_previous": {"thread_cpu_ms": 0.2, "wall_ms": 0.3},
    }) for i, at in enumerate(times)))
    (root/"status.jsonl").write_text("\n".join(json.dumps({
        "wall_ns": at, "phase": "normal", "status_run_id": "benchmark",
        "status_sampler_cost_previous": {
            "thread_cpu_ms": 3.0, "wall_ms": 5.0,
        },
        "streams": {"A": {"processed": {"current_2s": fps}}},
        "global_stages": {"recording_prepare_ms": {"current_2s": recording_prepare}},
        "clocks": {"gpu_clock_hz":612000000 if fps == 27 else 918000000,
                   "cpu_clock_khz":1200000 if fps == 27 else 1600000, "cpu_max_khz":1600000},
        "thermal": {"oc3_count":1 if fps == 27 else 2,
                    "cpu_temp_c":45 if fps == 27 else 47, "gpu_temp_c":44},
        "performance": {"performance_oc3_fallback_mhz":612 if fps == 27 else None},
        "recorder": {"effective_fps": 2},
    }) for at, fps, recording_prepare in (
        (1_050_000_000, 27, 1.2),
        (1_250_000_000, 28, 2.4),
    )))

    resources, status = resource_rows(root)
    assert len(resources) == 4 and len(status) == 2
    assert "streams" not in resources[0]
    assert [row.get("streams", {}).get("A", {}).get("processed", {}).get("current_2s")
            for row in resources] == [None, 27, 27, 28]
    assert [row["gpu_percent"] for row in resources] == [0, 20, 40, 60]
    assert all("status_sampler_cost_previous" not in row for row in resources)
    assert [row.get("performance", {}).get("performance_oc3_fallback_mhz")
            for row in resources] == [None, 612, 612, None]
    summary, _, _ = summarize(root)
    assert summary["sampling_schema_version"] == 2
    assert summary["status_sample_count"] == 2
    assert summary["sampler_cpu_ms"]["mean"] == pytest.approx(0.2)
    assert summary["status_sampler_cpu_ms"]["mean"] == pytest.approx(3.0)
    assert summary["phases"]["normal"]["recording_prepare_current_2s_ms"]["mean"] == pytest.approx(1.8)
    assert summary["phases"]["normal"]["gpu_clock_steps_hz"] == [612000000, 918000000]
    assert summary["phases"]["normal"]["cpu_clock_khz"]["mean"] == 1400000
    assert summary["phases"]["normal"]["cpu_clock_khz"]["samples"] == 2
    assert summary["phases"]["normal"]["cpu_max_steps_khz"] == [1600000]
    assert summary["phases"]["normal"]["emc_clock_steps_hz"] == []
    assert summary["phases"]["normal"]["cpu_temp_c"]["mean"] == 46
    assert summary["phases"]["normal"]["gpu_temp_c"]["samples"] == 2
    assert summary["phases"]["normal"]["oc3_counter"] == {"first":1, "last":2}
    comparison = compare_runs(root, root)
    assert comparison["candidate_minus_reference"]["normal"]["cpu_clock_khz"] == 0
    assert comparison["candidate_minus_reference"]["normal"]["cpu_temp_c"] == 0
    assert comparison["clock_note"] is None

    # Prefer the counter already read by the fast loop over stale slow status.
    fast = [json.loads(line) for line in (root/"resources.jsonl").read_text().splitlines()]
    for row, count in zip(fast, (3, 3, 4, 4)):
        row["oc3_count"] = count
    (root/"resources.jsonl").write_text("\n".join(map(json.dumps, fast)))
    summary, _, _ = summarize(root)
    assert summary["phases"]["normal"]["oc3_counter"] == {"first":3, "last":4}


def test_sampler_method_change_is_not_reported_as_a_pipeline_fps_win(tmp_path):
    old = empty_run(tmp_path / "old", "same")
    new = empty_run(tmp_path / "new", "same")
    (new / "status.jsonl").write_text("")
    result = json.loads((new / "result.json").read_text())
    result["sampling_schema_version"] = 2
    (new / "result.json").write_text(json.dumps(result))
    comparison = compare_runs(old, new)
    assert comparison["comparable"] is False
    assert comparison["changed_inputs"]["sampling_schema_version"] == {
        "reference": 1, "candidate": 2,
    }
    assert any("sampling methods differ" in reason for reason in comparison["reasons"])


def test_new_run_requires_recovery_of_interrupted_service_state(tmp_path,monkeypatch):
    monkeypatch.setattr(benchmark.Path,"home",lambda:tmp_path)
    monkeypatch.setitem(sys.modules,"fcntl",SimpleNamespace(flock=lambda *_:None,LOCK_EX=1,LOCK_NB=2))
    previous = tmp_path/"previous"
    previous.mkdir()
    state = previous/"services.json"
    state.write_text('{"restored":false}')
    with benchmark.device_lock(previous):
        pass
    with pytest.raises(RuntimeError,match="needs recovery"):
        with benchmark.device_lock(tmp_path/"next"):
            pytest.fail("Interrupted run was ignored")
    state.write_text('{"restored":true}')
    with benchmark.device_lock(tmp_path/"next"):
        pass


@pytest.mark.parametrize("foreign_client", [False, True])
def test_recovery_stops_transient_clients_before_restoring_pilot(tmp_path, monkeypatch, foreign_client):
    clients = [f"smartcampus-benchmark-{kind}-abcdef012345.service" for kind in ("recorder", "remote")]
    state = {"pid": 123, "boot_id": "test-boot", "active": benchmark.UNITS,
             "restored": False, "client_units": clients if not foreign_client else ["unrelated.service"]}
    (tmp_path / "services.json").write_text(json.dumps(state))
    active = set(clients)
    calls = []
    read_text = benchmark.Path.read_text

    def read(path, *args, **kwargs):
        if path.as_posix() == "/proc/sys/kernel/random/boot_id":
            return "test-boot"
        return read_text(path, *args, **kwargs)

    def systemctl(args, **kwargs):
        action = args[2]
        if action == "is-active":
            return SimpleNamespace(returncode=0 if args[-1] in active else 3)
        calls.append((action, args[3:]))
        if action == "start":
            assert not active.intersection(clients)
            active.update(args[3:])
        else:
            active.difference_update(args[3:])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(benchmark.Path, "read_text", read)
    monkeypatch.setattr(benchmark, "process_identity", lambda _: None)
    monkeypatch.setattr(benchmark.os, "killpg", lambda *_: None, raising=False)
    monkeypatch.setattr(benchmark.signal, "SIGKILL", 9, raising=False)
    monkeypatch.setattr(benchmark.time, "sleep", lambda _: None)
    monkeypatch.setattr(benchmark.subprocess, "run", systemctl)
    if foreign_client:
        with pytest.raises(ValueError, match="unknown benchmark client"):
            benchmark.recover(tmp_path)
        assert calls == []
    else:
        benchmark.recover(tmp_path)
        assert active == set(benchmark.UNITS)
        assert json.loads((tmp_path / "services.json").read_text())["restored"]


def test_recording_rate_uses_written_pairs_and_keeps_missing_video_unknown(tmp_path):
    root = empty_run(tmp_path/"run","same")
    result = json.loads((root/"result.json").read_text())
    result.update(run_id="benchmark",measurement_start_wall_ns=1_000_000_000)
    (root/"result.json").write_text(json.dumps(result))
    scenario = json.loads((root/"scenario.json").read_text())
    scenario["phase_seconds"] = 2
    (root/"scenario.json").write_text(json.dumps(scenario))
    session = root/"recordings"/"session"
    session.mkdir(parents=True)
    (session/"manifest.json").write_text(json.dumps({
        "dropped_pairs":1,
        "writer_queue_pressure":{"capacity":8,"high_watermark":8,"full_events":1},
        "timing":{
        "index_file":"timing.jsonl","anchor":{"monotonic_ns":"1000000000"}}}))
    (session/"timing.jsonl").write_text("\n".join(json.dumps({"engine_run_id":owner,
        "recorded_monotonic_offset_ms":offset,
        "dispatch_id":f"{owner}:{offset}",
        "cameras":{slot:{"frame_key":f"{owner}:{slot}:{offset}"} for slot in ("A","B")}}) for owner,offset in
        (("benchmark",100),("benchmark",1100),("pilot",1500),("benchmark",2100))))
    events = [{"stage":stage,"phase":"normal","count":1,
               "start":{"wall_ns":1,"thread_cpu_ns":1},
               "end":{"wall_ns":2,"thread_cpu_ns":2}} for stage in ("detector","pose")]
    events += [{"stage":"model_batch","phase":"normal","count":2,
                "dispatch_id":f"benchmark:{offset}",
                "frame_ids":[f"benchmark:{slot}:{offset}" for slot in ("A","B")],
                "start":{"wall_ns":1,"thread_cpu_ns":1},
                "end":{"wall_ns":2,"thread_cpu_ns":2}} for offset in (100,1100,2100)]
    # Output may arrive after the source phase; repeated viewers share one ID.
    events += [{"stage":"preview_delivery","phase":"recovery","count":1,
                "slot":slot,"frame_index":100,"viewer":viewer,
                "start":{"wall_ns":3,"thread_cpu_ns":2},
                "end":{"wall_ns":3,"thread_cpu_ns":2}}
               for slot in ("A","B") for viewer in (0,1)]
    (root/"stages.jsonl").write_text("\n".join(map(json.dumps,events)))
    for slot in ("a","b"):
        (session/f"camera_{slot}.mp4").write_bytes(b"saved")
    manifest = json.loads((session/"manifest.json").read_text())
    manifest["state"] = "complete"
    (session/"manifest.json").write_text(json.dumps(manifest))
    (session/"recording.complete").touch()
    summary,_,saved_events = summarize(root)
    assert saved_events == events
    assert summary["phases"]["normal"]["recording_written_pairs"] == 2
    assert summary["phases"]["normal"]["recording_written_fps"] == 1
    links = summary["phases"]["normal"]["frame_links"]
    assert links["dispatched_frame_keys"] == 6
    assert links["preview_received_frame_keys"] == 2
    assert links["recorded_frame_keys"] == 6
    assert links["recorded_dispatches"] == 3
    assert links["completed_recorded_frame_keys"] == 6
    assert links["completed_recorded_dispatches"] == 3
    assert summary["recording_complete_sessions"] == 1
    assert summary["recording_unsealed_sessions"] == 0
    assert summary["phases"]["normal"]["recording_pair_gap_ms"]["max"] == 1000
    assert summary["recording_dropped_pairs"] == 1
    assert summary["recording_queue_pressure"] == {
        "sessions": [{
            "session": "session",
            "capacity": 8,
            "high_watermark": 8,
            "full_events": 1,
        }],
        "unknown_sessions": 0,
        "max_fill_ratio": 1.0,
        "full_events": 1,
    }
    assert "Recording: 1 dropped pair(s)" in summary["missing_work"]
    assert not summary["coverage_complete"]
    manifest = json.loads((session/"manifest.json").read_text())
    manifest.update(state="failed",error="encoder stopped before final flush")
    (session/"manifest.json").write_text(json.dumps(manifest))
    summary,_,_ = summarize(root)
    assert summary["recording_written_pairs"] == 3
    assert summary["recording_complete_sessions"] == 0
    assert summary["recording_unsealed_sessions"] == 1
    assert summary["phases"]["normal"]["frame_links"]["completed_recorded_frame_keys"] is None
    assert summary["recording_failures"] == [{"session":"session","error":"encoder stopped before final flush"}]
    assert "Recording: session: encoder stopped before final flush" in summary["missing_work"]
    manifest = json.loads((session/"manifest.json").read_text())
    manifest.pop("writer_queue_pressure")
    manifest["state"] = "complete"
    manifest["error"] = None
    (session/"manifest.json").write_text(json.dumps(manifest))
    summary,_,_ = summarize(root)
    assert summary["recording_queue_pressure"] == {
        "sessions": [],
        "unknown_sessions": 1,
        "max_fill_ratio": None,
        "full_events": 0,
    }
    (session/"camera_b.mp4").unlink()
    summary,_,_ = summarize(root)
    assert summary["recording_written_pairs"] == 0
    assert not summary["coverage_complete"]


def test_recording_workload_requires_declared_mode_and_full_rate() -> None:
    def sample(mode: str, effective_fps: float) -> dict:
        return {
            "recorder": {
                "mode": mode,
                "effective_fps": effective_fps,
                "settings": {"background_fps": 2.0, "event_fps": 15.0},
            }
        }

    assert recording_mode_coverage([sample("event", 15.0)], "event")["covered"]
    assert recording_mode_coverage([sample("background", 2.0)], "background")["covered"]
    assert not recording_mode_coverage([sample("background", 2.0)], "event")["covered"]
    assert not recording_mode_coverage([sample("event", 5.0)], "event")["covered"]
    assert not recording_mode_coverage([], "event")["covered"]


def test_recording_workload_allows_one_visible_phase_transition_sample() -> None:
    def sample(mode: str, effective_fps: float) -> dict:
        return {
            "recorder": {
                "mode": mode,
                "effective_fps": effective_fps,
                "settings": {"background_fps": 2.0, "event_fps": 15.0},
            }
        }

    coverage = recording_mode_coverage(
        [sample("background", 2.0), sample("event", 15.0), sample("event", 15.0)],
        "event",
    )
    assert coverage == {
        "covered": True,
        "transition_samples": 1,
        "transition_seconds": None,
        "transition_basis": "legacy_sample_count",
    }
    assert not recording_mode_coverage(
        [sample("background", 2.0), sample("background", 2.0), sample("event", 15.0)],
        "event",
    )["covered"]
    assert not recording_mode_coverage(
        [sample("event", 15.0), sample("event", 5.0)],
        "event",
    )["covered"]


def test_recording_workload_uses_elapsed_transition_time_when_phase_start_known() -> None:
    def sample(
        at_seconds: float,
        mode: str,
        effective_fps: float,
        session_age_seconds: float | None = None,
    ) -> dict:
        return {
            "wall_ns": int(at_seconds * 1e9),
            "recorder": {
                "mode": mode,
                "effective_fps": effective_fps,
                "session_age_seconds": session_age_seconds,
                "settings": {"background_fps": 2.0, "event_fps": 15.0},
            },
        }

    coverage = recording_mode_coverage(
        [
            sample(10.2, "background", 2.0),
            sample(11.2, "background", 2.0),
            sample(12.3, "event", 15.0, 0.95),
            sample(13.3, "event", 15.0, 1.95),
        ],
        "event",
        phase_start_ns=int(10.0e9),
    )
    assert coverage["covered"]
    assert coverage["transition_samples"] == 2
    assert coverage["transition_seconds"] == pytest.approx(1.35)
    assert coverage["transition_basis"] == "session_age_at_observation"

    stale = sample(13.8, "event", 15.0, 0.95)
    stale["recorder"]["age_seconds"] = 1.5
    coverage = recording_mode_coverage([stale], "event", phase_start_ns=int(10e9))
    assert coverage["covered"]
    assert coverage["transition_seconds"] == pytest.approx(1.35)
    assert coverage["transition_basis"] == "session_age_and_status_age_estimate"
    stale["recorder"]["session_started_at_monotonic_ns"] = int(11.35e9)
    stale["recorder"]["age_seconds"] = 0  # Poll/status age cannot move a source timestamp.
    coverage = recording_mode_coverage([stale], "event", phase_start_ns=int(10e9))
    assert coverage["transition_seconds"] == pytest.approx(1.35)
    assert coverage["transition_basis"] == "session_start_monotonic"

    too_slow = recording_mode_coverage(
        [
            sample(10.2, "background", 2.0),
            sample(13.0, "event", 15.0, 0.5),
        ],
        "event",
        phase_start_ns=int(10.0e9),
    )
    assert not too_slow["covered"]


@pytest.mark.parametrize("lcd_viewers", [0, 2])
def test_preview_coverage_requires_each_viewer_and_keeps_older_runs_unknown(tmp_path, lcd_viewers):
    root = empty_run(tmp_path/"run","same")
    result = json.loads((root/"result.json").read_text())
    result.update(viewer_delivery_trace=True,client_failure_trace=True,measurement_start_wall_ns=1_000_000_000)
    (root/"result.json").write_text(json.dumps(result))
    scenario = json.loads((root/"scenario.json").read_text())
    scenario["phase_seconds"] = 2
    scenario["phases"][0]["viewers"] = 2
    if lcd_viewers:
        scenario["phases"][0]["lcd_viewers"] = lcd_viewers
    (root/"scenario.json").write_text(json.dumps(scenario))
    events = []
    for slot in (("A", "B", "TERMINAL") if lcd_viewers else ("A", "B")):
        for viewer in range(2):
            for at in (1_100_000_000,1_600_000_000,2_100_000_000):
                marker = {"wall_ns":at,"thread_cpu_ns":0}
                events.append({"stage":"preview_delivery","phase":"normal","slot":slot,"viewer":viewer,
                               "bytes":100,"source_age_ms":25,"start":marker,"end":marker,
                               "count":15 if (slot, viewer) == ("A", 0) else 1})
    for phase_name, at in (("warmup",900_000_000),("normal",1_500_000_000),("normal",3_500_000_000)):
        marker = {"wall_ns":at,"thread_cpu_ns":0}
        events.append({"stage":"client_failure","phase":phase_name,"client":"status",
                       "error":"URLError","start":marker,"end":marker,"count":1})
    if lcd_viewers:
        for at, on in ((900_000_000, True), (1_100_000_000, True), (2_100_000_000, False)):
            marker = {"wall_ns": at, "thread_cpu_ns": 0}
            events.append({"stage": "display_power_sample", "phase": "normal",
                           "start": marker, "end": marker, "count": 1,
                           "display_power": {"mode": "auto", "on": on}})
    (root/"stages.jsonl").write_text("\n".join(map(json.dumps,events)))
    summary,_,_ = summarize(root)
    phase = summary["phases"]["normal"]
    assert all(phase["coverage"][f"preview_{slot}_{viewer}"] for slot in ("A","B") for viewer in range(2))
    assert phase["client_failures"] == {"preview":0,"status":1,"attendance":0, **({"display": 0} if lcd_viewers else {})}
    assert summary["client_failures_outside_measured_phases"] == {
        "total": 2,
        "by_client": {"preview": 0, "status": 2, "attendance": 0, **({"display": 0} if lcd_viewers else {})},
        "by_error": {"URLError": 2},
        "by_phase_label": {"normal": 1, "warmup": 1},
        "scope": (
            "Client failures outside scored phase windows (normally startup/warmup or teardown). "
            "They are kept separate from per-phase client_failures and do not imply measured-phase instability."
        ),
    }
    assert phase["preview"]["A_0"]["frames"] == 45
    assert phase["preview"]["A_0"]["packets"] == 3
    assert phase["preview"]["A_0"]["fps"] == 22.5
    assert phase["preview"]["A_0"]["bytes"] == 300
    assert phase["preview"]["A_0"]["gap_ms"]["max"] == 900  # Includes the phase end.
    assert phase["preview"]["A_0"]["source_age_ms"]["mean"] == 25
    if lcd_viewers:
        assert phase["display_power"] == {
            "samples": 2, "on_samples": 1, "off_samples": 1,
            "unknown_samples": 0, "modes": {"auto": 2},
        }
        assert phase["coverage"]["preview_TERMINAL_1"]
        assert phase["preview"]["TERMINAL_1"]["fps"] == 1.5
        events = [event for event in events if (event.get("slot"), event.get("viewer")) != ("TERMINAL", 1)]
        (root/"stages.jsonl").write_text("\n".join(map(json.dumps, events)))
        summary, _, _ = summarize(root)
        assert not summary["phases"]["normal"]["coverage"]["preview_TERMINAL_1"]
        assert "normal: preview_TERMINAL_1 did not complete" in summary["missing_work"]
    events = [event for event in events if (event.get("slot"),event.get("viewer")) != ("B",1)]
    (root/"stages.jsonl").write_text("\n".join(map(json.dumps,events)))
    summary,_,_ = summarize(root)
    assert not summary["phases"]["normal"]["coverage"]["preview_B_1"]
    result.pop("viewer_delivery_trace")
    result.pop("client_failure_trace")
    (root/"result.json").write_text(json.dumps(result))
    summary,_,_ = summarize(root)
    assert summary["phases"]["normal"]["preview"]["B_1"]["frames"] is None
    assert "preview_B_1" not in summary["phases"]["normal"]["coverage"]
    assert summary["phases"]["normal"]["client_failures"] is None


def test_oc3_guard_detects_increase_and_missing_counter(tmp_path):
    from jetson.benchmark import run as benchmark
    import pytest

    paths = (tmp_path / "oc3_a", tmp_path / "oc3_b")
    paths[0].write_text("24\n")
    paths[1].write_text("36\n")
    assert benchmark.check_oc3_increase(60, benchmark.read_oc3_counters(paths)) == 60
    paths[1].write_text("37\n")
    with pytest.raises(RuntimeError, match="60 -> 61"):
        benchmark.check_oc3_increase(60, benchmark.read_oc3_counters(paths))
    assert benchmark.check_oc3_increase(
        60,
        benchmark.read_oc3_counters(paths),
        allow_increase=True,
    ) == 61
    with pytest.raises(RuntimeError, match="unavailable"):
        benchmark.read_oc3_counters(())
    paths[1].write_text("unreadable")
    with pytest.raises(RuntimeError, match="unavailable"):
        benchmark.read_oc3_counters(paths)


def test_oc3_monitor_fails_closed_before_workload(tmp_path, monkeypatch):
    import threading
    from types import SimpleNamespace
    from jetson.benchmark import run as benchmark
    from jetson.deploy import soak
    from pipeline.runtime import system_resources

    monkeypatch.setattr(soak, "_process_cpu_snapshot", lambda: {})
    monkeypatch.setattr(system_resources, "jetson_thermal_snapshot", lambda: {"oc3_count": None})
    stopped = []
    stop = threading.Event()
    errors = []
    engine = SimpleNamespace(request_stop=lambda: stopped.append(True))
    benchmark.monitor(engine, SimpleNamespace(), SimpleNamespace(), tmp_path, 0, stop, [], errors)
    assert stopped == [True]
    assert stop.is_set()
    assert len(errors) == 1 and "counter unavailable" in errors[0]


@pytest.mark.parametrize("allow_increase", [False, True])
def test_oc3_monitor_applies_stress_policy_during_initial_read(tmp_path, monkeypatch, allow_increase):
    from jetson.deploy import soak
    from pipeline.runtime import system_resources

    monkeypatch.setattr(soak, "_process_cpu_snapshot", lambda: {})
    monkeypatch.setattr(system_resources, "jetson_thermal_snapshot", lambda: {"oc3_count": 60})
    stop = threading.Event()
    def read_counters(_paths):
        stop.set()  # Finish immediately after the startup counter check.
        return 61
    monkeypatch.setattr(benchmark, "read_oc3_counters", read_counters)
    stopped, errors = [], []
    engine = SimpleNamespace(request_stop=lambda: stopped.append(True))

    benchmark.monitor(
        engine, SimpleNamespace(), SimpleNamespace(), tmp_path, 0,
        stop, [], errors, allow_oc3_fallback=allow_increase,
    )

    if allow_increase:
        assert not errors and not stopped
    else:
        assert stopped == [True]
        assert len(errors) == 1 and "60 -> 61" in errors[0]


def test_busy_scene_geometry_triggers_production_bottom_contact() -> None:
    import numpy as np
    from types import SimpleNamespace

    from jetson.benchmark.run import Scene
    from pipeline.runtime.engine import _update_person_activity
    from pipeline.tracking.tracker import (
        BatchedTrackResult,
        split_prepared_end2end_rows,
    )

    definition = {
        "seed": 20261007,
        "warmup_seconds": 1.0,
        "phase_seconds": 1.0,
        "phases": [
            {
                "name": "busy",
                "people": 12,
                "faces": 6,
                "enrollment_images": 0,
                "viewers": 1,
            }
        ],
    }
    scene = Scene(definition, SimpleNamespace())
    normal = {**definition["phases"][0], "name": "normal", "people": 4, "faces": 2}
    short = {**definition, "phases": [normal, definition["phases"][0]]}
    assert Scene(short, SimpleNamespace()).phase()["people"] == 4
    assert scene.phase()["people"] == 12  # No named normal phase: warm the first phase.
    boxes, _points = scene.geometry((384, 640), 12, 6)
    raw = np.zeros((300, 6), dtype=np.float32)
    raw[: len(boxes), :4] = boxes
    raw[: len(boxes), 4] = 0.95
    people, _auxiliary = split_prepared_end2end_rows(
        raw,
        confidence=0.18,
        person_confidence=0.05,
        person_iou=0.78,
    )
    result = BatchedTrackResult(
        person_tracks=[],
        detector_imgsz=(384, 640),
        detection_rows=people,
        detection_frame_shape=(384, 640),
    )
    stream = SimpleNamespace(last_bottom_contact_at_ns=0)
    packet = SimpleNamespace(
        frame=np.zeros((1080, 1920, 3), dtype=np.uint8),
        captured_at=12.5,
    )

    _update_person_activity(stream, packet, result)

    assert stream.last_bottom_contact_at_ns == 12_500_000_000


def test_detector_scene_does_not_build_pose_keypoints(monkeypatch):
    import numpy as np
    definition = {"seed": 12, "warmup_seconds": 1, "phase_seconds": 1,
                  "phases": [{"name": "normal", "people": 12, "faces": 6}]}
    scene = benchmark.Scene(definition, SimpleNamespace())
    monkeypatch.setattr(benchmark.time, "monotonic", lambda: 10.0)
    boxes, expected_points = scene.geometry((384, 640), 12, 6)
    detector_boxes, points = scene.geometry((384, 640), 12, 6, keypoints=False)
    np.testing.assert_array_equal(boxes, detector_boxes)
    assert points is None
    scene.model_inputs.frames = [np.zeros((384, 640, 3), dtype=np.uint8)]
    for width in (6, 57):
        rows = np.empty((50, width), dtype=np.float32)
        scene.model_rows((None, [rows]))
        np.testing.assert_array_equal(rows[:12, :4], boxes)
        assert not rows[12:].any()
        if width == 57:
            np.testing.assert_array_equal(rows[:12, 6:].reshape(12, 17, 3), expected_points)


def test_capture_loss_counter_delta_uses_phase_endpoints() -> None:
    from jetson.benchmark.report import counter_delta

    rows = [
        {"streams": {"A": {"capture_health": {
            "capture_sequence_missing_total": missing,
            "replacements": replaced,
            "ring_no_free_slots": replaced * 2,
        }}}}
        for missing, replaced in ((8, 20), (8, 22), (11, 24))
    ]
    assert counter_delta(rows, "A", "capture_sequence_missing_total") == 3
    assert counter_delta(rows, "A", "replacements") == 4
    assert counter_delta(rows, "A", "ring_no_free_slots") == 8
    assert counter_delta(rows, "B", "replacements") is None
    assert counter_delta(rows[:1], "A", "replacements") is None


def test_capture_counter_delta_fails_closed_on_reset_or_missing_sample() -> None:
    from jetson.benchmark.report import counter_delta

    def sample(value):
        return {"streams": {"A": {"capture_health": {"replacements": value}}}}

    assert counter_delta([sample(5), sample(4), sample(6)], "A", "replacements") is None
    assert counter_delta([sample(5), sample(None), sample(6)], "A", "replacements") is None
    assert counter_delta([sample(5), sample(5), sample(5)], "A", "replacements") == 0


def test_process_cpu_probe_preserves_ownership(monkeypatch) -> None:
    from jetson.benchmark import process_cpu_probe as probe
    before = {
        10: (100, 1000, 10 * 1024 * 1024, "owned"),
        20: (200, 2000, 20 * 1024 * 1024, "system-heavy"),
        30: (300, 3000, 30 * 1024 * 1024, "system-light"),
        40: (400, 4000, 40 * 1024 * 1024, "old-process"),
    }
    after = {
        10: (300, 1000, 11 * 1024 * 1024, "owned"),
        20: (350, 2000, 21 * 1024 * 1024, "system-heavy"),
        30: (350, 3000, 31 * 1024 * 1024, "system-light"),
        40: (900, 9999, 42 * 1024 * 1024, "reused-pid"),
    }

    rows = probe.process_deltas(before, after, 1.0, excluded={10})

    assert [row["pid"] for row in rows] == [20, 30]
    assert rows[0]["cpu_percent_one_core"] == pytest.approx(150 / 100 * 100)
    assert rows[1]["cpu_percent_one_core"] == pytest.approx(50 / 100 * 100)

    assert probe.process_children(0) == []
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout='/user.slice/pilot.service\n')
    monkeypatch.setattr(probe.subprocess, 'run', run)
    manager = ['systemctl', '--user', '--machine=pilot@.host']
    assert probe.unit_control_group('pilot.service', manager_command=manager) == '/user.slice/pilot.service'
    assert calls == [manager + ['show', 'pilot.service', '-p', 'ControlGroup', '--value']]
