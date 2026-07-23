from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from tools import benchmark_adaface_batch
from tools import benchmark_cross_stream_faceid
from tools import benchmark_dual_faceid_scheduler_sim
from tools import benchmark_dual_scheduler_sim
from tools import benchmark_face_detector
from tools import benchmark_full_pipeline
from tools import benchmark_live_camera
from tools import benchmark_yolo_only
from tools import camera_diagnostics
from tools import calibrate_camera_exposure
from tools import calibrate_camera_gain
from tools import check_runtime_acceleration
from tools import evaluate_pad_models
from tools import evaluate_passage_counter
from tools import jetson_bringup_check
from tools import jetson_prepare_yolo_engine
from tools import jetson_remote_loop
from tools import jetson_smoke_test
from tools import run_pipeline
from tools import tune_detector_max_side


def test_live_camera_benchmark_summarizes_observed_and_stage_throughput() -> None:
    summary = benchmark_live_camera.summarize_samples(
        [
            {
                "current_capture_unique_fps": 46.0,
                "current_processed_fps": 20.0,
                "current_processing_ms": 50.0,
                "current_detect_ms": 38.0,
                "current_camera_denoise_ms": 10.0,
                "camera_denoise_active": True,
                "camera_profile_id": "arducam",
            },
            {
                "current_capture_unique_fps": 48.0,
                "current_processed_fps": 16.0,
                "current_processing_ms": 62.5,
                "current_detect_ms": 50.0,
                "current_camera_denoise_ms": 10.5,
                "camera_denoise_active": True,
                "camera_profile_id": "arducam",
            },
        ],
        processed_frames_delta=45,
        measured_seconds=3.0,
    )

    assert summary["observed_processed_fps"] == 15.0
    assert summary["current_capture_unique_fps"] == 47.0
    assert summary["current_processed_fps"] == 18.0
    assert summary["current_processing_ms"] == 56.25
    assert summary["current_camera_denoise_ms"] == 10.25
    assert summary["camera_denoise_active"] is True
    assert summary["camera_profile_id"] == "arducam"


def test_detached_engine_stays_starting_until_both_previews_are_real() -> None:
    payloads = {
        slot_id: {"status": "running", "metrics": {"processed_frames": 1}}
        for slot_id in ("A", "B")
    }

    assert run_pipeline._engine_state(payloads, {"A": 4, "B": -1}) == "starting"
    assert run_pipeline._engine_state(payloads, {"A": 4, "B": 3}) == "running"


def test_yolo_benchmark_resolves_models_without_duplicates() -> None:
    models = benchmark_yolo_only._resolve_models(
        {"model": {"yolo_model": "yolo26s.pt"}},
        requested_models=None,
    )

    assert models == ["yolo26n.pt", "yolo26s.pt"]


def test_camera_exposure_calibration_recovers_inverse_response_gamma() -> None:
    exposures = np.asarray([20, 40, 80, 160, 320], dtype=np.float64)
    lumas = 7.0 * np.power(exposures, 0.55)

    fit = calibrate_camera_exposure.fit_response_power(exposures, lumas)

    assert fit["response_gamma"] == pytest.approx(0.55, abs=1e-5)
    assert fit["exposure_response_power"] == pytest.approx(1.0 / 0.55, abs=1e-5)
    assert fit["r_squared"] == pytest.approx(1.0)
    assert fit["fit_max_exposure"] == 320


def test_camera_exposure_calibration_fits_responsive_prefix_before_plateau() -> None:
    fit = calibrate_camera_exposure.fit_response_power(
        [30, 45, 65, 90, 125, 175, 240, 400, 1000],
        [14, 26, 39, 54, 74, 94, 94, 93, 92],
    )

    assert fit["fit_max_exposure"] == 175
    assert fit["exposure_response_power"] == pytest.approx(0.9356, abs=0.001)
    assert fit["r_squared"] > 0.98


def test_camera_exposure_calibration_rejects_weak_fit() -> None:
    with pytest.raises(ValueError, match="fit is too weak"):
        calibrate_camera_exposure.validate_fit_quality({"r_squared": 0.71}, 0.95)


def test_camera_exposure_calibration_writes_curve_and_driver_bounds(tmp_path: Path) -> None:
    config_path = tmp_path / "runtime.json"
    config_path.write_text(
        json.dumps(
            {
                "camera": {
                    "profiles": {
                        "arducam": {
                            "uvc_controls": {
                                "auto_exposure": 0,
                                "exposure_time_absolute": 400,
                                "backlight_compensation": 1,
                            },
                            "adaptive_exposure": {
                                "control_name": "exposure_time_absolute",
                                "initial_exposure": 150,
                                "firmware_low_light_available": True,
                                "firmware_low_light_auto_control": "auto_exposure",
                                "firmware_low_light_manual_exposure_value": 1,
                                "firmware_low_light_backlight_control": "backlight_compensation",
                                "firmware_low_light_normal_backlight_value": 0,
                            },
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    calibrate_camera_exposure._write_profile_calibration(
        config_path,
        "arducam",
        response_power=1.25,
        min_exposure=1,
        max_exposure=1000,
    )

    adaptive = json.loads(config_path.read_text(encoding="utf-8"))["camera"]["profiles"][
        "arducam"
    ]["adaptive_exposure"]
    assert adaptive["exposure_response_power"] == 1.25
    assert adaptive["min_exposure"] == 1
    assert adaptive["max_exposure"] == 1000
    controls = json.loads(config_path.read_text(encoding="utf-8"))["camera"]["profiles"][
        "arducam"
    ]["uvc_controls"]
    assert controls == {
        "auto_exposure": 1,
        "exposure_time_absolute": 150,
        "backlight_compensation": 0,
    }


def test_exposure_calibration_refuses_to_overwrite_gain_owned_profile(tmp_path: Path) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "camera": {
                    "profiles": {
                        "arducam": {
                            "adaptive_exposure": {
                                "control_name": "gain",
                                "min_exposure": 100,
                                "max_exposure": 16000,
                            }
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="calibrate_camera_gain.py"):
        calibrate_camera_exposure._write_profile_calibration(
            config_path,
            "arducam",
            response_power=1.25,
            min_exposure=1,
            max_exposure=1000,
        )


def test_camera_exposure_calibration_discards_repeated_frames() -> None:
    class FakeCapture:
        def __init__(self) -> None:
            self._values = iter((0, 0, 1, 1, 2))

        def read(self):
            value = next(self._values)
            return True, np.full((64, 64, 3), value, dtype=np.uint8)

    frames, reads, _elapsed = calibrate_camera_exposure._read_unique_frames(
        FakeCapture(),
        3,
        timeout_seconds=1.0,
    )

    assert reads == 5
    assert [int(frame[0, 0, 0]) for frame in frames] == [0, 1, 2]


def test_camera_gain_calibration_recovers_inverse_response_gamma() -> None:
    gains = np.asarray([100, 200, 400, 800, 1600], dtype=np.float64)
    lumas = 4.0 * np.power(gains, 0.42)

    fit = calibrate_camera_gain.fit_response_power(gains, lumas)

    assert fit["response_gamma"] == pytest.approx(0.42, abs=1e-5)
    assert fit["exposure_response_power"] == pytest.approx(1.0 / 0.42, abs=1e-5)
    assert fit["r_squared"] == pytest.approx(1.0)
    assert fit["fit_max_gain"] == 1600


def test_camera_gain_calibration_marks_profile_as_gain_controlled(tmp_path: Path) -> None:
    config_path = tmp_path / "runtime.json"
    config_path.write_text(
        json.dumps(
            {
                "camera": {
                    "profiles": {
                        "arducam": {
                            "adaptive_exposure": {
                                "control_name": "exposure_time_absolute",
                                "initial_exposure": 150,
                            }
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    calibrate_camera_gain._write_profile_calibration(
        config_path,
        "arducam",
        response_power=1.75,
        min_gain=100,
        max_gain=16000,
    )

    adaptive = json.loads(config_path.read_text(encoding="utf-8"))["camera"]["profiles"][
        "arducam"
    ]["adaptive_exposure"]
    assert adaptive["available"] is True
    assert adaptive["control_name"] == "gain"
    assert adaptive["exposure_response_power"] == 1.75
    assert adaptive["min_exposure"] == 100
    assert adaptive["max_exposure"] == 16000
    assert adaptive["initial_exposure"] == 150


def test_yolo_benchmark_prefers_requested_models_verbatim() -> None:
    models = benchmark_yolo_only._resolve_models(
        {"model": {"yolo_model": "yolo26s.pt"}},
        requested_models=["custom.pt", "yolo26s.pt"],
    )

    assert models == ["custom.pt", "yolo26s.pt"]


@pytest.mark.parametrize(
    "module",
    [benchmark_yolo_only, benchmark_full_pipeline, tune_detector_max_side],
)
def test_default_video_discovery_fails_clearly_when_no_sources_exist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, module) -> None:
    monkeypatch.setattr(module, "ROOT_DIR", tmp_path)
    monkeypatch.setattr(
        module,
        "DEFAULT_VIDEOS",
        (tmp_path / "missing-a.mp4", tmp_path / "missing-b.mov"),
    )

    with pytest.raises(FileNotFoundError, match="No local benchmark videos were found"):
        module._default_videos()


def test_default_video_discovery_falls_back_to_largest_job_video(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    small = tmp_path / "data" / "jobs" / "job-a" / "input" / "small.mp4"
    large = tmp_path / "data" / "jobs" / "job-b" / "input" / "large.mov"
    small.parent.mkdir(parents=True)
    large.parent.mkdir(parents=True)
    small.write_bytes(b"small")
    large.write_bytes(b"larger-video")
    monkeypatch.setattr(benchmark_yolo_only, "ROOT_DIR", tmp_path)
    monkeypatch.setattr(benchmark_yolo_only, "DEFAULT_VIDEOS", (tmp_path / "missing.mp4",))

    assert benchmark_yolo_only._default_videos() == [large]


def test_full_pipeline_default_video_discovery_falls_back_to_largest_job_video(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    small = tmp_path / "data" / "jobs" / "job-a" / "input" / "small.mp4"
    large = tmp_path / "data" / "jobs" / "job-b" / "input" / "large.mkv"
    small.parent.mkdir(parents=True)
    large.parent.mkdir(parents=True)
    small.write_bytes(b"small")
    large.write_bytes(b"larger-video")
    monkeypatch.setattr(benchmark_full_pipeline, "ROOT_DIR", tmp_path)
    monkeypatch.setattr(benchmark_full_pipeline, "DEFAULT_VIDEOS", (tmp_path / "missing.mp4",))

    assert benchmark_full_pipeline._default_videos() == [large]


def test_full_pipeline_run_case_honors_max_frames(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video_path = tmp_path / "input.mp4"
    video_path.write_bytes(b"fake video")

    class FakeRuntime:
        def __init__(self, **_kwargs) -> None:
            pass

        def app_config_from_payload(self, payload):
            return payload

        def store_for_config(self, _config):
            return object()

    class FakePipeline:
        last_frame_breakdown = {"detect_ms": 1.0, "face_ms": 2.0, "render_ms": 3.0}

        def __init__(self, _config, _store) -> None:
            pass

        def process_source(self, **kwargs) -> None:
            should_stop = kwargs["should_stop"]
            on_frame_processed = kwargs["on_frame_processed"]
            on_frame_timing = kwargs["on_frame_timing"]
            for frame_index in range(10):
                if should_stop():
                    break
                on_frame_processed(None, [], [], frame_index, float(frame_index * 33.0))
                on_frame_timing(frame_index, float(frame_index * 33.0), 10.0, self.last_frame_breakdown)

    monkeypatch.setattr(benchmark_full_pipeline, "SmartCampusRuntime", FakeRuntime)
    monkeypatch.setattr(benchmark_full_pipeline, "DoorwayPipeline", FakePipeline)

    result = benchmark_full_pipeline.run_case(
        video_path=video_path,
        config_payload={"model": {}},
        persist_video=False,
        max_frames=3,
    )

    assert result["frame_count"] == 3
    assert result["max_frames"] == 3
    assert result["pipeline_fps"] == 100.0


def test_full_pipeline_positive_int_parser_rejects_zero() -> None:
    with pytest.raises(argparse.ArgumentTypeError, match="value must be >= 1"):
        benchmark_full_pipeline._positive_int("0")


def test_pad_crop_guard_raises_clear_runtime_error() -> None:
    with pytest.raises(RuntimeError, match="empty PAD crop"):
        evaluate_pad_models._require_non_empty_crop(None, "fixture-a")


def test_face_detector_size_parser_accepts_square_and_rectangular_sizes() -> None:
    assert benchmark_face_detector._parse_sizes("320,416x512, 640") == [
        (320, 320),
        (416, 512),
        (640, 640),
    ]


def test_face_detector_size_parser_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="At least one detector size"):
        benchmark_face_detector._parse_sizes(" , ")


def test_adaface_batch_cycle_repeats_crops_to_requested_batch_size() -> None:
    crops = [
        np.full((2, 2, 3), 1, dtype=np.uint8),
        np.full((2, 2, 3), 2, dtype=np.uint8),
    ]

    batch = benchmark_adaface_batch._cycle_batch(crops, start=1, batch_size=4)

    assert [int(crop[0, 0, 0]) for crop in batch] == [2, 1, 2, 1]


def test_cross_stream_faceid_summary_handles_empty_values() -> None:
    assert benchmark_cross_stream_faceid._summary([]) == {
        "mean_ms": None,
        "median_ms": None,
        "p95_ms": None,
        "min_ms": None,
        "max_ms": None,
    }


def test_dual_scheduler_sim_supports_fixed_mixed_camera_fps() -> None:
    config = benchmark_dual_scheduler_sim.SimConfig(
        seconds=5.0,
        seeds=20,
        min_fps=30.0,
        max_fps=30.0,
        camera_a_fps=60.0,
        camera_b_fps=30.0,
        jitter_ms=0.0,
        single_detect_ms=12.0,
        batch_detect_ms=18.0,
        fixed_wait_ms=None,
    )

    result = benchmark_dual_scheduler_sim.run(config)
    adaptive = {row["strategy"]: row for row in result["results"]}["adaptive"]

    assert adaptive["processed_fps"]["A"] > adaptive["processed_fps"]["B"]
    assert adaptive["processed_fps"]["A"] > 35.0
    assert adaptive["processed_fps"]["B"] > 25.0


def test_dual_faceid_scheduler_sim_exposes_scheduler_thread_blocking() -> None:
    config = benchmark_dual_faceid_scheduler_sim.SimConfig(
        seconds=5.0,
        camera_a_fps=60.0,
        camera_b_fps=30.0,
        batch_wait_ms=None,
        yolo_single_ms=22.0,
        yolo_batch_ms=30.0,
        face_prep_ms=25.0,
        adaface_single_ms=25.0,
        adaface_batch_ms=26.0,
        render_ms=4.0,
    )

    result = benchmark_dual_faceid_scheduler_sim.run(config)
    by_strategy = {row["strategy"]: row for row in result["results"]}

    assert by_strategy["shared_on_scheduler"]["processed_fps"]["A"] < by_strategy["split_downstream"]["processed_fps"]["A"]
    assert by_strategy["shared_on_scheduler"]["scheduler_blocked_face_ms"] > 0.0
    assert by_strategy["shared_worker_barrier"]["processed_fps"]["A"] > by_strategy["shared_on_scheduler"]["processed_fps"]["A"]


def test_dual_faceid_scheduler_sim_shows_detector_only_is_not_affected() -> None:
    config = benchmark_dual_faceid_scheduler_sim.SimConfig(
        seconds=5.0,
        camera_a_fps=60.0,
        camera_b_fps=30.0,
        batch_wait_ms=None,
        yolo_single_ms=14.0,
        yolo_batch_ms=20.0,
        face_prep_ms=0.0,
        adaface_single_ms=0.0,
        adaface_batch_ms=0.0,
        render_ms=1.0,
    )

    result = benchmark_dual_faceid_scheduler_sim.run(config)
    by_strategy = {row["strategy"]: row for row in result["results"]}

    assert by_strategy["shared_on_scheduler"]["processed_fps"] == by_strategy["split_downstream"]["processed_fps"]
    assert by_strategy["shared_on_scheduler"]["scheduler_blocked_face_ms"] == 0.0


@pytest.mark.parametrize(
    ("base_expected", "variant", "expected"),
    [
        ("entry", "original", "entry"),
        ("entry", "reverse", "exit"),
        ("exit", "reverse-mirror", "entry"),
        ("none", "reverse", "none"),
    ],
)
def test_passage_counter_expected_direction_tracks_reverse_variants(
    base_expected: str,
    variant: str,
    expected: str,
) -> None:
    assert evaluate_passage_counter.expected_direction_for_variant(base_expected, variant) == expected
    assert evaluate_passage_counter.expected_predictions(expected) == ([] if expected == "none" else [expected])


def test_jetson_smoke_test_json_report_stays_hardware_optional(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_module_status(name: str) -> dict[str, object]:
        return {"ok": True, "version": f"{name}-version", "file": f"/fake/{name}.py"}

    monkeypatch.setattr(jetson_smoke_test, "_module_status", fake_module_status)
    monkeypatch.setattr(jetson_smoke_test, "_torch_info", lambda: {"ok": True, "cuda_available": False})
    monkeypatch.setattr(jetson_smoke_test, "_onnxruntime_info", lambda: {"ok": True, "providers": ["CPUExecutionProvider"]})
    monkeypatch.setattr(jetson_smoke_test, "_opencv_info", lambda include_build: {"ok": True, "has_gstreamer_hint": False})
    monkeypatch.setattr(jetson_smoke_test, "_jetson_release_info", lambda: {"is_probably_jetson": False})
    monkeypatch.setattr(jetson_smoke_test, "_model_file_info", lambda: {})
    monkeypatch.setattr(jetson_smoke_test, "_camera_probe", lambda camera: None)
    monkeypatch.setattr(sys, "argv", ["jetson_smoke_test.py", "--json"])

    assert jetson_smoke_test.main() == 0
    output = json.loads(capsys.readouterr().out)

    assert output["summary"]["ok"] is True
    assert output["packages"]["torch"]["cuda_available"] is False
    assert output["packages"]["onnxruntime"]["providers"] == ["CPUExecutionProvider"]
    assert "CUDA/TensorRT availability is reported here but not enforced" in output["summary"]["notes"][0]


def test_jetson_smoke_test_fails_only_required_imports(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        jetson_smoke_test,
        "_module_status",
        lambda name: {"ok": name != "ultralytics", "error": "missing ultralytics"},
    )
    monkeypatch.setattr(jetson_smoke_test, "_torch_info", lambda: {"ok": False, "error": "missing torch"})
    monkeypatch.setattr(jetson_smoke_test, "_onnxruntime_info", lambda: {"ok": False, "error": "missing ort"})
    monkeypatch.setattr(jetson_smoke_test, "_opencv_info", lambda include_build: {"ok": True, "has_gstreamer_hint": False})
    monkeypatch.setattr(jetson_smoke_test, "_jetson_release_info", lambda: {"is_probably_jetson": False})
    monkeypatch.setattr(jetson_smoke_test, "_model_file_info", lambda: {})
    monkeypatch.setattr(jetson_smoke_test, "_project_import_info", lambda: {"smartcampus.pipeline": {"ok": True}})
    monkeypatch.setattr(jetson_smoke_test, "_camera_probe", lambda camera: None)
    monkeypatch.setattr(sys, "argv", ["jetson_smoke_test.py"])

    assert jetson_smoke_test.main() == 1
    output = capsys.readouterr().out

    assert "ultralytics: FAIL missing ultralytics" in output
    assert "torch: FAIL missing torch" in output
    assert "summary: failed" in output


def test_jetson_smoke_test_writes_json_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jetson_smoke_test, "_module_status", lambda name: {"ok": True})
    monkeypatch.setattr(jetson_smoke_test, "_torch_info", lambda: {"ok": True, "cuda_available": False})
    monkeypatch.setattr(jetson_smoke_test, "_onnxruntime_info", lambda: {"ok": True, "providers": ["CPUExecutionProvider"]})
    monkeypatch.setattr(jetson_smoke_test, "_opencv_info", lambda include_build: {"ok": True, "has_gstreamer_hint": False})
    monkeypatch.setattr(jetson_smoke_test, "_jetson_release_info", lambda: {"is_probably_jetson": False})
    monkeypatch.setattr(jetson_smoke_test, "_model_file_info", lambda: {})
    monkeypatch.setattr(jetson_smoke_test, "_project_import_info", lambda: {"smartcampus.pipeline": {"ok": True}})
    monkeypatch.setattr(jetson_smoke_test, "_camera_probe", lambda camera: None)
    output_path = tmp_path / "smoke.json"
    monkeypatch.setattr(sys, "argv", ["jetson_smoke_test.py", "--json-output", str(output_path)])

    assert jetson_smoke_test.main() == 0
    payload = json.loads(output_path.read_text(encoding="utf-8"))

    assert payload["summary"]["ok"] is True
    assert payload["packages"]["onnxruntime"]["providers"] == ["CPUExecutionProvider"]


def test_acceleration_hint_is_platform_specific() -> None:
    assert "JetPack-matched" in check_runtime_acceleration._install_hint(True)
    assert "onnxruntime-gpu" in check_runtime_acceleration._install_hint(False)


def test_acceleration_report_can_write_json_output(tmp_path: Path) -> None:
    output_path = tmp_path / "acceleration.json"
    payload = {"status": "ok", "message": "test"}

    check_runtime_acceleration._write_json_output(output_path, payload)

    assert json.loads(output_path.read_text(encoding="utf-8")) == payload


def test_camera_diagnostics_fail_on_error_returns_nonzero(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeRuntime:
        def runtime_cameras(self, max_index: int = 4):
            return {"cameras": [{"index": 0, "name": "Fake Camera"}]}

        def preview_camera(self, camera_index: int):
            raise RuntimeError(f"camera {camera_index} unavailable")

        def stop_camera_preview(self) -> None:
            pass

    monkeypatch.setattr(camera_diagnostics, "SmartCampusRuntime", FakeRuntime)
    monkeypatch.setattr(
        sys,
        "argv",
        ["camera_diagnostics.py", "--camera", "0", "--preview-frames", "1", "--fail-on-error"],
    )

    assert camera_diagnostics.main() == 1


def test_camera_diagnostics_fail_on_error_rejects_empty_enumeration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeRuntime:
        def runtime_cameras(self, max_index: int = 4):
            return {"cameras": []}

    monkeypatch.setattr(camera_diagnostics, "SmartCampusRuntime", FakeRuntime)
    monkeypatch.setattr(
        sys,
        "argv",
        ["camera_diagnostics.py", "--fail-on-error"],
    )

    assert camera_diagnostics.main() == 1


def test_camera_diagnostics_errors_remain_nonfatal_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeRuntime:
        def runtime_cameras(self, max_index: int = 4):
            return {"cameras": [{"index": 0, "name": "Fake Camera"}]}

        def preview_camera(self, camera_index: int):
            raise RuntimeError(f"camera {camera_index} unavailable")

        def stop_camera_preview(self) -> None:
            pass

    monkeypatch.setattr(camera_diagnostics, "SmartCampusRuntime", FakeRuntime)
    monkeypatch.setattr(sys, "argv", ["camera_diagnostics.py", "--camera", "0", "--preview-frames", "1"])

    assert camera_diagnostics.main() == 0


def test_camera_diagnostics_writes_json_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeRuntime:
        def runtime_cameras(self, max_index: int = 4):
            return {"cameras": [{"index": 0, "name": "Fake Camera", "profile_id": "default"}]}

        def preview_camera(self, camera_index: int):
            return {
                "width": 640,
                "height": 480,
                "read_ms": 2.0,
                "normalize_ms": 1.0,
                "frame_timestamp_ms": 100.0 + (camera_index * 0.0),
                "frame_sequence": 1,
                "backend": "FAKE",
                "fourcc": "MJPG",
                "requested_width": 640,
                "requested_height": 480,
                "requested_fps": 30,
                "exposure": None,
                "auto_exposure": None,
            }

        def stop_camera_preview(self) -> None:
            pass

    output_path = tmp_path / "camera.json"
    monkeypatch.setattr(camera_diagnostics, "SmartCampusRuntime", FakeRuntime)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "camera_diagnostics.py",
            "--camera",
            "0",
            "--preview-frames",
            "1",
            "--warmup-frames",
            "0",
            "--json-output",
            str(output_path),
        ],
    )

    assert camera_diagnostics.main() == 0
    payload = json.loads(output_path.read_text(encoding="utf-8"))

    assert payload["selected_indices"] == [0]
    assert payload["probe_results"][0]["ok"] is True
    assert payload["probe_results"][0]["read"]["avg_ms"] == 2.0


def test_jetson_bringup_check_builds_camera_and_benchmark_steps(tmp_path: Path) -> None:
    args = argparse.Namespace(
        output_dir=tmp_path,
        camera=[0, 1],
        camera_frames=10,
        camera_warmup_frames=2,
        camera_log_every=5,
        yolo_frames=20,
        yolo_warmup_frames=3,
        full_pipeline_frames=30,
        skip_benchmarks=False,
    )

    steps = jetson_bringup_check.build_steps(args)
    names = [name for name, _command in steps]

    assert names == ["smoke", "acceleration", "camera-0", "camera-1", "yolo-only", "full-pipeline"]
    assert str(tmp_path / "acceleration.json") in steps[1][1]
    assert str(tmp_path / "camera_0.json") in steps[2][1]
    assert str(tmp_path / "full_pipeline.json") in steps[-1][1]


def test_jetson_bringup_check_dry_run_writes_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "jetson_bringup_check.py",
            "--output-dir",
            str(tmp_path),
            "--camera",
            "0",
            "--skip-benchmarks",
            "--dry-run",
        ],
    )

    assert jetson_bringup_check.main() == 0
    summary = json.loads((tmp_path / "bringup_summary.json").read_text(encoding="utf-8"))
    report = (tmp_path / "bringup_report.md").read_text(encoding="utf-8")

    assert summary["ok"] is True
    assert [step["name"] for step in summary["steps"]] == ["smoke", "acceleration", "camera-0"]
    assert all(step["dry_run"] for step in summary["steps"])
    assert "# SmartCampus Jetson Bring-up Report" in report
    assert "| smoke | DRY-RUN | 0 |" in report
    assert "tools/jetson_smoke_test.py" in report


def test_jetson_bringup_check_truncates_step_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeCompletedProcess:
        returncode = 0
        stdout = "x" * (jetson_bringup_check.SUMMARY_TAIL_CHARS + 10)
        stderr = "warning"

    monkeypatch.setattr(jetson_bringup_check.subprocess, "run", lambda *args, **kwargs: FakeCompletedProcess())

    result = jetson_bringup_check._run_step(
        "long-output",
        ["python", "--version"],
        dry_run=False,
        output_dir=tmp_path,
    )

    assert len(result["stdout_tail"]) == jetson_bringup_check.SUMMARY_TAIL_CHARS
    assert Path(result["stdout_path"]).read_text(encoding="utf-8") == FakeCompletedProcess.stdout
    assert Path(result["stderr_path"]).read_text(encoding="utf-8") == "warning"


def test_jetson_bringup_markdown_report_includes_failure_guidance(tmp_path: Path) -> None:
    summary = {
        "started_at": "2026-05-21T10:00:00",
        "finished_at": "2026-05-21T10:01:00",
        "output_dir": str(tmp_path),
        "ok": False,
        "steps": [
            {
                "name": "acceleration",
                "command": ["python", "tools/check_runtime_acceleration.py"],
                "command_text": "python tools/check_runtime_acceleration.py",
                "returncode": 1,
                "started_at": "2026-05-21T10:00:00",
                "finished_at": "2026-05-21T10:01:00",
                "dry_run": False,
                "stdout_tail": "providers: ['CPUExecutionProvider']",
                "stderr_tail": "CUDAExecutionProvider is unavailable",
                "stdout_path": str(tmp_path / "acceleration.stdout.txt"),
                "stderr_path": str(tmp_path / "acceleration.stderr.txt"),
            }
        ],
    }

    report_path = tmp_path / "bringup_report.md"
    jetson_bringup_check.write_markdown_report(summary, report_path)
    report = report_path.read_text(encoding="utf-8")

    assert "- Status: FAIL" in report
    assert "| acceleration | FAIL | 1 |" in report
    assert "CUDAExecutionProvider is unavailable" in report
    assert "JetPack-matched PyTorch and ONNX Runtime" in report


def test_jetson_remote_loop_builds_ssh_command_with_options() -> None:
    remote_command = jetson_remote_loop.build_remote_command("~/SmartCampus2", "python tools/jetson_smoke_test.py")
    command = jetson_remote_loop.build_ssh_command(
        "user@jetson",
        remote_command,
        ssh_option=["ConnectTimeout=10"],
        identity_file="key.pem",
        port=2222,
    )

    assert remote_command == "cd ~/'SmartCampus2' && python tools/jetson_smoke_test.py"
    assert command == [
        "ssh",
        "-p",
        "2222",
        "-i",
        "key.pem",
        "-o",
        "ConnectTimeout=10",
        "user@jetson",
        "cd ~/'SmartCampus2' && python tools/jetson_smoke_test.py",
    ]


def test_jetson_remote_loop_builds_git_pull_preset_command() -> None:
    command = jetson_remote_loop.build_preset_command("bringup-fast", git_pull=True)

    assert command.startswith("git pull --ff-only && ")
    assert "tools/jetson_bringup_check.py" in command
    assert "--skip-benchmarks" in command


def test_jetson_prepare_yolo_engine_writes_runtime_config(tmp_path: Path) -> None:
    base_config = tmp_path / "config.json"
    base_config.write_text(
        json.dumps(
            {
                "model": {
                    "yolo_model": "yolo26s.pt",
                    "face_det_size": [640, 640],
                },
                "doorway": {
                    "entry_shadow_enabled": True,
                    "entry_classifier_model_path": "data/models/entry_classifier_lidar_inside_v3.onnx",
                    "entry_scene_path": "configs/doorway_scene.json",
                    "outside_motion_model_path": "data/models/doorway_motion_outside_v1.onnx",
                    "inside_motion_model_path": "data/models/doorway_motion_inside_v1.onnx",
                    "motion_scene_path": "configs/doorway_scene.json",
                },
            }
        ),
        encoding="utf-8",
    )
    output_config = tmp_path / ".codex" / "jetson_runtime_config.json"

    jetson_prepare_yolo_engine.write_runtime_config(
        base_config_path=base_config,
        output_config_path=output_config,
        engine_path=Path("yolo26s.engine"),
        face_det_size=320,
    )

    payload = json.loads(output_config.read_text(encoding="utf-8"))
    assert payload["model"]["yolo_model"] == "yolo26s.engine"
    assert payload["model"]["detector_max_side"] == 640
    assert payload["model"]["face_det_size"] == [320, 320]
    assert payload["model"]["face_providers"] == [
        "TensorrtExecutionProvider",
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]
    assert payload["doorway"]["entry_shadow_enabled"] is True
    assert payload["doorway"]["entry_classifier_model_path"] == str(
        (tmp_path / "data/models/entry_classifier_lidar_inside_v3.onnx").resolve()
    )
    assert payload["doorway"]["entry_scene_path"] == str(
        (tmp_path / "configs/doorway_scene.json").resolve()
    )
    assert payload["doorway"]["outside_motion_model_path"] == str(
        (tmp_path / "data/models/doorway_motion_outside_v1.onnx").resolve()
    )
    assert payload["doorway"]["inside_motion_model_path"] == str(
        (tmp_path / "data/models/doorway_motion_inside_v1.onnx").resolve()
    )
    assert payload["doorway"]["motion_scene_path"] == str(
        (tmp_path / "configs/doorway_scene.json").resolve()
    )
    assert payload["camera"]["preferred_backend_order"] == ["V4L2", "DEFAULT"]
    assert payload["camera"]["device_profiles"]["16MP USB Camera"] == "jetson_16mp_usb_720p25_mjpg"
    assert payload["camera"]["device_profiles"]["Arducam B0497"] == "jetson_arducam_b0497_1080p60_yuyv"
    assert payload["camera"]["profiles"]["jetson_16mp_usb_720p25_mjpg"]["prefer_mjpeg"] is True
    assert payload["camera"]["profiles"]["jetson_16mp_usb_720p25_mjpg"]["preferred_resolutions"][0] == [1920, 1080]
    assert payload["camera"]["profiles"]["jetson_16mp_usb_720p25_mjpg"]["fps"] == 30
    assert payload["camera"]["profiles"]["jetson_16mp_usb_720p25_mjpg"]["forced_fps"] == 30
    assert payload["camera"]["profiles"]["jetson_16mp_usb_720p25_mjpg"]["gstreamer_mjpeg_decode"] is True
    assert payload["camera"]["profiles"]["jetson_16mp_usb_720p25_mjpg"]["uvc_controls"]["saturation"] == 100
    assert payload["camera"]["profiles"]["jetson_16mp_usb_720p25_mjpg"]["uvc_controls"]["exposure_time_absolute"] == 20
    assert payload["camera"]["profiles"]["jetson_16mp_usb_720p25_mjpg"]["uvc_controls"]["power_line_frequency"] == 1
    assert payload["camera"]["profiles"]["jetson_16mp_usb_720p25_mjpg"]["uvc_controls"]["gain"] == 0
    assert payload["camera"]["profiles"]["jetson_16mp_usb_720p25_mjpg"]["uvc_controls"]["exposure_time_absolute"] == 20
    assert payload["camera"]["profiles"]["jetson_16mp_usb_720p25_mjpg"]["uvc_controls"]["backlight_compensation"] == 0
    assert payload["camera"]["profiles"]["jetson_16mp_usb_720p25_mjpg"]["adaptive_exposure"]["control_name"] == "gain"
    assert payload["camera"]["profiles"]["jetson_16mp_usb_720p25_mjpg"]["adaptive_exposure"]["initial_exposure"] == 0
    assert payload["camera"]["profiles"]["jetson_16mp_usb_720p25_mjpg"]["adaptive_exposure"]["min_exposure"] == 0
    assert payload["camera"]["profiles"]["jetson_16mp_usb_720p25_mjpg"]["adaptive_exposure"]["max_exposure"] == 100
    assert payload["camera"]["profiles"]["jetson_16mp_usb_720p25_mjpg"]["adaptive_exposure"]["min_shutter_exposure"] == 1
    assert payload["camera"]["profiles"]["jetson_16mp_usb_720p25_mjpg"]["adaptive_exposure"]["target_shutter_exposure"] == 250
    assert payload["camera"]["profiles"]["jetson_16mp_usb_720p25_mjpg"]["adaptive_exposure"]["max_shutter_exposure"] == 313
    assert payload["camera"]["profiles"]["jetson_16mp_usb_720p25_mjpg"]["adaptive_exposure"]["face_target_luma"] == 105
    assert payload["camera"]["profiles"]["jetson_16mp_usb_720p25_mjpg"]["adaptive_exposure"]["person_target_luma"] == 95
    assert payload["camera"]["profiles"]["jetson_16mp_usb_720p25_mjpg"]["adaptive_exposure"]["scene_target_luma"] == 95
    assert payload["camera"]["profiles"]["jetson_16mp_usb_720p25_mjpg"]["adaptive_exposure"]["update_interval_seconds"] == 0.2
    assert payload["camera"]["profiles"]["jetson_16mp_usb_720p25_mjpg"]["adaptive_exposure"]["post_write_settle_seconds"] == 0.80
    assert payload["camera"]["profiles"]["jetson_16mp_usb_720p25_mjpg"]["adaptive_exposure"]["direction_hold_seconds"] == 2.50
    assert payload["camera"]["profiles"]["jetson_16mp_usb_720p25_mjpg"]["adaptive_exposure"]["immediate_subject_shutter_restore"] is False
    assert payload["camera"]["profiles"]["jetson_16mp_usb_720p25_mjpg"]["adaptive_exposure"]["subject_scene_clip_step_ratio"] == 0.82
    assert payload["camera"]["profiles"]["jetson_16mp_usb_720p25_mjpg"]["adaptive_exposure"]["subject_scene_clip_soft_limit"] == 0.35
    assert payload["camera"]["profiles"]["jetson_16mp_usb_720p25_mjpg"]["adaptive_exposure"]["subject_scene_clip_hard_limit"] == 0.55
    assert "scene_max_exposure" not in payload["camera"]["profiles"]["jetson_16mp_usb_720p25_mjpg"]["adaptive_exposure"]
    assert payload["camera"]["profiles"]["jetson_16mp_usb_720p25_mjpg"]["low_light_denoise_enabled"] is False
    assert payload["camera"]["profiles"]["jetson_arducam_b0497_1080p60_yuyv"]["preferred_fps"] == [30, 60, 90, 15]
    assert payload["camera"]["profiles"]["jetson_arducam_b0497_1080p60_yuyv"]["fps"] == 30
    assert payload["camera"]["profiles"]["jetson_arducam_b0497_1080p60_yuyv"]["forced_fps"] == 30
    assert payload["camera"]["profiles"]["jetson_arducam_b0497_1080p60_yuyv"]["preferred_resolutions"][0] == [1920, 1080]
    assert payload["camera"]["profiles"]["jetson_arducam_b0497_1080p60_yuyv"]["uvc_controls"]["auto_exposure"] == 1
    assert payload["camera"]["profiles"]["jetson_arducam_b0497_1080p60_yuyv"]["uvc_controls"]["exposure_time_absolute"] == 15
    assert payload["camera"]["profiles"]["jetson_arducam_b0497_1080p60_yuyv"]["uvc_controls"]["backlight_compensation"] == 0
    assert payload["camera"]["profiles"]["jetson_arducam_b0497_1080p60_yuyv"]["uvc_controls"]["power_line_frequency"] == 1
    assert payload["camera"]["profiles"]["jetson_arducam_b0497_1080p60_yuyv"]["adaptive_exposure"]["enabled"] is True
    assert payload["camera"]["profiles"]["jetson_arducam_b0497_1080p60_yuyv"]["adaptive_exposure"]["available"] is True
    assert payload["camera"]["profiles"]["jetson_arducam_b0497_1080p60_yuyv"]["adaptive_exposure"]["initial_exposure"] == 100
    assert payload["camera"]["profiles"]["jetson_arducam_b0497_1080p60_yuyv"]["adaptive_exposure"]["max_exposure"] == 16000
    assert payload["camera"]["profiles"]["jetson_arducam_b0497_1080p60_yuyv"]["adaptive_exposure"]["target_shutter_exposure"] == 15
    assert payload["camera"]["profiles"]["jetson_arducam_b0497_1080p60_yuyv"]["adaptive_exposure"]["max_shutter_exposure"] == 30
    assert payload["camera"]["profiles"]["jetson_arducam_b0497_1080p60_yuyv"]["adaptive_exposure"]["immediate_subject_shutter_restore"] is False
    assert payload["camera"]["profiles"]["jetson_arducam_b0497_1080p60_yuyv"]["adaptive_exposure"]["face_target_luma"] == 70
    assert payload["camera"]["profiles"]["jetson_arducam_b0497_1080p60_yuyv"]["adaptive_exposure"]["person_target_luma"] == 70
    assert payload["camera"]["profiles"]["jetson_arducam_b0497_1080p60_yuyv"]["adaptive_exposure"]["scene_target_luma"] == 70
    assert payload["camera"]["profiles"]["jetson_arducam_b0497_1080p60_yuyv"]["adaptive_exposure"]["post_write_settle_seconds"] == 0.20
    assert payload["camera"]["profiles"]["jetson_arducam_b0497_1080p60_yuyv"]["adaptive_exposure"]["subject_scene_clip_soft_limit"] == 0.60
    assert payload["camera"]["profiles"]["jetson_arducam_b0497_1080p60_yuyv"]["adaptive_exposure"]["subject_scene_clip_hard_limit"] == 0.85
    assert "scene_max_exposure" not in payload["camera"]["profiles"]["jetson_arducam_b0497_1080p60_yuyv"]["adaptive_exposure"]
    assert payload["camera"]["profiles"]["jetson_arducam_b0497_1080p60_yuyv"]["adaptive_exposure"]["face_meter_percentile"] == 38.0
    assert payload["camera"]["profiles"]["jetson_arducam_b0497_1080p60_yuyv"]["adaptive_exposure"]["max_step_ratio"] == 1.25
    assert payload["camera"]["profiles"]["jetson_arducam_b0497_1080p60_yuyv"]["adaptive_exposure"]["firmware_low_light_available"] is False
    assert payload["camera"]["profiles"]["jetson_arducam_b0497_1080p60_yuyv"]["low_light_denoise_enabled"] is False
    assert payload["camera"]["profiles"]["jetson_arducam_b0497_1080p60_yuyv"]["flip_vertical"] is False

    assert (
        payload["camera"]["profiles"]["jetson_16mp_usb_720p25_mjpg"]["adaptive_exposure"]
        is not payload["camera"]["profiles"]["jetson_arducam_b0497_1080p60_yuyv"]["adaptive_exposure"]
    )


def test_jetson_runtime_config_regeneration_preserves_live_camera_tuning(tmp_path: Path) -> None:
    base_config = tmp_path / "config.json"
    base_config.write_text(json.dumps({"model": {}}), encoding="utf-8")
    output_config = tmp_path / ".codex" / "jetson_runtime_config.json"
    output_config.parent.mkdir(parents=True)
    output_config.write_text(
        json.dumps(
            {
                "camera": {
                    "profiles": {
                        "jetson_arducam_b0497_1080p60_yuyv": {
                            "uvc_controls": {"gain": 777, "exposure_time_absolute": 321},
                            "adaptive_exposure": {
                                "enabled": False,
                                "exposure_response_power": 0.98,
                                "face_target_luma": 180,
                                "face_meter_percentile": 10.0,
                                "max_step_ratio": 20.0,
                            },
                            "flip_vertical": True,
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    jetson_prepare_yolo_engine.write_runtime_config(
        base_config_path=base_config,
        output_config_path=output_config,
        engine_path=Path("yolo26s.engine"),
        face_det_size=320,
    )

    payload = json.loads(output_config.read_text(encoding="utf-8"))
    profile = payload["camera"]["profiles"]["jetson_arducam_b0497_1080p60_yuyv"]
    assert profile["uvc_controls"]["gain"] == 777
    assert profile["uvc_controls"]["exposure_time_absolute"] == 321
    assert profile["flip_vertical"] is True
    assert profile["adaptive_exposure"]["enabled"] is False
    assert profile["adaptive_exposure"]["exposure_response_power"] == 0.98
    assert profile["adaptive_exposure"]["face_target_luma"] == 70
    assert profile["adaptive_exposure"]["face_meter_percentile"] == 38.0
    assert profile["adaptive_exposure"]["max_step_ratio"] == 1.25


def test_jetson_runtime_config_migrates_elp_saturation_to_physical_baseline(tmp_path: Path) -> None:
    base_config = tmp_path / "config.json"
    base_config.write_text(json.dumps({"model": {}}), encoding="utf-8")
    output_config = tmp_path / ".codex" / "jetson_runtime_config.json"
    output_config.parent.mkdir(parents=True)
    output_config.write_text(
        json.dumps(
            {
                "camera": {
                    "profiles": {
                        "jetson_16mp_usb_720p25_mjpg": {
                            "uvc_controls": {"saturation": 128, "gain": 25},
                            "adaptive_exposure": {
                                "initial_exposure": 25,
                                "scene_target_luma": 110,
                            },
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    jetson_prepare_yolo_engine.write_runtime_config(
        base_config_path=base_config,
        output_config_path=output_config,
        engine_path=Path("yolo26n.engine"),
        face_det_size=320,
    )

    profile = json.loads(output_config.read_text(encoding="utf-8"))["camera"]["profiles"][
        "jetson_16mp_usb_720p25_mjpg"
    ]
    assert profile["uvc_controls"]["saturation"] == 100
    assert profile["uvc_controls"]["gain"] == 0
    assert profile["uvc_controls"]["exposure_time_absolute"] == 20
    assert profile["adaptive_exposure"]["initial_exposure"] == 0
    assert profile["adaptive_exposure"]["scene_target_luma"] == 95


def test_jetson_runtime_config_promotes_completed_arducam_manual_test(tmp_path: Path) -> None:
    base_config = tmp_path / "config.json"
    base_config.write_text(json.dumps({"model": {}}), encoding="utf-8")
    output_config = tmp_path / ".codex" / "jetson_runtime_config.json"
    output_config.parent.mkdir(parents=True)
    output_config.write_text(
        json.dumps(
            {
                "camera": {
                    "profiles": {
                        "jetson_arducam_b0497_1080p60_yuyv": {
                            "uvc_controls": {
                                "exposure_time_absolute": 5,
                                "gain": 100,
                            },
                            "adaptive_exposure": {"enabled": False},
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    jetson_prepare_yolo_engine.write_runtime_config(
        base_config_path=base_config,
        output_config_path=output_config,
        engine_path=Path("yolo26n.engine"),
        face_det_size=320,
    )

    profile = json.loads(output_config.read_text(encoding="utf-8"))["camera"]["profiles"][
        "jetson_arducam_b0497_1080p60_yuyv"
    ]
    assert profile["adaptive_exposure"]["enabled"] is True
    assert profile["adaptive_exposure"]["immediate_subject_shutter_restore"] is False
    assert profile["uvc_controls"]["exposure_time_absolute"] == 15
    assert profile["uvc_controls"]["gain"] == 100


def test_jetson_runtime_config_resets_gain_outside_controller_bounds(tmp_path: Path) -> None:
    base_config = tmp_path / "config.json"
    base_config.write_text(json.dumps({"model": {}}), encoding="utf-8")
    output_config = tmp_path / ".codex" / "jetson_runtime_config.json"
    output_config.parent.mkdir(parents=True)
    output_config.write_text(
        json.dumps(
            {
                "camera": {
                    "profiles": {
                        "jetson_arducam_b0497_1080p60_yuyv": {
                            "uvc_controls": {
                                "auto_exposure": 0,
                                "exposure_time_absolute": 25000,
                                "gain": 25000,
                                "backlight_compensation": 1,
                            }
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    jetson_prepare_yolo_engine.write_runtime_config(
        base_config_path=base_config,
        output_config_path=output_config,
        engine_path=Path("yolo26n.engine"),
        face_det_size=320,
    )

    profile = json.loads(output_config.read_text(encoding="utf-8"))["camera"]["profiles"][
        "jetson_arducam_b0497_1080p60_yuyv"
    ]
    assert profile["uvc_controls"]["auto_exposure"] == 1
    assert profile["uvc_controls"]["exposure_time_absolute"] == 15
    assert profile["uvc_controls"]["gain"] == 100
    assert profile["uvc_controls"]["backlight_compensation"] == 0


def test_jetson_runtime_config_migrates_stale_exposure_calibration_to_gain(tmp_path: Path) -> None:
    base_config = tmp_path / "config.json"
    base_config.write_text(json.dumps({"model": {}}), encoding="utf-8")
    output_config = tmp_path / ".codex" / "jetson_runtime_config.json"
    output_config.parent.mkdir(parents=True)
    output_config.write_text(
        json.dumps(
            {
                "camera": {
                    "profiles": {
                        "jetson_arducam_b0497_1080p60_yuyv": {
                            "uvc_controls": {"exposure_time_absolute": 175, "gain": 777},
                            "adaptive_exposure": {
                                "control_name": "exposure_time_absolute",
                                "initial_exposure": 150,
                                "min_exposure": 5,
                                "max_exposure": 10000,
                                "exposure_response_power": 0.98,
                            },
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    jetson_prepare_yolo_engine.write_runtime_config(
        base_config_path=base_config,
        output_config_path=output_config,
        engine_path=Path("yolo26n.engine"),
        face_det_size=320,
    )

    profile = json.loads(output_config.read_text(encoding="utf-8"))["camera"]["profiles"][
        "jetson_arducam_b0497_1080p60_yuyv"
    ]
    assert profile["uvc_controls"]["exposure_time_absolute"] == 15
    assert profile["uvc_controls"]["gain"] == 777
    assert profile["adaptive_exposure"]["control_name"] == "gain"
    assert profile["adaptive_exposure"]["initial_exposure"] == 100
    assert profile["adaptive_exposure"]["min_exposure"] == 100
    assert profile["adaptive_exposure"]["max_exposure"] == 16000
    assert profile["adaptive_exposure"]["exposure_response_power"] == 1.0


def test_jetson_remote_loop_builds_scp_command_with_options(tmp_path: Path) -> None:
    command = jetson_remote_loop.build_scp_command(
        "user@jetson",
        "~/SmartCampus2/output",
        tmp_path / "pulled",
        ssh_option=["ConnectTimeout=10"],
        identity_file="key.pem",
        port=2222,
    )

    assert command == [
        "scp",
        "-P",
        "2222",
        "-i",
        "key.pem",
        "-o",
        "ConnectTimeout=10",
        "-r",
        "user@jetson:~/'SmartCampus2/output'",
        str(tmp_path / "pulled"),
    ]


def test_jetson_remote_loop_quotes_scp_paths_with_spaces(tmp_path: Path) -> None:
    command = jetson_remote_loop.build_scp_command(
        "user@jetson",
        "/home/user/Smart Campus/output",
        tmp_path / "pulled",
    )

    assert command[-2] == "user@jetson:'/home/user/Smart Campus/output'"


def test_jetson_remote_loop_timeout_writes_attempt_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raise_timeout(*_args, **_kwargs):
        raise jetson_remote_loop.subprocess.TimeoutExpired(
            cmd=["ssh", "user@jetson"],
            timeout=3,
            output="partial stdout",
            stderr="partial stderr",
        )

    monkeypatch.setattr(jetson_remote_loop.subprocess, "run", raise_timeout)

    result = jetson_remote_loop.run_once(
        host="user@jetson",
        remote_cwd="~/SmartCampus2",
        command="python tools/jetson_smoke_test.py",
        output_dir=tmp_path,
        label="smoke",
        attempt=1,
        timeout_seconds=3,
    )

    assert result["returncode"] == 124
    assert Path(result["stdout_path"]).read_text(encoding="utf-8") == "partial stdout"
    assert "Command timed out after 3 seconds." in Path(result["stderr_path"]).read_text(encoding="utf-8")
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_jetson_remote_loop_dry_run_writes_attempt_metadata(tmp_path: Path) -> None:
    result = jetson_remote_loop.run_once(
        host="user@jetson",
        remote_cwd="/home/user/Smart Campus",
        command="python tools/jetson_bringup_check.py --skip-benchmarks",
        output_dir=tmp_path,
        label="bringup-fast",
        attempt=1,
        timeout_seconds=30,
        dry_run=True,
        pull_remote_output=True,
    )

    metadata_files = list(tmp_path.glob("*.json"))
    assert result["dry_run"] is True
    assert result["returncode"] == 0
    assert result["remote_command"] == "cd '/home/user/Smart Campus' && python tools/jetson_bringup_check.py --skip-benchmarks"
    assert result["pulled_output_path"] is not None
    assert len(metadata_files) == 1
