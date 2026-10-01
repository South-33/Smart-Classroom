from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from jetson.services import check_runtime_environment as runtime_environment
from jetson.services.check_production_runtime import _success_summary, evaluate_runtime
from jetson.services.check_runtime_environment import compare_environment


ROOT = Path(__file__).resolve().parents[2]


def _healthy_status() -> dict:
    stream = {
        "camera": {"name": "camera"},
        "frame_index": 100,
        "capture_health": {"capture": {"current_2s": 30.0}},
        "processed": {"current_2s": 29.8},
    }
    inside_stream = deepcopy(stream)
    inside_stream["detector_signal"] = {
        "enabled": True,
        "usable": True,
        "luma": 80.0,
        "contrast": 30.0,
    }
    inside_stream["exposure"] = {
        "adaptive_exposure_decision": "hold",
        "adaptive_exposure_control_name": "gain",
        "adaptive_exposure_exposure": 10,
        "adaptive_exposure_max_exposure": 100,
        "adaptive_exposure_shutter_exposure": 70,
        "adaptive_exposure_measured_luma": 110.0,
        "adaptive_exposure_target_luma": 115.0,
    }
    return {
        "state": "running",
        "age_seconds": 0.1,
        "health": {
            "yolo_runtime": "tensorrt",
            "topdown_pose_runtime": "tensorrt",
            "adaface_runtime": "tensorrt-fp16/10.3.0",
            "anti_spoof": {"enabled": False, "mode": None, "runtime": None},
            "target_pair_fps": 29.4,
            "recording_source_error": None,
            "board_power_w": 12.0,
            "cpu_temp_c": 60.0,
            "gpu_temp_c": 59.0,
        },
        "streams": {"A": inside_stream, "B": deepcopy(stream)},
        "passage": {
            "enabled": True,
            "mode": "pilot",
            "candidate_id": "stage-b-scale-002-shared",
            "model_sha256": "abc123",
        },
    }


def _healthy_recorder() -> dict:
    return {
        "mode": "background",
        "health_allowed": True,
        "health_reasons": [],
        "source_age_seconds": 0.1,
        "last_error": None,
        "age_seconds": 0.1,
        "effective_fps": 2.0,
        "writer_drops": 0,
    }


def test_production_runtime_accepts_only_complete_accelerated_stack() -> None:
    report = evaluate_runtime(_healthy_status(), _healthy_recorder())

    assert report["status"] == "ok"
    assert report["failures"] == []
    assert report["inside_perception_availability"]["state"] == "available"


def test_engine_only_runtime_check_ignores_recorder_storage_state() -> None:
    recorder = _healthy_recorder()
    recorder.update(
        {
            "mode": "suspended",
            "health_allowed": False,
            "health_reasons": ["storage_pressure"],
            "source_age_seconds": 9999.0,
        }
    )

    report = evaluate_runtime(
        _healthy_status(),
        recorder,
        require_recorder=False,
    )

    assert report["status"] == "ok"
    assert report["failures"] == []


def test_production_runtime_accepts_complete_retirement_residual_shadow() -> None:
    status = _healthy_status()
    status["passage"].update(
        {
            "mode": "retirement_residual",
            "shadow": True,
            "parent_model_sha256": "parent123",
            "retirement_start_model_sha256": "short123",
            "shadow_worker": {
                "state": "running",
                "dropped_batches": 0,
                "error": None,
            },
        }
    )

    report = evaluate_runtime(status, _healthy_recorder())

    assert report["status"] == "ok"
    assert report["failures"] == []


def test_production_runtime_accepts_scene_crossing_shadow() -> None:
    status = _healthy_status()
    status["passage"].update(
        {
            "mode": "scene_crossing",
            "shadow": True,
            "shadow_worker": {
                "state": "running",
                "dropped_batches": 0,
                "error": None,
            },
        }
    )

    report = evaluate_runtime(status, _healthy_recorder())

    assert report["status"] == "ok"
    assert report["failures"] == []


def test_production_runtime_rejects_incomplete_retirement_residual_shadow() -> None:
    status = _healthy_status()
    status["passage"].update(
        {
            "mode": "retirement_residual",
            "shadow": True,
            "parent_model_sha256": "parent123",
            "shadow_worker": {
                "state": "running",
                "dropped_batches": 0,
                "error": None,
            },
        }
    )

    report = evaluate_runtime(status, _healthy_recorder())

    assert report["status"] == "failed"
    assert any("short-start model SHA-256 is missing" in failure for failure in report["failures"])


def test_production_runtime_rejects_degraded_passage_shadow_worker() -> None:
    status = _healthy_status()
    status["passage"].update(
        {
            "mode": "retirement_residual",
            "shadow": True,
            "parent_model_sha256": "parent123",
            "retirement_start_model_sha256": "short123",
            "shadow_worker": {
                "state": "running",
                "dropped_batches": 2,
                "error": None,
            },
        }
    )

    report = evaluate_runtime(status, _healthy_recorder())

    assert report["status"] == "failed"
    assert any("evidence dropped 2 batch" in failure for failure in report["failures"])


def test_production_runtime_reports_dark_inside_camera_separately_from_runtime_health() -> None:
    status = _healthy_status()
    status["streams"]["A"]["detector_signal"].update(
        {"usable": False, "luma": 18.0, "contrast": 8.0}
    )
    status["streams"]["A"]["exposure"].update(
        {
            "adaptive_exposure_decision": "endpoint",
            "adaptive_exposure_exposure": 100,
            "adaptive_exposure_max_exposure": 100,
            "adaptive_exposure_shutter_exposure": 200,
            "adaptive_exposure_measured_luma": 18.0,
            "adaptive_exposure_target_luma": 115.0,
        }
    )

    report = evaluate_runtime(status, _healthy_recorder())

    assert report["status"] == "ok"
    assert report["failures"] == []
    assert report["inside_perception_availability"]["state"] == "unavailable"
    summary = _success_summary(report)
    assert "inside vision UNAVAILABLE" in summary
    assert "gain 100/100, shutter 200, luma 18.0/115.0" in summary


def test_production_runtime_reports_exhausted_low_light_headroom_as_degraded() -> None:
    status = _healthy_status()
    status["streams"]["A"]["detector_signal"].update(
        {"usable": True, "luma": 24.9, "contrast": 10.4}
    )
    status["streams"]["A"]["exposure"].update(
        {
            "adaptive_exposure_decision": "endpoint",
            "adaptive_exposure_exposure": 100,
            "adaptive_exposure_max_exposure": 100,
            "adaptive_exposure_shutter_exposure": 200,
            "adaptive_exposure_measured_luma": 22.8,
            "adaptive_exposure_target_luma": 115.0,
        }
    )

    report = evaluate_runtime(status, _healthy_recorder())

    assert report["status"] == "ok"
    assert report["inside_perception_availability"]["state"] == "degraded"
    availability = report["inside_perception_availability"]
    assert availability["inside_exposure_control_value"] == 100
    assert availability["inside_exposure_control_max"] == 100
    assert availability["inside_exposure_shutter"] == 200
    assert "gain 100/100, shutter 200, luma 22.8/115.0" in _success_summary(report)


def test_production_runtime_rejects_fallback_and_stale_clients() -> None:
    status = _healthy_status()
    status["health"]["topdown_pose_runtime"] = "pytorch"
    status["streams"]["B"]["processed"]["current_2s"] = 20.0
    recorder = _healthy_recorder()
    recorder["mode"] = "suspended"
    recorder["health_allowed"] = False

    report = evaluate_runtime(status, recorder)

    assert report["status"] == "failed"
    assert any("top-down pose runtime" in failure for failure in report["failures"])
    assert any("slot B processed rate" in failure for failure in report["failures"])
    assert any("recorder mode" in failure for failure in report["failures"])


def test_production_runtime_requires_accelerated_pad_only_when_enabled() -> None:
    status = _healthy_status()
    status["health"]["anti_spoof"] = {
        "enabled": True,
        "mode": "enforce",
        "runtime": "CPUExecutionProvider",
    }

    report = evaluate_runtime(status, _healthy_recorder())

    assert any("anti-spoof runtime" in failure for failure in report["failures"])


def test_production_runtime_requires_pad_enforcement_when_enabled() -> None:
    status = _healthy_status()
    status["health"]["anti_spoof"] = {
        "enabled": True,
        "mode": "shadow",
        "runtime": "tensorrt-fp16/10.3.0",
    }

    report = evaluate_runtime(status, _healthy_recorder())

    assert any("anti-spoof mode" in failure for failure in report["failures"])


def test_production_runtime_rejects_malformed_passage_mode() -> None:
    status = _healthy_status()
    status["passage"] = {"enabled": True, "mode": "shadow"}

    report = evaluate_runtime(status, _healthy_recorder())

    assert report["status"] == "failed"
    assert any("Passage mode" in failure for failure in report["failures"])
    assert any("candidate_id is missing" in failure for failure in report["failures"])
    assert any("model_sha256 is missing" in failure for failure in report["failures"])


def test_production_runtime_requires_explicit_passage_state() -> None:
    status = _healthy_status()
    del status["passage"]

    report = evaluate_runtime(status, _healthy_recorder())

    assert any("Passage must be enabled" in failure for failure in report["failures"])
    assert any("Passage mode" in failure for failure in report["failures"])


def test_runtime_environment_contract_compares_qualified_boundaries() -> None:
    contract = {
        "machine": "aarch64",
        "python": "3.10.12",
        "l4t_release": "36.4.7",
        "project": {"distribution": "smartcampus-edge", "version": "1.0.0"},
        "forbidden_distributions": ["smartcampus-doorway"],
        "cuda": {"torch_available": True, "torch_version": "12.6"},
        "packages": {"torch": "2.8.0"},
        "opencv": {
            "version": "4.8.0",
            "path_prefix": "/usr/lib/python3.10/dist-packages/",
            "gstreamer": "1.20.3",
        },
        "required_onnxruntime_providers": ["CUDAExecutionProvider"],
    }
    actual = {
        "machine": "aarch64",
        "python": "3.10.12",
        "in_virtualenv": True,
        "l4t_release": "36.4.7",
        "project_version": "1.0.0",
        "forbidden_distributions": {},
        "cuda": {"torch_available": True, "torch_version": "12.6"},
        "packages": {"torch": "2.8.0"},
        "opencv": {
            "version": "4.8.0",
            "path": "/usr/lib/python3.10/dist-packages/cv2/__init__.py",
            "gstreamer": "1.20.3",
        },
        "onnxruntime_providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
        "errors": {},
    }

    assert compare_environment(actual, contract) == []

    actual["opencv"]["path"] = "/tmp/pip/cv2/__init__.py"
    actual["onnxruntime_providers"] = ["CPUExecutionProvider"]
    failures = compare_environment(actual, contract)

    assert any("opencv path" in failure for failure in failures)
    assert any("CUDAExecutionProvider" in failure for failure in failures)

    actual["forbidden_distributions"] = {"smartcampus-doorway": "0.1.0"}
    assert any(
        "legacy distribution smartcampus-doorway" in failure
        for failure in compare_environment(actual, contract)
    )


def test_runtime_environment_collects_the_contract_package_set(
    monkeypatch,
) -> None:
    requested: list[str] = []

    def fake_version(name: str) -> str:
        requested.append(name)
        return "1.0"

    monkeypatch.setattr(runtime_environment, "_module_version", fake_version)
    actual = runtime_environment.collect_environment(
        package_names=("convex", "torch"),
    )

    assert requested[:2] == ["convex", "torch"]
    assert actual["packages"] == {"convex": "1.0", "torch": "1.0"}


def test_bringup_requires_qualified_gpu_stack() -> None:
    bringup = (ROOT / "jetson/services/check_bringup.py").read_text(encoding="utf-8")
    contract = (ROOT / "jetson/runtime-contract.json").read_text(encoding="utf-8")

    assert "check_runtime_environment.py" in bringup
    assert "check_acceleration.py" not in bringup
    assert '"torch_available": true' in contract
    assert '"torch_version": "12.6"' in contract
