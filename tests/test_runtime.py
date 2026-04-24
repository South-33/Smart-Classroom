from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from smartcampus.desktop import main as desktop_main
from smartcampus.identity import EnrollmentStore
from smartcampus.runtime import SmartCampusRuntime


def test_runtime_exposes_yolo26_main_presets(tmp_path) -> None:
    runtime = SmartCampusRuntime(
        jobs_dir=tmp_path / "jobs",
        benchmarks_dir=tmp_path / "benchmarks",
        runtime_dir=tmp_path / "runtime",
        enrollment_registry_path=tmp_path / "runtime" / "registry.json",
        legacy_active_enrollment_path=tmp_path / "runtime" / "legacy.json",
    )

    preset_ids = [preset["id"] for preset in runtime.get_model_presets()["presets"]]

    assert preset_ids == [
        "yolo26s-bytetrack-adaface",
        "yolo26s-bytetrack-adaface-plus",
        "yolo26s-bytetrack-insightface",
    ]


def test_runtime_can_import_and_export_backend_store(tmp_path) -> None:
    runtime = SmartCampusRuntime(
        jobs_dir=tmp_path / "jobs",
        benchmarks_dir=tmp_path / "benchmarks",
        runtime_dir=tmp_path / "runtime",
        enrollment_registry_path=tmp_path / "runtime" / "registry.json",
        legacy_active_enrollment_path=tmp_path / "runtime" / "legacy.json",
    )

    source = tmp_path / "adaface.json"
    payload = {
        "embedding_backend": "adaface-scrfd-ir101-ms1mv2",
        "identities": [{"label": "South", "embeddings": [[1.0, 0.0, 0.0]]}],
    }
    source.write_text(json.dumps(payload), encoding="utf-8")

    imported = runtime.import_enrollment_file(source)
    exported_path = runtime.export_enrollment_store("adaface-scrfd-ir101-ms1mv2", tmp_path / "export.json")
    exported = EnrollmentStore.load(exported_path)

    assert imported["embedding_backend"] == "adaface-scrfd-ir101-ms1mv2"
    assert imported["identities"] == [{"label": "South", "embedding_count": 1}]
    assert exported.embedding_backend == "adaface-scrfd-ir101-ms1mv2"
    assert exported.summaries() == [{"label": "South", "embedding_count": 1}]


def test_runtime_probe_camera_config_uses_project_config(tmp_path) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "camera": {
                    "profile_id": "lab",
                    "preferred_backend_order": ["DEFAULT"],
                    "profiles": {
                        "lab": {
                            "preferred_backend_order": ["DSHOW", "MSMF"],
                            "preferred_resolutions": [[2048, 1536]],
                            "preferred_fps": [25],
                            "prefer_mjpeg": True,
                        }
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    runtime = SmartCampusRuntime(
        jobs_dir=tmp_path / "jobs",
        benchmarks_dir=tmp_path / "benchmarks",
        runtime_dir=tmp_path / "runtime",
        config_path=config_path,
        enrollment_registry_path=tmp_path / "runtime" / "registry.json",
        legacy_active_enrollment_path=tmp_path / "runtime" / "legacy.json",
    )

    camera_config = runtime._load_probe_camera_config()

    assert camera_config.profile_id == "lab"
    assert camera_config.active_profile().preferred_backend_order == ("DSHOW", "MSMF")
    assert camera_config.active_profile().preferred_resolutions == ((2048, 1536),)


def test_preview_camera_does_not_reprobe_after_frame_failure(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = SmartCampusRuntime(
        jobs_dir=tmp_path / "jobs",
        benchmarks_dir=tmp_path / "benchmarks",
        runtime_dir=tmp_path / "runtime",
        enrollment_registry_path=tmp_path / "runtime" / "registry.json",
        legacy_active_enrollment_path=tmp_path / "runtime" / "legacy.json",
    )

    class FakeCapture:
        def __init__(self) -> None:
            self._reads = [
                (True, np.full((12, 16, 3), 127, dtype=np.uint8)),
                (False, None),
            ]
            self.released = False

        def read(self):
            if self._reads:
                return self._reads.pop(0)
            return False, None

        def get(self, _prop: int) -> float:
            return 30.0

        def release(self) -> None:
            self.released = True

    probe_calls: list[int] = []

    def fake_probe(camera_index: int):
        probe_calls.append(camera_index)
        return FakeCapture(), {
            "backend": "DSHOW",
            "fourcc": "MJPG",
            "requested_width": 1280,
            "requested_height": 720,
            "requested_fps": 30.0,
            "requested_backend": "DSHOW",
            "requested_fourcc": "MJPG",
            "profile_id": "default",
        }

    monkeypatch.setattr(runtime, "_probe_camera_capture", fake_probe)

    payload = runtime.preview_camera(0)

    assert payload["width"] == 16
    assert probe_calls == [0]

    with pytest.raises(RuntimeError, match="Camera preview frame is unavailable"):
        runtime.preview_camera(0)

    assert probe_calls == [0]
    assert runtime.preview_capture is None
    assert runtime.preview_camera_index is None


def test_preview_camera_applies_flip_from_project_config(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "camera": {
                    "flip_vertical": True,
                }
            }
        ),
        encoding="utf-8",
    )

    runtime = SmartCampusRuntime(
        jobs_dir=tmp_path / "jobs",
        benchmarks_dir=tmp_path / "benchmarks",
        runtime_dir=tmp_path / "runtime",
        config_path=config_path,
        enrollment_registry_path=tmp_path / "runtime" / "registry.json",
        legacy_active_enrollment_path=tmp_path / "runtime" / "legacy.json",
    )

    class FakeCapture:
        def read(self):
            frame = np.zeros((40, 20, 3), dtype=np.uint8)
            frame[:20, :, 1] = 255
            frame[20:, :, 2] = 255
            return True, frame

        def get(self, _prop: int) -> float:
            return 30.0

        def release(self) -> None:
            return None

    monkeypatch.setattr(
        runtime,
        "_probe_camera_capture",
        lambda _camera_index: (
            FakeCapture(),
            {
                "backend": "DSHOW",
                "fourcc": "MJPG",
                "requested_width": 20,
                "requested_height": 40,
                "requested_fps": 30.0,
                "requested_backend": "DSHOW",
                "requested_fourcc": "MJPG",
                "profile_id": "default",
            },
        ),
    )

    payload = runtime.preview_camera(0)
    decoded = cv2.imdecode(np.frombuffer(payload["frame_bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)

    assert decoded is not None
    top_half_red = float(decoded[:20, :, 2].mean())
    bottom_half_green = float(decoded[20:, :, 1].mean())
    assert top_half_red > 150.0
    assert bottom_half_green > 150.0


def test_runtime_cameras_uses_windows_name_enumeration_without_probings(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = SmartCampusRuntime(
        jobs_dir=tmp_path / "jobs",
        benchmarks_dir=tmp_path / "benchmarks",
        runtime_dir=tmp_path / "runtime",
        enrollment_registry_path=tmp_path / "runtime" / "registry.json",
        legacy_active_enrollment_path=tmp_path / "runtime" / "legacy.json",
    )

    monkeypatch.setattr(runtime, "_windows_camera_name_hints", lambda: ["USB Cam", "OBS Virtual Camera"])

    def fail_probe(_camera_index: int):
        raise AssertionError("runtime_cameras() should not probe captures when Windows names are available")

    monkeypatch.setattr(runtime, "_probe_camera_capture", fail_probe)

    payload = runtime.runtime_cameras(max_index=4)

    assert payload["cameras"] == [
        {
            "index": 0,
            "name": "USB Cam",
            "system_name_hint": "USB Cam",
            "width": None,
            "height": None,
            "fps": None,
            "backend": None,
            "fourcc": None,
            "requested_width": None,
            "requested_height": None,
            "requested_fps": None,
            "requested_backend": None,
            "requested_fourcc": None,
            "profile_id": "webcam_2k_4_3",
        },
        {
            "index": 1,
            "name": "OBS Virtual Camera",
            "system_name_hint": "OBS Virtual Camera",
            "width": None,
            "height": None,
            "fps": None,
            "backend": None,
            "fourcc": None,
            "requested_width": None,
            "requested_height": None,
            "requested_fps": None,
            "requested_backend": None,
            "requested_fourcc": None,
            "profile_id": "webcam_2k_4_3",
        },
    ]


def test_desktop_module_imports_without_pyside6() -> None:
    assert callable(desktop_main)
