from __future__ import annotations

import json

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


def test_desktop_module_imports_without_pyside6() -> None:
    assert callable(desktop_main)
