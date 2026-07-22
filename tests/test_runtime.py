from __future__ import annotations

import json
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from smartcampus.desktop import build_run_config_from_preset
from smartcampus.desktop import main as desktop_main
from smartcampus.config import GuestMemoryConfig
from smartcampus.hosted_enrollment import (
    HostedEnrollmentPuller,
    HostedEnrollmentTransportError,
    _embedding_key,
    hosted_enrollment_puller_from_env,
    poll_uploaded_sessions,
    sync_enrollment_identities,
    timeline_from_frames,
)
from smartcampus.guest_memory import GuestMemoryStore, GuestSample
from smartcampus.identity import EnrollmentSample, EnrollmentStore
from smartcampus.logging_config import concise_insightface_startup
import smartcampus.runtime as runtime_module
from smartcampus.runtime import SmartCampusRuntime


def test_insightface_startup_filter_preserves_unknown_output(capsys) -> None:
    with concise_insightface_startup():
        print("Applied providers: huge internal option dump")
        print("useful unexpected message")

    captured = capsys.readouterr()
    assert "Applied providers" not in captured.out
    assert captured.out.strip() == "useful unexpected message"


def test_runtime_camera_control_persists_to_matched_device_profile(tmp_path, monkeypatch) -> None:
    import smartcampus.camera_controls as camera_controls_module

    config_path = tmp_path / "jetson_runtime_config.json"
    config_path.write_text(
        json.dumps(
            {
                "camera": {
                    "profile_id": "default",
                    "device_profiles": {"Arducam B0497": "jetson_arducam"},
                    "profiles": {
                        "jetson_arducam": {
                            "flip_vertical": False,
                            "flip_horizontal": False,
                            "low_light_denoise_enabled": True,
                            "uvc_controls": {"gain": 100},
                            "adaptive_exposure": {"available": True, "enabled": True},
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
    monkeypatch.setattr(runtime, "_camera_name_hint_for_index", lambda _index: "Arducam B0497 (USB3)")
    applied: list[tuple[int, str, object]] = []
    monkeypatch.setattr(
        camera_controls_module,
        "set_camera_control",
        lambda index, name, value: applied.append((index, name, value)),
    )
    monkeypatch.setattr(camera_controls_module, "list_camera_controls", lambda _index: [])
    adaptive_changes: list[tuple[int, bool]] = []
    monkeypatch.setattr(
        runtime.job_manager,
        "set_camera_adaptive_exposure",
        lambda index, enabled: adaptive_changes.append((index, enabled)),
    )
    denoise_changes: list[tuple[int, bool]] = []
    monkeypatch.setattr(
        runtime.job_manager,
        "set_camera_denoiser_enabled",
        lambda index, enabled: denoise_changes.append((index, enabled)),
    )

    runtime.set_camera_control(0, "gain", 321)
    runtime.set_camera_control(0, "flip_vertical", True)
    runtime.set_camera_control(0, "adaptive_exposure_enabled", False)
    runtime.set_camera_control(0, "low_light_denoise_enabled", False)

    saved = json.loads(config_path.read_text(encoding="utf-8"))
    profile = saved["camera"]["profiles"]["jetson_arducam"]
    assert applied == [(0, "gain", 321)]
    assert profile["uvc_controls"]["gain"] == 321
    assert profile["flip_vertical"] is True
    assert profile["adaptive_exposure"]["available"] is True
    assert profile["adaptive_exposure"]["enabled"] is False
    assert profile["low_light_denoise_enabled"] is False
    assert adaptive_changes == [(0, False)]
    assert denoise_changes == [(0, False)]
    controls = {item["name"]: item for item in runtime.camera_controls(0)["controls"]}
    assert controls["flip_vertical"]["value"] == 1
    assert controls["adaptive_exposure_enabled"]["value"] == 0
    assert controls["low_light_denoise_enabled"]["value"] == 0


def test_runtime_payload_resolves_resources_from_runtime_config(tmp_path) -> None:
    config_path = tmp_path / "deployment" / "config.json"
    config_path.parent.mkdir()
    config_path.write_text("{}", encoding="utf-8")
    runtime = SmartCampusRuntime(
        jobs_dir=tmp_path / "jobs",
        benchmarks_dir=tmp_path / "benchmarks",
        runtime_dir=tmp_path / "runtime",
        config_path=config_path,
        enrollment_registry_path=tmp_path / "runtime" / "registry.json",
        legacy_active_enrollment_path=tmp_path / "runtime" / "legacy.json",
    )

    config = runtime.app_config_from_payload(
        {
            "model": {
                "yolo_model": "models/person.pt",
                "tracker": "configs/tracker.yaml",
            }
        }
    )

    assert config.model.yolo_model == str((config_path.parent / "models" / "person.pt").resolve())
    assert config.model.tracker == "configs/tracker.yaml"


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
        "yolo26s-bytetrack-adaface-efficient",
        "yolo26s-bytetrack-adaface",
        "yolo26s-bytetrack-adaface-plus",
        "yolo26s-bytetrack-insightface",
    ]


def test_runtime_info_exposes_platform_and_onnxruntime(tmp_path) -> None:
    runtime = SmartCampusRuntime(
        jobs_dir=tmp_path / "jobs",
        benchmarks_dir=tmp_path / "benchmarks",
        runtime_dir=tmp_path / "runtime",
        enrollment_registry_path=tmp_path / "runtime" / "registry.json",
        legacy_active_enrollment_path=tmp_path / "runtime" / "legacy.json",
    )

    info = runtime.runtime_info()

    assert "platform" in info
    assert "machine" in info
    assert "torch_cuda_available" in info
    assert "onnxruntime_version" in info
    assert "onnxruntime_providers" in info


def test_runtime_exposes_yolo26_main_presets(tmp_path) -> None:
    runtime = SmartCampusRuntime(
        jobs_dir=tmp_path / "jobs",
        benchmarks_dir=tmp_path / "benchmarks",
        runtime_dir=tmp_path / "runtime",
        enrollment_registry_path=tmp_path / "runtime" / "registry.json",
        legacy_active_enrollment_path=tmp_path / "runtime" / "legacy.json",
    )

    preset_ids = [preset["id"] for preset in runtime.get_model_presets()["presets"]]
    assert "yolo26n-pose-bytetrack-adaface" in preset_ids
    assert "yolo26s-bytetrack-adaface-efficient" in preset_ids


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


def test_runtime_reloads_registry_when_worker_updates_file(tmp_path) -> None:
    registry_path = tmp_path / "runtime" / "registry.json"
    runtime = SmartCampusRuntime(
        jobs_dir=tmp_path / "jobs",
        benchmarks_dir=tmp_path / "benchmarks",
        runtime_dir=tmp_path / "runtime",
        enrollment_registry_path=registry_path,
        legacy_active_enrollment_path=tmp_path / "runtime" / "legacy.json",
    )

    live_store = runtime.backend_store_for_id("adaface-scrfd-ir101-ms1mv2")
    assert runtime.get_active_enrollment("adaface-scrfd-ir101-ms1mv2")["identities"] == []

    registry_path.write_text(
        json.dumps(
            {
                "stores": [
                    {
                        "embedding_backend": "adaface-scrfd-ir101-ms1mv2",
                        "identities": [{"label": "PhoneStudent", "embeddings": [[1.0, 0.0, 0.0]]}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    runtime._enrollment_registry_mtime = None

    reloaded_store = runtime.backend_store_for_id("adaface-scrfd-ir101-ms1mv2")

    assert reloaded_store is live_store
    assert live_store.summaries() == [
        {"label": "PhoneStudent", "embedding_count": 1}
    ]


def test_runtime_registry_reload_clears_a_store_without_invalidating_live_reference(tmp_path) -> None:
    registry_path = tmp_path / "runtime" / "registry.json"
    runtime = SmartCampusRuntime(
        jobs_dir=tmp_path / "jobs",
        benchmarks_dir=tmp_path / "benchmarks",
        runtime_dir=tmp_path / "runtime",
        enrollment_registry_path=registry_path,
        legacy_active_enrollment_path=tmp_path / "runtime" / "legacy.json",
    )
    backend = "adaface-scrfd-ir101-ms1mv2"
    live_store = runtime.backend_store_for_id(backend)
    live_store.upsert_embeddings("PhoneStudent", [np.array([1.0, 0.0], dtype=np.float32)], backend)
    runtime.save_enrollment_registry()

    registry_path.write_text(json.dumps({"stores": []}), encoding="utf-8")
    runtime._enrollment_registry_mtime = None

    reloaded_store = runtime.backend_store_for_id(backend)

    assert reloaded_store is live_store
    assert live_store.embedding_backend == backend
    assert live_store.summaries() == []


def test_runtime_identity_profiles_include_enrollment_and_guests(tmp_path) -> None:
    runtime = SmartCampusRuntime(
        jobs_dir=tmp_path / "jobs",
        benchmarks_dir=tmp_path / "benchmarks",
        runtime_dir=tmp_path / "runtime",
        enrollment_registry_path=tmp_path / "runtime" / "registry.json",
        legacy_active_enrollment_path=tmp_path / "runtime" / "legacy.json",
    )
    store = runtime.backend_store_for_id("adaface-scrfd-ir101-ms1mv2")
    store.upsert_samples(
        "South",
        [
            EnrollmentSample(
                embedding=np.array([1.0, 0.0], dtype=np.float32),
                quality_score=0.91,
                usefulness=0.88,
                liveness_status="live",
                liveness_score=0.92,
                embedding_norm=24.5,
                pose_bucket="frontal",
                face_size=116,
                frame_index=3,
                timestamp_ms=1200.0,
                bucket="frontal",
                face_confidence=0.97,
                blur_score=72.0,
                brightness_score=0.74,
            )
        ],
        "adaface-scrfd-ir101-ms1mv2",
    )
    runtime.guest_memory_store = GuestMemoryStore(config=GuestMemoryConfig(enabled=True))
    runtime.guest_memory_store.remember(
        GuestSample(
            embedding=np.array([0.0, 1.0], dtype=np.float32),
            quality_score=0.9,
            usefulness=0.9,
            liveness_status="live",
            liveness_score=0.9,
            embedding_norm=25.0,
            pose_bucket="frontal",
            face_size=96,
            frame_index=1,
            timestamp_ms=0.0,
            source_track_id=2,
        ),
        embedding_backend="adaface-scrfd-ir101-ms1mv2",
    )

    payload = runtime.get_identity_profiles("adaface-scrfd-ir101-ms1mv2")

    assert {(profile["kind"], profile["label"]) for profile in payload["profiles"]} == {
        ("enrollment", "South"),
        ("guest", "Guest-0001"),
    }
    assert all("rating" in profile for profile in payload["profiles"])
    enrollment_profile = next(profile for profile in payload["profiles"] if profile["kind"] == "enrollment")
    assert enrollment_profile["metadata"] == "samples"
    assert enrollment_profile["sample_count"] == 1
    assert enrollment_profile["rating"]["sample_ratings"][0]["pose_bucket"] == "frontal"
    assert "metadata_missing" not in enrollment_profile["rating"]["sample_ratings"][0]["reasons"]


def test_enrollment_rating_cache_persists_and_refreshes_for_confusion_risk(tmp_path) -> None:
    registry_path = tmp_path / "runtime" / "registry.json"
    runtime = SmartCampusRuntime(
        jobs_dir=tmp_path / "jobs",
        benchmarks_dir=tmp_path / "benchmarks",
        runtime_dir=tmp_path / "runtime",
        enrollment_registry_path=registry_path,
        legacy_active_enrollment_path=tmp_path / "runtime" / "legacy.json",
    )
    backend = "adaface-scrfd-ir101-ms1mv2"
    store = runtime.backend_store_for_id(backend)
    store.upsert_samples(
        "South",
        [
            EnrollmentSample(embedding=np.array([1.0, 0.0], dtype=np.float32), quality_score=0.9, pose_bucket="frontal"),
            EnrollmentSample(
                embedding=np.array([0.99, 0.01], dtype=np.float32),
                quality_score=0.9,
                pose_bucket="template",
                is_template=True,
            ),
        ],
        backend,
    )
    runtime.enrollment_registry.save(registry_path)

    first = runtime.get_identity_profiles(backend)["profiles"][0]
    second = runtime.get_identity_profiles(backend)["profiles"][0]

    assert first["rating_cached"] is False
    assert second["rating_cached"] is True
    assert first["embedding_count"] == 2
    assert first["captured_embedding_count"] == 1
    assert first["template_embedding_count"] == 1
    assert first["rating"]["sample_count"] == 1

    restarted = SmartCampusRuntime(
        jobs_dir=tmp_path / "jobs-2",
        benchmarks_dir=tmp_path / "benchmarks-2",
        runtime_dir=tmp_path / "runtime",
        enrollment_registry_path=registry_path,
        legacy_active_enrollment_path=tmp_path / "runtime" / "legacy.json",
    )
    assert restarted.get_identity_profiles(backend)["profiles"][0]["rating_cached"] is True

    restarted.backend_store_for_id(backend).upsert_embeddings(
        "NearSouth", [np.array([0.999, 0.01], dtype=np.float32)], backend
    )
    refreshed = restarted.get_identity_profiles(backend)["profiles"]
    south = next(profile for profile in refreshed if profile["label"] == "South")
    assert south["rating_cached"] is False
    assert south["rating"]["status"] == "confusion_risk"


def test_hosted_identity_rename_and_clear_update_cloud_before_local(tmp_path) -> None:
    runtime = SmartCampusRuntime(
        jobs_dir=tmp_path / "jobs",
        benchmarks_dir=tmp_path / "benchmarks",
        runtime_dir=tmp_path / "runtime",
        enrollment_registry_path=tmp_path / "runtime" / "registry.json",
        legacy_active_enrollment_path=tmp_path / "runtime" / "legacy.json",
    )
    backend = "adaface-scrfd-ir101-ms1mv2"
    runtime.backend_store_for_id(backend).upsert_embeddings(
        "OldName", [np.ones(2, dtype=np.float32)], backend
    )
    puller = HostedEnrollmentPuller(
        runtime=runtime,
        convex_url="https://example.convex.cloud",
        worker_token="secret-token",
    )

    class RecordingClient:
        def __init__(self) -> None:
            self.calls = []

        def mutation(self, path, args):
            self.calls.append((path, args))
            return {}

    client = RecordingClient()
    puller.client = client

    puller.rename_identity(backend, "OldName", "NewName")
    assert [call[0] for call in client.calls[:2]] == [
        "identitySync:mergeForWorker",
        "identitySync:renameForWorker",
    ]
    assert runtime.backend_store_for_id(backend).summaries() == [{"label": "NewName", "embedding_count": 1}]

    puller.clear_backend(backend)
    assert client.calls[2][0] == "identitySync:clearBackendForWorker"
    assert client.calls[2][1]["labels"] == ["NewName"]
    assert runtime.backend_store_for_id(backend).summaries() == []


def test_runtime_guest_profile_reports_possible_enrollment_match(tmp_path) -> None:
    runtime = SmartCampusRuntime(
        jobs_dir=tmp_path / "jobs",
        benchmarks_dir=tmp_path / "benchmarks",
        runtime_dir=tmp_path / "runtime",
        enrollment_registry_path=tmp_path / "runtime" / "registry.json",
        legacy_active_enrollment_path=tmp_path / "runtime" / "legacy.json",
    )
    backend = "adaface-scrfd-ir101-ms1mv2"
    store = runtime.backend_store_for_id(backend)
    store.upsert_embeddings(
        "demo-student",
        [np.array([1.0, 0.0], dtype=np.float32), np.array([0.99, 0.08], dtype=np.float32)],
        backend,
    )
    runtime.guest_memory_store = GuestMemoryStore(config=GuestMemoryConfig(enabled=True))
    for index, embedding in enumerate((np.array([0.92, 0.38], dtype=np.float32), np.array([0.94, 0.34], dtype=np.float32))):
        runtime.guest_memory_store.remember(
            GuestSample(
                embedding=embedding / np.linalg.norm(embedding),
                quality_score=0.78,
                usefulness=0.76,
                liveness_status="live",
                liveness_score=0.8,
                embedding_norm=24.0,
                pose_bucket="frontal",
                face_size=96,
                frame_index=index,
                timestamp_ms=float(index * 500),
                source_track_id=2,
            ),
            embedding_backend=backend,
        )

    payload = runtime.get_identity_profiles(backend)
    guest_profile = next(profile for profile in payload["profiles"] if profile["kind"] == "guest")

    assert guest_profile["possible_matches"][0]["label"] == "demo-student"
    assert guest_profile["possible_matches"][0]["status"] in {"possible_same_person", "likely_same_person"}
    assert guest_profile["possible_matches"][0]["action"] in {"collect_more_evidence", "review_merge"}


def test_hosted_enrollment_puller_from_env_reads_convex_settings(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = SmartCampusRuntime(
        jobs_dir=tmp_path / "jobs",
        benchmarks_dir=tmp_path / "benchmarks",
        runtime_dir=tmp_path / "runtime",
        enrollment_registry_path=tmp_path / "runtime" / "registry.json",
        legacy_active_enrollment_path=tmp_path / "runtime" / "legacy.json",
    )

    monkeypatch.delenv("CONVEX_URL", raising=False)
    monkeypatch.delenv("VITE_CONVEX_URL", raising=False)
    monkeypatch.delenv("MODEL_WORKER_TOKEN", raising=False)

    assert hosted_enrollment_puller_from_env(runtime, env_paths=[]) is None

    monkeypatch.setenv("CONVEX_URL", "https://example.convex.cloud")
    monkeypatch.setenv("MODEL_WORKER_TOKEN", "secret-token")
    puller = hosted_enrollment_puller_from_env(runtime, limit=7, logger=lambda _message: None, env_paths=[])

    assert puller is not None
    assert puller.convex_url == "https://example.convex.cloud"
    assert puller.worker_token == "secret-token"
    assert puller.limit == 7


def test_hosted_enrollment_puller_from_env_reads_local_web_env_file(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = SmartCampusRuntime(
        jobs_dir=tmp_path / "jobs",
        benchmarks_dir=tmp_path / "benchmarks",
        runtime_dir=tmp_path / "runtime",
        enrollment_registry_path=tmp_path / "runtime" / "registry.json",
        legacy_active_enrollment_path=tmp_path / "runtime" / "legacy.json",
    )
    env_path = tmp_path / ".env.local"
    env_path.write_text(
        "\n".join(
            [
                "VITE_CONVEX_URL=https://local-file.convex.cloud",
                "MODEL_WORKER_TOKEN=file-token",
                "VITE_ENROLLMENT_STORAGE=convex-r2",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("CONVEX_URL", raising=False)
    monkeypatch.delenv("VITE_CONVEX_URL", raising=False)
    monkeypatch.delenv("MODEL_WORKER_TOKEN", raising=False)

    puller = hosted_enrollment_puller_from_env(runtime, logger=lambda _message: None, env_paths=[env_path])

    assert puller is not None
    assert puller.convex_url == "https://local-file.convex.cloud"
    assert puller.worker_token == "file-token"


def test_hosted_enrollment_timeline_matches_frame_file_sampling() -> None:
    frames = [
        {"poseBucket": "frontal", "timestampMs": 2200.0},
        {"poseBucket": "left_34", "timestampMs": 3600.0},
        {"poseBucket": "left", "timestampMs": 5100.0},
        {"poseBucket": "right_34", "timestampMs": 6500.0},
        {"poseBucket": "right", "timestampMs": 8000.0},
        {"poseBucket": "vertical", "timestampMs": 9400.0},
    ]

    timeline = timeline_from_frames(frames)
    duration_ms = max(1.0, len(frames) * 0.35) * 1000.0
    synthetic_timestamps = [
        (index / max(len(frames) - 1, 1)) * duration_ms
        for index in range(len(frames))
    ]

    assert [item["bucket"] for item in timeline] == [
        "frontal",
        "left_34",
        "left",
        "right_34",
        "right",
        "vertical",
    ]
    for timestamp_ms, item in zip(synthetic_timestamps, timeline):
        assert item["start_ms"] <= timestamp_ms <= item["end_ms"]
        assert item["trusted_pose"] is True


def test_hosted_enrollment_timeline_preserves_compact_phone_guidance() -> None:
    frames = [
        {
            "poseBucket": "left",
            "timestampMs": 1000.0,
            "guidance": {
                "poseBucket": "left",
                "yaw": -47.25,
                "pitch": 3.5,
                "roll": 1.0,
                "centerOffset": 0.08,
                "scale": 0.42,
                "brightnessMean": 119.4,
                "brightnessStd": 34.7,
                "blurScore": 86.2,
                "stability": 0.91,
                "faceCount": 1,
                "guideOk": True,
                "holdProgress": 1.0,
                "allLandmarks": [{"x": 0.1, "y": 0.2}],
            },
        },
    ]

    timeline = timeline_from_frames(frames)

    assert timeline[0]["guidance"] == {
        "poseBucket": "left",
        "yaw": -47.25,
        "pitch": 3.5,
        "roll": 1.0,
        "centerOffset": 0.08,
        "scale": 0.42,
        "brightnessMean": 119.4,
        "brightnessStd": 34.7,
        "blurScore": 86.2,
        "stability": 0.91,
        "faceCount": 1.0,
        "guideOk": True,
        "holdProgress": 1.0,
    }
    assert "allLandmarks" not in timeline[0]["guidance"]


def test_hosted_enrollment_puller_background_loop_processes_sessions(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = SmartCampusRuntime(
        jobs_dir=tmp_path / "jobs",
        benchmarks_dir=tmp_path / "benchmarks",
        runtime_dir=tmp_path / "runtime",
        enrollment_registry_path=tmp_path / "runtime" / "registry.json",
        legacy_active_enrollment_path=tmp_path / "runtime" / "legacy.json",
    )

    puller = HostedEnrollmentPuller(
        runtime=runtime,
        convex_url="https://example.convex.cloud",
        worker_token="secret-token",
        poll_seconds=0.5,
        limit=2,
        logger=lambda _message: None,
    )
    calls: list[tuple[str, str | None, int]] = []

    def fake_poll(client, runtime_arg, token, limit):
        assert runtime_arg is runtime
        calls.append((client.url, token, limit))
        puller._stop_event.set()
        return 2

    monkeypatch.setattr("smartcampus.hosted_enrollment.poll_uploaded_sessions", fake_poll)
    monkeypatch.setattr("smartcampus.hosted_enrollment.sync_enrollment_identities", lambda *_args: 0)
    monkeypatch.setattr(runtime, "system_resources", lambda: {"memory_pressure": "normal"})

    puller.start()
    deadline = time.time() + 2.0
    while puller.snapshot()["running"] and time.time() < deadline:
        time.sleep(0.05)
    puller.stop()

    assert calls == [("https://example.convex.cloud", "secret-token", 2)]
    assert puller.snapshot()["last_result"] == "processed"
    assert puller.snapshot()["last_processed_count"] == 2


def test_hosted_enrollment_waits_until_live_face_embedder_is_registered(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = SmartCampusRuntime(
        jobs_dir=tmp_path / "jobs",
        benchmarks_dir=tmp_path / "benchmarks",
        runtime_dir=tmp_path / "runtime",
        enrollment_registry_path=tmp_path / "runtime" / "registry.json",
        legacy_active_enrollment_path=tmp_path / "runtime" / "legacy.json",
    )
    puller = HostedEnrollmentPuller(
        runtime=runtime,
        convex_url="https://example.convex.cloud",
        worker_token="secret-token",
    )
    monkeypatch.setattr(runtime, "has_active_inference_jobs", lambda: True)
    monkeypatch.setattr(runtime, "active_face_embedder", lambda: None)
    monkeypatch.setattr(runtime, "system_resources", lambda: {"memory_pressure": "normal"})
    monkeypatch.setattr(
        "smartcampus.hosted_enrollment.sync_enrollment_identities",
        lambda *_args: (_ for _ in ()).throw(
            AssertionError("identity sync must wait until the shared face stack is ready")
        ),
    )

    def fail_if_polled(*_args, **_kwargs):
        raise AssertionError("hosted face processing must wait for the shared face stack")

    monkeypatch.setattr("smartcampus.hosted_enrollment.poll_uploaded_sessions", fail_if_polled)

    assert puller.poll_once() == 0
    assert puller.snapshot()["last_result"] == "waiting_for_live_run"
    assert puller.snapshot()["last_synced_identity_count"] == 0


def test_jetson_hosted_enrollment_never_builds_a_startup_face_stack(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = SmartCampusRuntime(
        jobs_dir=tmp_path / "jobs",
        benchmarks_dir=tmp_path / "benchmarks",
        runtime_dir=tmp_path / "runtime",
        enrollment_registry_path=tmp_path / "runtime" / "registry.json",
        legacy_active_enrollment_path=tmp_path / "runtime" / "legacy.json",
    )
    puller = HostedEnrollmentPuller(
        runtime=runtime,
        convex_url="https://example.convex.cloud",
        worker_token="secret-token",
    )
    monkeypatch.setattr(runtime, "has_active_inference_jobs", lambda: False)
    monkeypatch.setattr(runtime, "active_face_embedder", lambda: None)
    monkeypatch.setattr(runtime, "system_resources", lambda: {"memory_pressure": "normal"})
    monkeypatch.setattr("smartcampus.hosted_enrollment.is_jetson", lambda: True)
    monkeypatch.setattr(
        "smartcampus.hosted_enrollment.sync_enrollment_identities",
        lambda *_args: (_ for _ in ()).throw(AssertionError("must wait for the live Jetson stack")),
    )

    assert puller.poll_once() == 0
    assert puller.snapshot()["last_result"] == "waiting_for_live_run"


def test_hosted_enrollment_borrows_live_face_embedder_one_session_at_a_time(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = SmartCampusRuntime(
        jobs_dir=tmp_path / "jobs",
        benchmarks_dir=tmp_path / "benchmarks",
        runtime_dir=tmp_path / "runtime",
        enrollment_registry_path=tmp_path / "runtime" / "registry.json",
        legacy_active_enrollment_path=tmp_path / "runtime" / "legacy.json",
    )
    puller = HostedEnrollmentPuller(
        runtime=runtime,
        convex_url="https://example.convex.cloud",
        worker_token="secret-token",
        limit=4,
    )
    live_embedder = object()
    calls = []
    sync_results = iter((2, 1))

    monkeypatch.setattr(runtime, "has_active_inference_jobs", lambda: True)
    monkeypatch.setattr(runtime, "active_face_embedder", lambda: live_embedder)
    monkeypatch.setattr(runtime, "system_resources", lambda: {"memory_pressure": "normal"})
    monkeypatch.setattr(
        "smartcampus.hosted_enrollment.sync_enrollment_identities",
        lambda *_args: next(sync_results),
    )

    def fake_poll(client, runtime_arg, token, limit, **kwargs):
        calls.append((client.url, runtime_arg, token, limit, kwargs))
        return 1

    monkeypatch.setattr("smartcampus.hosted_enrollment.poll_uploaded_sessions", fake_poll)

    assert puller.poll_once() == 1
    assert calls == [
        (
            "https://example.convex.cloud",
            runtime,
            "secret-token",
            1,
            {
                "shared_embedder": live_embedder,
                "allow_embedder_creation": False,
            },
        )
    ]
    assert puller.snapshot()["last_synced_identity_count"] == 3


def test_hosted_enrollment_defers_when_system_memory_is_low(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = SmartCampusRuntime(
        jobs_dir=tmp_path / "jobs",
        benchmarks_dir=tmp_path / "benchmarks",
        runtime_dir=tmp_path / "runtime",
        enrollment_registry_path=tmp_path / "runtime" / "registry.json",
        legacy_active_enrollment_path=tmp_path / "runtime" / "legacy.json",
    )
    puller = HostedEnrollmentPuller(
        runtime=runtime,
        convex_url="https://example.convex.cloud",
        worker_token="secret-token",
    )
    monkeypatch.setattr(runtime, "has_active_inference_jobs", lambda: False)
    monkeypatch.setattr(runtime, "system_resources", lambda: {"memory_pressure": "warning"})
    monkeypatch.setattr(
        "smartcampus.hosted_enrollment.sync_enrollment_identities",
        lambda *_args: (_ for _ in ()).throw(
            AssertionError("identity sync must also wait for memory pressure to clear")
        ),
    )
    monkeypatch.setattr(
        "smartcampus.hosted_enrollment.poll_uploaded_sessions",
        lambda *_args: (_ for _ in ()).throw(AssertionError("GPU work must wait for memory")),
    )

    assert puller.poll_once() == 0
    assert puller.snapshot()["last_result"] == "waiting_for_memory"
    assert puller.snapshot()["last_synced_identity_count"] == 0


def test_hosted_enrollment_uses_live_embedder_during_memory_warning(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = SmartCampusRuntime(
        jobs_dir=tmp_path / "jobs",
        benchmarks_dir=tmp_path / "benchmarks",
        runtime_dir=tmp_path / "runtime",
        enrollment_registry_path=tmp_path / "runtime" / "registry.json",
        legacy_active_enrollment_path=tmp_path / "runtime" / "legacy.json",
    )
    puller = HostedEnrollmentPuller(
        runtime=runtime,
        convex_url="https://example.convex.cloud",
        worker_token="secret-token",
    )
    live_embedder = object()
    calls = []
    monkeypatch.setattr(runtime, "has_active_inference_jobs", lambda: True)
    monkeypatch.setattr(runtime, "active_face_embedder", lambda: live_embedder)
    monkeypatch.setattr(runtime, "system_resources", lambda: {"memory_pressure": "warning"})
    monkeypatch.setattr("smartcampus.hosted_enrollment.sync_enrollment_identities", lambda *_args: 0)

    def fake_poll(*_args, **kwargs):
        calls.append(kwargs)
        return 1

    monkeypatch.setattr("smartcampus.hosted_enrollment.poll_uploaded_sessions", fake_poll)

    assert puller.poll_once() == 1
    assert calls == [{"shared_embedder": live_embedder, "allow_embedder_creation": False}]


def test_hosted_enrollment_transport_failure_is_requeued_and_propagated(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = SmartCampusRuntime(
        jobs_dir=tmp_path / "jobs",
        benchmarks_dir=tmp_path / "benchmarks",
        runtime_dir=tmp_path / "runtime",
        enrollment_registry_path=tmp_path / "runtime" / "registry.json",
        legacy_active_enrollment_path=tmp_path / "runtime" / "legacy.json",
    )

    class Client:
        def __init__(self) -> None:
            self.mutations = []

        def query(self, path, _args):
            assert path == "enrollment:listUploadedSessionsForWorker"
            return [{"_id": "session-1"}]

        def mutation(self, path, args):
            self.mutations.append((path, args))

    client = Client()
    monkeypatch.setattr("smartcampus.backends.factory.create_face_embedder", lambda _config: object())
    monkeypatch.setattr(
        "smartcampus.hosted_enrollment.process_uploaded_session",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            HostedEnrollmentTransportError("temporary R2 outage")
        ),
    )

    with pytest.raises(HostedEnrollmentTransportError, match="temporary R2 outage"):
        poll_uploaded_sessions(client, runtime, "secret-token", 3)

    assert client.mutations == [
        (
            "enrollment:retrySessionForWorker",
            {"sessionId": "session-1", "workerToken": "secret-token"},
        )
    ]


def test_hosted_enrollment_poll_loop_backs_off_and_reports_recovery(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = SmartCampusRuntime(
        jobs_dir=tmp_path / "jobs",
        benchmarks_dir=tmp_path / "benchmarks",
        runtime_dir=tmp_path / "runtime",
        enrollment_registry_path=tmp_path / "runtime" / "registry.json",
        legacy_active_enrollment_path=tmp_path / "runtime" / "legacy.json",
    )
    messages = []
    puller = HostedEnrollmentPuller(
        runtime=runtime,
        convex_url="https://example.convex.cloud",
        worker_token="secret-token",
        poll_seconds=0.5,
        max_backoff_seconds=4.0,
        logger=messages.append,
    )
    attempts = 0
    waits = []

    def fake_poll_once():
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise HostedEnrollmentTransportError("network offline")
        puller._stop_event.set()
        return 0

    monkeypatch.setattr(puller, "poll_once", fake_poll_once)
    monkeypatch.setattr(puller._stop_event, "wait", lambda seconds: waits.append(seconds) or False)

    puller._run()

    assert waits[:2] == [0.5, 1.0]
    assert any("failure 1" in message and "0.5s" in message for message in messages)
    assert any("failure 2" in message and "1s" in message for message in messages)
    assert any("recovered after 2 failed poll(s)" in message for message in messages)
    assert puller.snapshot()["consecutive_failures"] == 0


class _IdentitySyncClient:
    def __init__(self, records: dict[str, list[dict]] | None = None) -> None:
        self.records = records or {}
        self.mutations: list[dict] = []

    def query(self, path: str, args: dict):
        assert args["workerToken"] == "secret-token"
        if path == "identitySync:listDeletionsForWorker":
            return []
        if path == "identitySync:listBackendsForWorker":
            return sorted(self.records)
        if path == "identitySync:listForWorker":
            return list(self.records.get(args["embeddingBackend"], []))
        raise AssertionError(path)

    def mutation(self, path: str, args: dict):
        assert path == "identitySync:mergeForWorker"
        assert args["workerToken"] == "secret-token"
        self.mutations.append(args)
        record = {
            "embeddingBackend": args["embeddingBackend"],
            "label": args["label"],
            "embeddings": args["embeddings"],
            "embeddingKeys": args["embeddingKeys"],
            "contentHash": args["contentHash"],
            "revision": 1,
        }
        self.records.setdefault(args["embeddingBackend"], []).append(record)
        return record


def test_identity_sync_applies_cloud_deletion_tombstone(tmp_path) -> None:
    runtime = SmartCampusRuntime(
        jobs_dir=tmp_path / "jobs",
        benchmarks_dir=tmp_path / "benchmarks",
        runtime_dir=tmp_path / "runtime",
        enrollment_registry_path=tmp_path / "runtime" / "registry.json",
        legacy_active_enrollment_path=tmp_path / "runtime" / "legacy.json",
    )
    backend = "adaface-scrfd-ir101-ms1mv2"
    runtime.backend_store_for_id(backend).upsert_embeddings(
        "student-1", [np.ones(512, dtype=np.float32)], backend
    )

    class TombstoneClient(_IdentitySyncClient):
        def query(self, path: str, args: dict):
            if path == "identitySync:listDeletionsForWorker":
                return [{"embeddingBackend": backend, "label": "student-1"}]
            return super().query(path, args)

    changed = sync_enrollment_identities(TombstoneClient(), runtime, "secret-token")

    assert changed == 1
    assert runtime.backend_store_for_id(backend).summaries() == []
    assert runtime.enrollment_registry_path.exists()

def test_identity_sync_pulls_backend_specific_cloud_identity(tmp_path) -> None:
    runtime = SmartCampusRuntime(
        jobs_dir=tmp_path / "jobs",
        benchmarks_dir=tmp_path / "benchmarks",
        runtime_dir=tmp_path / "runtime",
        enrollment_registry_path=tmp_path / "runtime" / "registry.json",
        legacy_active_enrollment_path=tmp_path / "runtime" / "legacy.json",
    )
    embedding = np.linspace(-0.5, 0.5, 512, dtype=np.float32)
    key = _embedding_key(embedding)
    client = _IdentitySyncClient({
        "adaface-scrfd-ir101-ms1mv2": [{
            "embeddingBackend": "adaface-scrfd-ir101-ms1mv2",
            "label": "student-1",
            "embeddings": [embedding.tolist()],
            "embeddingKeys": [key],
            "contentHash": key,
            "revision": 1,
        }]
    })

    changed = sync_enrollment_identities(client, runtime, "secret-token")

    store = runtime.backend_store_for_id("adaface-scrfd-ir101-ms1mv2")
    assert changed == 1
    assert store.summaries() == [{"label": "student-1", "embedding_count": 1}]
    assert client.mutations == []
    assert runtime.enrollment_registry_path.exists()


def test_identity_sync_publishes_only_matching_templates(tmp_path) -> None:
    runtime = SmartCampusRuntime(
        jobs_dir=tmp_path / "jobs",
        benchmarks_dir=tmp_path / "benchmarks",
        runtime_dir=tmp_path / "runtime",
        enrollment_registry_path=tmp_path / "runtime" / "registry.json",
        legacy_active_enrollment_path=tmp_path / "runtime" / "legacy.json",
    )
    backend = "adaface-scrfd-ir101-ms1mv2"
    embedding = np.ones(512, dtype=np.float32)
    runtime.backend_store_for_id(backend).upsert_samples(
        "student-1",
        [EnrollmentSample(embedding=embedding, quality_score=0.91, pose_bucket="frontal")],
        backend,
    )
    client = _IdentitySyncClient()

    changed = sync_enrollment_identities(client, runtime, "secret-token")

    assert changed == 1
    assert len(client.mutations) == 1
    mutation = client.mutations[0]
    assert mutation["embeddingBackend"] == backend
    assert mutation["label"] == "student-1"
    assert mutation["embeddingKeys"] == [_embedding_key(embedding)]
    assert "samples" not in mutation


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


def test_preview_camera_runs_and_closes_scene_exposure_controller(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    import smartcampus.adaptive_exposure as exposure_module

    runtime = SmartCampusRuntime(
        jobs_dir=tmp_path / "jobs",
        benchmarks_dir=tmp_path / "benchmarks",
        runtime_dir=tmp_path / "runtime",
        enrollment_registry_path=tmp_path / "runtime" / "registry.json",
        legacy_active_enrollment_path=tmp_path / "runtime" / "legacy.json",
    )

    class FakeCapture:
        def read(self):
            return True, np.full((12, 16, 3), 240, dtype=np.uint8)

        def get(self, _prop: int) -> float:
            return 30.0

        def release(self) -> None:
            pass

    class FakeController:
        def __init__(self) -> None:
            self.observations: list[tuple[tuple[int, ...], tuple, float, int | None]] = []
            self.closed = False

        def observe(self, frame, snapshots, *, captured_at, frame_id):
            self.observations.append((frame.shape, tuple(snapshots), captured_at, frame_id))
            return {"adaptive_exposure_source": "scene", "adaptive_exposure_exposure": 120}

        def close(self) -> None:
            self.closed = True

    controller = FakeController()
    monkeypatch.setattr(runtime, "_probe_camera_capture", lambda _index: (FakeCapture(), None))
    monkeypatch.setattr(
        exposure_module,
        "create_adaptive_exposure_controller",
        lambda _index, _profile: controller,
    )

    payload = runtime.preview_camera(0)

    assert len(controller.observations) == 1
    shape, snapshots, captured_at, frame_id = controller.observations[0]
    assert shape == (12, 16, 3)
    assert snapshots == ()
    assert captured_at > 0.0
    assert frame_id is None
    assert payload["adaptive_exposure_source"] == "scene"
    assert runtime.job_manager._adaptive_exposure_controllers[0] is controller

    runtime.stop_camera_preview(0)

    assert controller.closed is True
    assert 0 not in runtime.job_manager._adaptive_exposure_controllers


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
    frame = payload["frame"]

    assert frame is not None
    top_half_red = float(frame[:20, :, 2].mean())
    bottom_half_green = float(frame[20:, :, 1].mean())
    assert top_half_red > 150.0
    assert bottom_half_green > 150.0


def test_preview_camera_applies_configured_low_light_denoise(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "camera": {
                    "low_light_denoise_enabled": True,
                    "low_light_denoise_trigger_on": 2.0,
                    "low_light_denoise_trigger_off": 1.0,
                    "low_light_denoise_processing_size": [160, 90],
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
            rng = np.random.default_rng(33)
            frame = np.full((240, 320, 3), 8, dtype=np.uint8)
            frame[:, :, 1] = rng.integers(0, 35, size=(240, 320), dtype=np.uint8)
            frame[:, :, 2] = rng.integers(0, 45, size=(240, 320), dtype=np.uint8)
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
                "fourcc": "YUY2",
                "requested_width": 320,
                "requested_height": 240,
                "requested_fps": 30.0,
                "requested_backend": "DSHOW",
                "requested_fourcc": "YUY2",
                "profile_id": "default",
            },
        ),
    )

    payload = runtime.preview_camera(0)

    assert payload["camera_denoise_active"] is True
    assert payload["camera_denoise_metric"] > 2.0
    assert payload["camera_denoise_ms"] >= 0.0


def test_preview_camera_keeps_independent_sessions_per_camera(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = SmartCampusRuntime(
        jobs_dir=tmp_path / "jobs",
        benchmarks_dir=tmp_path / "benchmarks",
        runtime_dir=tmp_path / "runtime",
        enrollment_registry_path=tmp_path / "runtime" / "registry.json",
        legacy_active_enrollment_path=tmp_path / "runtime" / "legacy.json",
    )

    captures: dict[int, object] = {}

    class FakeCapture:
        def __init__(self, camera_index: int) -> None:
            self.camera_index = camera_index
            self.released = False

        def read(self):
            frame = np.full((8, 8, 3), self.camera_index * 40, dtype=np.uint8)
            return True, frame

        def get(self, _prop: int) -> float:
            return 30.0 + self.camera_index

        def release(self) -> None:
            self.released = True

    def fake_probe(camera_index: int):
        capture = FakeCapture(camera_index)
        captures[camera_index] = capture
        return capture, {
            "backend": "DSHOW",
            "fourcc": "MJPG",
            "requested_width": 8,
            "requested_height": 8,
            "requested_fps": 30.0,
            "requested_backend": "DSHOW",
            "requested_fourcc": "MJPG",
            "profile_id": "default",
        }

    monkeypatch.setattr(runtime, "_probe_camera_capture", fake_probe)

    payload_a = runtime.preview_camera(0)
    payload_b = runtime.preview_camera(1)

    assert payload_a["fps"] == 30.0
    assert payload_b["fps"] == 31.0
    assert sorted(runtime.preview_sessions.keys()) == [0, 1]

    runtime.stop_camera_preview(0)

    assert 0 not in runtime.preview_sessions
    assert 1 in runtime.preview_sessions
    assert captures[0].released is True
    assert captures[1].released is False


def test_preview_camera_exposes_frame_sequence_when_capture_supports_it(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = SmartCampusRuntime(
        jobs_dir=tmp_path / "jobs",
        benchmarks_dir=tmp_path / "benchmarks",
        runtime_dir=tmp_path / "runtime",
        enrollment_registry_path=tmp_path / "runtime" / "registry.json",
        legacy_active_enrollment_path=tmp_path / "runtime" / "legacy.json",
    )

    class FakeCapture:
        def __init__(self) -> None:
            self.last_delivered_frame_counter = 7
            self.last_delivered_frame_timestamp_ms = 1234.56

        def read(self):
            frame = np.full((8, 8, 3), 127, dtype=np.uint8)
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
                "requested_width": 8,
                "requested_height": 8,
                "requested_fps": 30.0,
                "requested_backend": "DSHOW",
                "requested_fourcc": "MJPG",
                "profile_id": "default",
            },
        ),
    )

    payload = runtime.preview_camera(0)

    assert payload["frame_sequence"] == 7
    assert payload["frame_timestamp_ms"] == 1234.56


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
                "profile_id": "default",
                "doorway_role": "standalone",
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
                "profile_id": "default",
                "doorway_role": "standalone",
        },
    ]


def test_windows_camera_names_are_enumerated_in_captured_subprocess(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = SmartCampusRuntime(
        jobs_dir=tmp_path / "jobs",
        benchmarks_dir=tmp_path / "benchmarks",
        runtime_dir=tmp_path / "runtime",
        enrollment_registry_path=tmp_path / "runtime" / "registry.json",
        legacy_active_enrollment_path=tmp_path / "runtime" / "legacy.json",
    )
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(
            returncode=0,
            stdout='noisy driver output\nSMARTCAMPUS_CAMERA_NAMES=["USB Cam", "OBS Virtual Camera"]\n',
            stderr="native driver noise",
        )

    monkeypatch.setattr("smartcampus.runtime.sys.platform", "win32")
    monkeypatch.setattr("smartcampus.runtime.subprocess.run", fake_run)

    assert runtime._windows_camera_name_hints() == ["USB Cam", "OBS Virtual Camera"]
    assert runtime._windows_camera_name_hints() == ["USB Cam", "OBS Virtual Camera"]
    assert len(calls) == 1
    assert calls[0][0][:2] == [sys.executable, "-c"]
    assert calls[0][1]["capture_output"] is True


def test_runtime_cameras_resolve_device_specific_profile_ids(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "camera": {
                    "profile_id": "default",
                    "device_profiles": {
                        "16MP USB Camera": "webcam_2k_4_3",
                    },
                    "profiles": {
                        "webcam_2k_4_3": {
                            "preferred_backend_order": ["DSHOW"],
                            "preferred_resolutions": [[2048, 1536]],
                            "preferred_fps": [30],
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

    monkeypatch.setattr(runtime, "_windows_camera_name_hints", lambda: ["Integrated Camera", "16MP USB Camera"])
    monkeypatch.setattr(runtime, "_probe_camera_capture", lambda _camera_index: (_ for _ in ()).throw(AssertionError("should not probe")))

    payload = runtime.runtime_cameras(max_index=4)

    assert payload["cameras"][0]["profile_id"] == "default"
    assert payload["cameras"][1]["profile_id"] == "webcam_2k_4_3"


def test_named_windows_default_camera_uses_directshow_index_order(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = SmartCampusRuntime(
        jobs_dir=tmp_path / "jobs",
        benchmarks_dir=tmp_path / "benchmarks",
        runtime_dir=tmp_path / "runtime",
        enrollment_registry_path=tmp_path / "runtime" / "registry.json",
        legacy_active_enrollment_path=tmp_path / "runtime" / "legacy.json",
    )

    monkeypatch.setattr(runtime_module.sys, "platform", "win32")
    monkeypatch.setattr(runtime, "_windows_camera_name_hints", lambda: ["Integrated Camera", "Arducam B0497"])

    camera_config = runtime._resolved_camera_config_for_index(0)

    assert camera_config.profile_id == "integrated_camera_mirrored"
    assert camera_config.active_profile().preferred_backend_order == ("DSHOW",)
    assert camera_config.active_profile().flip_horizontal is True


def test_named_windows_device_profile_keeps_explicit_backend_order(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "camera": {
                    "profile_id": "default",
                    "device_profiles": {"Arducam B0497": "arducam_b0497_1080p60"},
                    "profiles": {
                        "arducam_b0497_1080p60": {
                            "preferred_backend_order": ["DSHOW", "MSMF", "DEFAULT"],
                            "preferred_resolutions": [[1920, 1080]],
                            "preferred_fps": [60],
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

    monkeypatch.setattr(runtime_module.sys, "platform", "win32")
    monkeypatch.setattr(runtime, "_windows_camera_name_hints", lambda: ["Integrated Camera", "Arducam B0497"])

    camera_config = runtime._resolved_camera_config_for_index(1)

    assert camera_config.profile_id == "arducam_b0497_1080p60"
    assert camera_config.active_profile().preferred_backend_order == ("DSHOW", "MSMF", "DEFAULT")


def test_linux_camera_name_hint_resolves_device_profile(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "camera": {
                    "profile_id": "default",
                    "device_profiles": {"Arducam B0497": "jetson_arducam_b0497_1080p60_yuyv"},
                    "profiles": {
                        "jetson_arducam_b0497_1080p60_yuyv": {
                            "preferred_backend_order": ["V4L2", "DEFAULT"],
                            "preferred_resolutions": [[1920, 1080]],
                            "preferred_fps": [60],
                            "fps": 60,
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

    original_read_text = runtime_module.Path.read_text

    def fake_read_text(path, *args, **kwargs):
        if str(path).replace("\\", "/").endswith("/video2/name"):
            return "Arducam B0497 (USB3 8.3MP)\n"
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(runtime_module.sys, "platform", "linux")
    monkeypatch.setattr(runtime_module.Path, "read_text", fake_read_text)

    camera_config = runtime._resolved_camera_config_for_index(2)

    assert camera_config.profile_id == "jetson_arducam_b0497_1080p60_yuyv"
    assert camera_config.active_profile().preferred_backend_order == ("V4L2", "DEFAULT")
    assert camera_config.active_profile().fps == 60.0


def test_runtime_cameras_skips_linux_metadata_video_nodes(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = SmartCampusRuntime(
        jobs_dir=tmp_path / "jobs",
        benchmarks_dir=tmp_path / "benchmarks",
        runtime_dir=tmp_path / "runtime",
        enrollment_registry_path=tmp_path / "runtime" / "registry.json",
        legacy_active_enrollment_path=tmp_path / "runtime" / "legacy.json",
    )

    class FakeCapture:
        def __init__(self, index: int) -> None:
            self.index = index

        def read(self):
            return True, np.ones((720, 1280, 3), dtype=np.uint8)

        def release(self) -> None:
            return None

    original_read_text = runtime_module.Path.read_text

    def fake_read_text(path, *args, **kwargs):
        normalized = str(path).replace("\\", "/")
        if normalized.endswith("/video0/index") or normalized.endswith("/video2/index"):
            return "0\n"
        if normalized.endswith("/video1/index") or normalized.endswith("/video3/index"):
            return "1\n"
        if normalized.endswith("/video0/name"):
            return "16MP USB Camera: 16MP USB Camer\n"
        if normalized.endswith("/video2/name"):
            return "Arducam B0497 (USB3 8.3MP)\n"
        return original_read_text(path, *args, **kwargs)

    probed: list[int] = []

    def fake_probe(camera_index: int):
        probed.append(camera_index)
        return FakeCapture(camera_index), {
            "fps": 30,
            "backend": "V4L2",
            "fourcc": "MJPG",
            "requested_width": 1280,
            "requested_height": 720,
            "requested_fps": 30,
            "requested_backend": "V4L2",
            "requested_fourcc": "MJPG",
            "profile_id": "default",
        }

    monkeypatch.setattr(runtime_module.sys, "platform", "linux")
    monkeypatch.setattr(runtime_module.Path, "read_text", fake_read_text)
    monkeypatch.setattr(runtime, "_probe_camera_capture", fake_probe)

    payload = runtime.runtime_cameras(max_index=4)

    assert probed == [0, 2]
    assert [camera["index"] for camera in payload["cameras"]] == [0, 2]
    assert payload["cameras"][0]["system_name_hint"] == "16MP USB Camera: 16MP USB Camer"
    assert payload["cameras"][1]["system_name_hint"] == "Arducam B0497 (USB3 8.3MP)"


def test_build_run_config_from_preset_keeps_project_camera_config() -> None:
    preset_config = {
        "model": {
            "preset_id": "preset-a",
            "person_confidence": 0.3,
            "yolo_model": "yolo26s.pt",
            "face_det_size": [640, 640],
        },
        "doorway": {"axis": "x"},
        "face": {"hold_threshold": 0.42, "face_check_interval": 2},
        "camera": {"profile_id": "stale-preset-camera", "preferred_resolutions": [[1920, 1080]]},
    }
    base_config = {
        "model": {
            "yolo_model": "yolo26s.engine",
            "face_det_size": [320, 320],
        },
        "camera": {
            "profile_id": "default",
            "preferred_resolutions": [[2048, 1536], [1920, 1080]],
            "device_profiles": {"16MP USB Camera": "webcam_2k_4_3"},
        },
        "liveness": {"antispoof_debug": True},
    }

    payload = build_run_config_from_preset(
        preset_config,
        base_config=base_config,
        person_confidence=0.55,
        hold_threshold=0.4,
        match_threshold=0.6,
        match_margin=0.07,
        min_face_size=48,
        face_check_interval=3,
        use_enrollment_memory=False,
    )

    assert payload["camera"] == base_config["camera"]
    assert payload["liveness"] == base_config["liveness"]
    assert payload["model"]["person_confidence"] == 0.55
    assert payload["model"]["preset_id"] == "preset-a"
    assert payload["model"]["yolo_model"] == "yolo26s.engine"
    assert payload["model"]["face_det_size"] == [320, 320]
    assert payload["face"]["use_enrollment_memory"] is False


def test_create_camera_job_resolves_device_specific_profile_id(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "camera": {
                    "profile_id": "default",
                    "device_profiles": {
                        "16MP USB Camera": "webcam_2k_4_3",
                        "Arducam B0497": "arducam_b0497_1080p60",
                    },
                    "profiles": {
                        "webcam_2k_4_3": {
                            "doorway_role": "inside_cam",
                            "preferred_backend_order": ["DSHOW"],
                            "preferred_resolutions": [[2048, 1536]],
                            "preferred_fps": [30],
                            "prefer_mjpeg": True,
                        },
                        "arducam_b0497_1080p60": {
                            "doorway_role": "outside_cam",
                            "preferred_backend_order": ["DSHOW"],
                            "preferred_resolutions": [[1920, 1080]],
                            "preferred_fps": [60],
                        },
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
    monkeypatch.setattr(runtime, "_windows_camera_name_hints", lambda: ["16MP USB Camera", "Arducam B0497"])

    captured: dict = {}

    def fake_create_camera_job(*, camera_index, config, config_payload, enrollment_store, **_kwargs):
        captured["camera_index"] = camera_index
        captured["profile_id"] = config.camera.profile_id
        captured["passage_direction"] = config.doorway.passage_direction
        captured["payload_profile_id"] = config_payload["camera"]["profile_id"]
        captured["payload_passage_direction"] = config_payload["doorway"]["passage_direction"]
        captured["backend_order"] = config.camera.active_profile().preferred_backend_order
        captured["payload_backend_order"] = tuple(config_payload["camera"]["preferred_backend_order"])
        class _Record:
            job_id = "job123"
            status = "running"
        return _Record()

    monkeypatch.setattr(runtime.job_manager, "create_camera_job", fake_create_camera_job)

    payload = runtime.create_camera_job(
        0,
        {
            "model": {"face_backend": "adaface"},
            "camera": {
                "profile_id": "default",
                "device_profiles": {
                    "16MP USB Camera": "webcam_2k_4_3",
                    "Arducam B0497": "arducam_b0497_1080p60",
                },
                "profiles": {
                    "webcam_2k_4_3": {
                        "doorway_role": "inside_cam",
                        "preferred_backend_order": ["DSHOW"],
                        "preferred_resolutions": [[2048, 1536]],
                        "preferred_fps": [30],
                        "prefer_mjpeg": True,
                    },
                    "arducam_b0497_1080p60": {
                        "doorway_role": "outside_cam",
                        "preferred_backend_order": ["DSHOW"],
                        "preferred_resolutions": [[1920, 1080]],
                        "preferred_fps": [60],
                    },
                },
            },
        },
    )

    assert payload == {"job_id": "job123", "status": "running"}
    assert captured["camera_index"] == 0
    assert captured["profile_id"] == "webcam_2k_4_3"
    assert captured["passage_direction"] == "entry"
    assert captured["payload_profile_id"] == "webcam_2k_4_3"
    assert captured["payload_passage_direction"] == "entry"
    assert captured["backend_order"] == ("DSHOW",)
    assert captured["payload_backend_order"] == ("DSHOW",)


def test_create_camera_job_pair_resolves_profile_per_slot(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "camera": {
                    "profile_id": "default",
                    "device_profiles": {
                        "16MP USB Camera": "webcam_2k_4_3",
                        "Arducam B0497": "arducam_b0497_1080p60",
                    },
                    "profiles": {
                        "webcam_2k_4_3": {
                            "doorway_role": "inside_cam",
                            "preferred_backend_order": ["DSHOW"],
                            "preferred_resolutions": [[2320, 1744], [2048, 1536]],
                            "preferred_fps": [30],
                            "prefer_mjpeg": True,
                        },
                        "arducam_b0497_1080p60": {
                            "doorway_role": "outside_cam",
                            "preferred_backend_order": ["DSHOW"],
                            "preferred_resolutions": [[1920, 1080]],
                            "preferred_fps": [60],
                        },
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
    monkeypatch.setattr(runtime_module.sys, "platform", "win32")
    monkeypatch.setattr(runtime, "_windows_camera_name_hints", lambda: ["16MP USB Camera", "Arducam B0497"])

    captured: dict[str, dict] = {}

    def fake_create_camera_job_pair(*, camera_indices, configs, config_payloads, enrollment_stores, **_kwargs):
        captured["camera_indices"] = camera_indices
        captured["profile_ids"] = {slot_id: config.camera.profile_id for slot_id, config in configs.items()}
        captured["passage_directions"] = {
            slot_id: config.doorway.passage_direction
            for slot_id, config in configs.items()
        }
        captured["camera_roles"] = {
            slot_id: config.camera.camera_role
            for slot_id, config in configs.items()
        }
        captured["backend_orders"] = {
            slot_id: config.camera.active_profile().preferred_backend_order
            for slot_id, config in configs.items()
        }
        captured["payload_profile_ids"] = {
            slot_id: config_payloads[slot_id]["camera"]["profile_id"]
            for slot_id in config_payloads
        }
        captured["payload_passage_directions"] = {
            slot_id: config_payloads[slot_id]["doorway"]["passage_direction"]
            for slot_id in config_payloads
        }
        captured["payload_camera_roles"] = {
            slot_id: config_payloads[slot_id]["camera"]["camera_role"]
            for slot_id in config_payloads
        }
        captured["payload_backend_orders"] = {
            slot_id: tuple(config_payloads[slot_id]["camera"]["preferred_backend_order"])
            for slot_id in config_payloads
        }
        captured["embedding_backends"] = {
            slot_id: enrollment_stores[slot_id].embedding_backend
            for slot_id in enrollment_stores
        }

        class _Record:
            def __init__(self, job_id: str) -> None:
                self.job_id = job_id
                self.status = "running"

        return {"A": _Record("job-a"), "B": _Record("job-b")}

    monkeypatch.setattr(runtime.job_manager, "create_camera_job_pair", fake_create_camera_job_pair)

    payload = runtime.create_camera_job_pair(
        {"A": 0, "B": 1},
        {
            "model": {"face_backend": "adaface"},
            "camera": {
                "profile_id": "default",
                "device_profiles": {
                    "16MP USB Camera": "webcam_2k_4_3",
                    "Arducam B0497": "arducam_b0497_1080p60",
                },
                "profiles": {
                    "webcam_2k_4_3": {
                        "doorway_role": "inside_cam",
                        "preferred_backend_order": ["DSHOW"],
                        "preferred_resolutions": [[2320, 1744], [2048, 1536]],
                        "preferred_fps": [30],
                        "prefer_mjpeg": True,
                    },
                    "arducam_b0497_1080p60": {
                        "doorway_role": "outside_cam",
                        "preferred_backend_order": ["DSHOW"],
                        "preferred_resolutions": [[1920, 1080]],
                        "preferred_fps": [60],
                    },
                },
            },
        },
    )

    assert payload == {
        "jobs": {
            "A": {"job_id": "job-a", "status": "running"},
            "B": {"job_id": "job-b", "status": "running"},
        }
    }
    assert captured["camera_indices"] == {"A": 0, "B": 1}
    assert captured["profile_ids"] == {"A": "webcam_2k_4_3", "B": "arducam_b0497_1080p60"}
    assert captured["passage_directions"] == {"A": "exit", "B": "entry"}
    assert captured["camera_roles"] == {"A": "inside_cam", "B": "outside_cam"}
    assert captured["payload_profile_ids"] == {
        "A": "webcam_2k_4_3",
        "B": "arducam_b0497_1080p60",
    }
    assert captured["payload_passage_directions"] == {"A": "exit", "B": "entry"}
    assert captured["payload_camera_roles"] == {"A": "inside_cam", "B": "outside_cam"}
    assert captured["backend_orders"] == {"A": ("DSHOW",), "B": ("DSHOW",)}
    assert captured["payload_backend_orders"] == {"A": ("DSHOW",), "B": ("DSHOW",)}
    assert captured["embedding_backends"] == {
        "A": "adaface-scrfd-ir101-ms1mv2",
        "B": "adaface-scrfd-ir101-ms1mv2",
    }


def test_desktop_module_imports_without_pyside6() -> None:
    assert callable(desktop_main)
