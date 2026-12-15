from __future__ import annotations

import json
from pathlib import Path
import socket
import threading
import time
from types import SimpleNamespace

import pytest
import cv2
import numpy as np

from pipeline.attendance.store import AttendanceStore, read_attendance_events
from pipeline.tracking.tracker import BatchedPersonTracker
from pipeline.runtime.ipc_contracts import ControlRequest, ControlResponse
from pipeline.runtime.config import load_production_config
from pipeline.runtime.control_ipc import ControlServer, send_control_request
from pipeline.runtime.engine import (
    CaptureWorker,
    FACE_GPU_MAX_DEFER_SECONDS,
    ProductionEngine,
    _camera_role,
    _engine_manifest_evidence,
    _refresh_exposure_metering_faces,
    _sync_exposure_if_capture_changed,
    _update_person_activity,
)
from pipeline.runtime.runtime_metrics import RollingMetric
from pipeline.runtime.gpu_queue import EnrollmentEmbedderProxy, LowPriorityGpuQueue
from pipeline.preview.publish import (
    PreviewItem,
    PreviewPublisher,
    _badge_connector,
    _place_preview_badge,
    _preview_color,
    _preview_label,
    annotate_preview,
    prepared_detector_content,
)
from pipeline.recording.publish import (
    RecordingPublishItem,
    RecordingPublisher,
    tracker_lifecycle_snapshot,
)
from pipeline.recording.ipc import request_recording_pair
from pipeline.runtime.scheduler import FramePacket, LatestFrameScheduler
from pipeline.pose.body_pose import estimate_pose_direction
from pipeline.runtime.types import PersonTrack
from pipeline.cameras.frame_lease import FrameLease
from pipeline.recognition.identity import EnrollmentRegistry, EnrollmentStore
from jetson.deploy import soak as soak_jetson_stack


def _production_payload() -> dict:
    path = Path(__file__).resolve().parents[3] / "pipeline/runtime/config.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_engine_manifest_evidence_uses_builder_sidecar(tmp_path: Path) -> None:
    engine = tmp_path / "detector.engine"
    engine.write_bytes(b"engine")
    manifest = engine.with_suffix(".engine.json")
    manifest.write_text(
        json.dumps({"task": "detect", "nms": False, "batch": 2}),
        encoding="utf-8",
    )

    evidence = _engine_manifest_evidence(str(engine))

    assert evidence is not None
    assert evidence["artifact"] == str(engine)
    assert len(evidence["artifact_sha256"]) == 64
    assert evidence["path"] == str(manifest)
    assert evidence["payload"]["nms"] is False
    assert len(evidence["manifest_sha256"]) == 64


def test_bottom_contact_remembers_capture_time_and_undoes_detector_padding() -> None:
    stream = SimpleNamespace(last_bottom_contact_at_ns=0, last_person_detected_at_ns=0)
    packet = SimpleNamespace(frame=np.zeros((1080, 1920, 3), dtype=np.uint8), captured_at=8.125)
    detections = SimpleNamespace(
        detection_rows=np.array([[0, 340, 40, 358, .2, 0]], dtype=np.float32),
        detection_frame_shape=(384, 640),
    )
    _update_person_activity(stream, packet, detections)
    assert stream.last_bottom_contact_at_ns == 8_125_000_000
    assert stream.last_person_detected_at_ns == 8_125_000_000

    packet.captured_at = 8.25
    detections.detection_rows[0, 3] = 350
    _update_person_activity(stream, packet, detections)
    assert stream.last_bottom_contact_at_ns == 8_125_000_000
    assert stream.last_person_detected_at_ns == 8_250_000_000

    _update_person_activity(stream, packet, SimpleNamespace(detection_rows=None))
    assert stream.last_bottom_contact_at_ns == 8_125_000_000
    assert stream.last_person_detected_at_ns == 8_250_000_000


@pytest.mark.parametrize(
    ("current_bbox", "face_age_frames", "expected"),
    [
        ((70, 35, 130, 105), 4, (70, 35, 130, 105)),
        (None, 0, (20, 20, 40, 40)),
        (None, 4, None),
    ],
)
def test_inside_exposure_uses_only_current_recognition_face(
    monkeypatch,
    current_bbox,
    face_age_frames,
    expected,
) -> None:
    snapshot = SimpleNamespace(
        bbox=(40, 20, 180, 190),
        pose_keypoints=((80.0, 60.0, 0.9),),
        pose_direction="FRONT",
        metering_face_bbox=(20, 20, 40, 40),
        face_bbox=(20, 20, 40, 40),
        face_age_frames=face_age_frames,
        current_pose_face_bbox=current_bbox,
    )
    stream = SimpleNamespace(
        profile=SimpleNamespace(role="inside_cam"),
    )
    monkeypatch.setattr(
        "pipeline.runtime.engine.replace",
        lambda item, **changes: SimpleNamespace(**(vars(item) | changes)),
    )

    refreshed = _refresh_exposure_metering_faces(stream, [snapshot])

    assert refreshed[0].metering_face_bbox == expected


def test_exposure_resyncs_once_per_capture_state() -> None:
    synced: list[None] = []
    stream = SimpleNamespace(
        capture=SimpleNamespace(restart_count=0, reconnect_count=0),
        exposure=SimpleNamespace(sync_from_device=lambda: synced.append(None)),
        exposure_capture_state=None,
    )

    assert _sync_exposure_if_capture_changed(stream)
    assert not _sync_exposure_if_capture_changed(stream)
    stream.capture.reconnect_count += 1
    assert _sync_exposure_if_capture_changed(stream)
    assert len(synced) == 2


def test_enabling_adaptive_restarts_only_inside_capture() -> None:
    events: list[object] = []
    engine = ProductionEngine(
        config_path=Path("pipeline/runtime/config.json"),
        registry_path=Path("registry.json"),
    )
    engine.streams = {
        "A": SimpleNamespace(
            profile=SimpleNamespace(role="inside_cam"),
            capture=SimpleNamespace(
                restart_count=0,
                reconnect_count=0,
                restart=lambda: events.append(("A", "restart")),
            ),
            exposure=SimpleNamespace(
                set_enabled=lambda value: events.append(("A", "enabled", value)),
                sync_from_device=lambda: events.append(("A", "sync")),
            ),
            exposure_capture_state=None,
        ),
        "B": SimpleNamespace(
            profile=SimpleNamespace(role="outside_cam"),
            capture=SimpleNamespace(restart=lambda: events.append(("B", "restart"))),
            exposure=SimpleNamespace(
                set_enabled=lambda value: events.append(("B", "enabled", value))
            ),
        ),
    }

    inside = engine._dispatch_control(
        ControlRequest.create("camera.exposure.set_enabled", {"slot_id": "A", "enabled": True})
    )
    outside = engine._dispatch_control(
        ControlRequest.create("camera.exposure.set_enabled", {"slot_id": "B", "enabled": True})
    )

    assert events == [
        ("A", "enabled", False),
        ("A", "restart"),
        ("A", "sync"),
        ("A", "enabled", True),
        ("B", "enabled", True),
    ]
    assert inside == {"slot_id": "A", "enabled": True, "capture_restarted": True}
    assert outside == {"slot_id": "B", "enabled": True, "capture_restarted": False}


def test_preview_bbox_smoothing_changes_only_presentation_geometry(tmp_path: Path) -> None:
    publisher = PreviewPublisher(
        ("A",),
        ipc_dir=tmp_path,
        bbox_smoothing_beta=0.5,
    )
    first = SimpleNamespace(track_id=7, bbox=(0, 10, 100, 210))
    second = SimpleNamespace(track_id=7, bbox=(20, 10, 120, 210))
    try:
        first_boxes = publisher._presentation_boxes("A", 1, (first,), smooth=True)
        second_boxes = publisher._presentation_boxes("A", 2, (second,), smooth=True)

        assert first_boxes[7] == (0, 10, 100, 210)
        assert second_boxes[7] == (10, 10, 110, 210)
        assert second.bbox == (20, 10, 120, 210)
    finally:
        publisher.close()


def test_preview_pose_debug_resets_box_smoothing_to_raw_geometry(tmp_path: Path) -> None:
    publisher = PreviewPublisher(
        ("A",),
        ipc_dir=tmp_path,
        bbox_smoothing_beta=0.5,
    )
    try:
        publisher._presentation_boxes(
            "A",
            1,
            (SimpleNamespace(track_id=7, bbox=(0, 10, 100, 210)),),
            smooth=True,
        )
        raw_boxes = publisher._presentation_boxes(
            "A",
            2,
            (SimpleNamespace(track_id=7, bbox=(20, 10, 120, 210)),),
            smooth=False,
        )
        resumed = publisher._presentation_boxes(
            "A",
            3,
            (SimpleNamespace(track_id=7, bbox=(24, 10, 124, 210)),),
            smooth=True,
        )

        assert raw_boxes[7] == (20, 10, 120, 210)
        assert resumed[7] == (22, 10, 122, 210)
    finally:
        publisher.close()


def test_preview_smoothing_compounds_skipped_frames_and_rejects_large_jumps(tmp_path: Path) -> None:
    publisher = PreviewPublisher(
        ("A",),
        ipc_dir=tmp_path,
        bbox_smoothing_beta=0.5,
    )
    try:
        publisher._presentation_boxes(
            "A",
            1,
            (SimpleNamespace(track_id=7, bbox=(0, 10, 100, 210)),),
            smooth=True,
        )
        skipped = publisher._presentation_boxes(
            "A",
            3,
            (SimpleNamespace(track_id=7, bbox=(20, 10, 120, 210)),),
            smooth=True,
        )
        jumped = publisher._presentation_boxes(
            "A",
            4,
            (SimpleNamespace(track_id=7, bbox=(500, 10, 600, 210)),),
            smooth=True,
        )

        assert skipped[7] == (15, 10, 115, 210)
        assert jumped[7] == (500, 10, 600, 210)
    finally:
        publisher.close()


def test_control_request_rejects_unknown_action() -> None:
    with pytest.raises(ValueError, match="Unsupported control action"):
        ControlRequest.create("engine.erase_everything")


def test_candidate_promotion_control_is_reachable_and_uses_existing_enrollment_owner(
    tmp_path: Path,
) -> None:
    engine = ProductionEngine(
        config_path=tmp_path / "config.json",
        registry_path=tmp_path / "registry.json",
        ipc_dir=tmp_path / "ipc",
    )
    events: list[object] = []
    candidate_path = tmp_path / "candidate_faces.sqlite3"
    engine.face_gallery = SimpleNamespace(
        path=candidate_path,
        flush=lambda *, force_lifecycle=False: events.append(("flush", force_lifecycle)),
    )
    engine.enrollment = SimpleNamespace(
        promote_candidate=lambda path, encounter_id, label: (
            events.append(("promote", path, encounter_id, label))
            or {"promoted": True, "label": label}
        ),
    )
    engine._request_status = lambda state, **_kwargs: events.append(("status", state))

    result = engine._dispatch_control(
        ControlRequest.create(
            "face_gallery.promote",
            {"encounter_id": "enc-1", "label": "alice"},
        )
    )

    assert result == {"promoted": True, "label": "alice"}
    assert events == [
        ("flush", False),
        ("promote", candidate_path, "enc-1", "alice"),
        ("flush", True),
        ("status", "running"),
    ]


def test_candidate_promotion_control_preserves_lifecycle_source_authority(tmp_path: Path) -> None:
    engine = ProductionEngine(
        config_path=tmp_path / "config.json",
        registry_path=tmp_path / "registry.json",
        ipc_dir=tmp_path / "ipc",
    )
    candidate_path = tmp_path / "candidate_faces.sqlite3"
    engine.face_gallery = SimpleNamespace(path=candidate_path, flush=lambda **_kwargs: None)
    engine.production_config = SimpleNamespace(face_gallery=SimpleNamespace(max_captures=100))
    calls: list[tuple[object, ...]] = []
    engine.enrollment = SimpleNamespace(
        promote_candidate=lambda path, encounter_id, label, **options: (
            calls.append((path, encounter_id, label, options))
            or {"promoted": True}
        ),
    )
    engine._request_status = lambda *_args, **_kwargs: None

    result = engine._dispatch_control(ControlRequest.create("face_gallery.promote", {
        "encounter_id": "enc-1",
        "label": "alice",
        "confirmed_encounter_ids": ["enc-1", "enc-2"],
        "capture_ids": ["cap-1", "cap-2"],
        "lifecycle_profile_id": "half:enc-1",
    }))

    assert result == {"promoted": True}
    assert calls == [(candidate_path, "enc-1", "alice", {
        "confirmed_encounter_ids": ["enc-1", "enc-2"],
        "capture_ids": ["cap-1", "cap-2"],
        "lifecycle_profile_id": "half:enc-1",
    })]


def test_identity_controls_persist_enabled_and_role_membership(tmp_path: Path) -> None:
    backend = "adaface-test"
    store = EnrollmentStore([], embedding_backend=backend)
    store.add("alice", [np.array([1.0, 0.0], dtype=np.float32)], backend)
    registry = EnrollmentRegistry({backend: store})
    engine = ProductionEngine(
        config_path=tmp_path / "config.json",
        registry_path=tmp_path / "registry.json",
        ipc_dir=tmp_path / "ipc",
    )
    engine.face_embedder = SimpleNamespace(backend_id=backend)
    engine.registry = registry
    engine.enrollment_store = store
    engine.enrollment = None

    enabled_result = engine._dispatch_control(
        ControlRequest.create("identity.set_enabled", {"label": "alice", "enabled": False})
    )
    role_result = engine._dispatch_control(
        ControlRequest.create("identity.set_role", {"label": "alice", "role": "teacher"})
    )
    roles_result = engine._dispatch_control(
        ControlRequest.create("identity.set_roles", {"label": "alice", "roles": ["admin", "student"]})
    )

    assert enabled_result == {"label": "alice", "enabled": False}
    assert role_result == {"label": "alice", "role": "teacher"}
    assert roles_result == {"label": "alice", "roles": ["admin", "student"]}
    assert store.identity_count() == 1
    assert store.enabled_identity_count() == 0
    persisted = EnrollmentRegistry.load(tmp_path / "registry.json").get_store(backend)
    assert persisted.identity_states() == [
        {
            "label": "alice",
            "enabled": False,
            "role": "student",
            "roles": ["student", "admin"],
            "embedding_count": 1,
        }
    ]


def test_soak_monitor_reads_user_unit_logs_from_the_system_journal(monkeypatch) -> None:
    captured: list[str] = []

    def run(args, **_kwargs):
        captured.extend(args)
        return SimpleNamespace(
            returncode=0,
            stdout="NvMapMemAllocInternalTagged: error 12\n",
            stderr="",
        )

    monkeypatch.setattr(soak_jetson_stack.subprocess, "run", run)

    failures, error = soak_jetson_stack._journal_failures(123.0)

    assert "_SYSTEMD_USER_UNIT=smartcampus-engine.service" in captured
    assert "--user" not in captured
    assert failures == ["NvMapMemAllocInternalTagged: error 12"]
    assert error is None


def test_soak_comparison_windows_do_not_overlap() -> None:
    quick_initial, quick_final = soak_jetson_stack._comparison_windows(120.0, 20.0)
    long_initial, long_final = soak_jetson_stack._comparison_windows(
        18 * 3600.0,
        20.0,
    )

    assert quick_initial[1] <= quick_final[0]
    assert quick_initial == (20.0, 44.0)
    assert quick_final == (96.0, 120.0)
    assert long_initial == (1800.0, 3600.0)
    assert long_final == (63000.0, 64800.0)


def test_soak_counter_gate_detects_only_changes_during_the_run() -> None:
    unchanged = soak_jetson_stack._counter_summary([7, 7, 7])
    changed = soak_jetson_stack._counter_summary([7, 8, 8])

    assert unchanged == {
        "start": 7,
        "end": 7,
        "minimum": 7,
        "maximum": 7,
        "changed": False,
    }
    assert changed["changed"] is True


def test_production_config_rejects_inverted_detector_signal_hysteresis(
    tmp_path: Path,
) -> None:
    payload = _production_payload()
    payload["engine"]["inside_detector_reject_luma"] = 30
    payload["engine"]["inside_detector_resume_luma"] = 20
    path = tmp_path / "production.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="resume_luma"):
        load_production_config(path)


def test_slack_scheduler_runs_only_one_ancillary_unit() -> None:
    engine = ProductionEngine(
        config_path=Path("pipeline/runtime/config.json"),
        registry_path=Path("registry.json"),
    )
    calls: list[str] = []
    engine.scheduler = SimpleNamespace(has_nominal_slack=lambda _minimum: True)
    engine.anti_spoof = SimpleNamespace(batch_seconds={1: .004})
    engine.streams = {"A": SimpleNamespace(recognition=SimpleNamespace(
        pending_anti_spoof_count=lambda: 1, approved_face_count=lambda: 0,
    ))}
    engine._service_anti_spoof = lambda **_kwargs: calls.append("pad") or True
    engine._service_recognition_gpu = lambda **_kwargs: calls.append("adaface") or True
    engine._service_enrollment_gpu = lambda: calls.append("enrollment") or True

    assert engine._service_one_slack_unit() is True
    assert calls == ["pad"]


def test_slack_scheduler_chains_pad_to_adaface_only_when_slack_remains() -> None:
    engine = ProductionEngine(
        config_path=Path("pipeline/runtime/config.json"),
        registry_path=Path("registry.json"),
    )
    calls: list[str] = []
    approved = [0]
    remaining = [0.020]
    engine.scheduler = SimpleNamespace(
        has_nominal_slack=lambda required: required <= remaining[0]
    )
    engine.anti_spoof = SimpleNamespace(batch_seconds={1: 0.002})
    engine.face_embedder = SimpleNamespace(batch_seconds={1: 0.010})
    engine.streams = {"A": SimpleNamespace(recognition=SimpleNamespace(
        pending_anti_spoof_count=lambda: 1 if approved[0] == 0 else 0,
        approved_face_count=lambda: approved[0],
    ))}
    def run_pad(**_kwargs: object) -> bool:
        calls.append("pad")
        approved[0] = 1
        remaining[0] -= 0.002
        return True
    engine._service_anti_spoof = run_pad
    engine._service_recognition_gpu = lambda **_kwargs: calls.append("adaface") or True

    assert engine._service_one_slack_unit() is True
    assert calls == ["pad", "adaface"]

    # When remaining slack after PAD is too tight for AdaFace, stop after PAD.
    calls.clear()
    approved[0] = 0
    remaining[0] = 0.006
    assert engine._service_one_slack_unit() is True
    assert calls == ["pad"]


def test_slack_scheduler_runs_enrollment_after_face_work() -> None:
    engine = ProductionEngine(
        config_path=Path("pipeline/runtime/config.json"),
        registry_path=Path("registry.json"),
    )
    calls: list[str] = []
    engine.scheduler = SimpleNamespace(has_nominal_slack=lambda _minimum: True)
    engine.face_embedder = SimpleNamespace(batch_seconds={1: .008})
    ready = [1]
    engine.streams = {"A": SimpleNamespace(recognition=SimpleNamespace(
        pending_anti_spoof_count=lambda: 0, approved_face_count=lambda: ready[0],
    ))}
    engine._service_anti_spoof = lambda: calls.append("pad") or False
    def drain_unusable_face(**_kwargs: object) -> bool:
        calls.append("adaface")
        ready[0] = 0
        return False
    engine._service_recognition_gpu = drain_unusable_face
    engine._service_enrollment_gpu = lambda: calls.append("enrollment") or True

    assert engine._service_one_slack_unit() is True
    assert calls == ["adaface", "enrollment"]


def test_slack_scheduler_skips_adaface_when_camera_deadline_is_close() -> None:
    engine = ProductionEngine(
        config_path=Path("pipeline/runtime/config.json"),
        registry_path=Path("registry.json"),
    )
    calls: list[str] = []

    def has_nominal_slack(minimum: float) -> bool:
        return minimum <= .010

    engine.scheduler = SimpleNamespace(has_nominal_slack=has_nominal_slack)
    engine.face_embedder = SimpleNamespace(batch_seconds={1: .020})
    engine._last_recognition_service_at = time.monotonic()
    engine.streams = {"A": SimpleNamespace(recognition=SimpleNamespace(
        pending_anti_spoof_count=lambda: 0, approved_face_count=lambda: 1,
    ))}
    engine._service_anti_spoof = lambda: calls.append("pad") or False
    engine._service_recognition_gpu = lambda **_kwargs: calls.append("adaface") or True
    engine._service_enrollment_gpu = lambda: False

    assert engine._service_one_slack_unit() is False
    assert calls == []


@pytest.mark.parametrize("remaining", [.011, .020])
def test_cleared_face_is_not_starved_by_continuous_pad_work(remaining: float) -> None:
    engine = ProductionEngine(config_path=Path("pipeline/runtime/config.json"), registry_path=Path("registry.json"))
    engine.face_embedder = SimpleNamespace(batch_seconds={1: .008})
    engine.anti_spoof = SimpleNamespace(batch_seconds={1: .004, 2: .006, 3: .007})
    engine.streams = {"A": SimpleNamespace(recognition=SimpleNamespace(
        pending_anti_spoof_count=lambda: 3, approved_face_count=lambda: 1,
    ))}
    engine.scheduler = SimpleNamespace(has_nominal_slack=lambda required: required <= remaining)
    engine._last_recognition_service_at = time.monotonic()
    calls = []
    engine._service_anti_spoof = lambda **_kwargs: calls.append("pad") or True
    engine._service_recognition_gpu = lambda **_kwargs: calls.append("adaface") or True

    for _ in range(5):
        assert engine._service_one_slack_unit() is True
    assert calls == ["adaface"] * 5


@pytest.mark.parametrize("remaining,expected", [(.007, 1), (.010, 2), (.004, 0)])
def test_pad_uses_measured_batch_cost_in_short_camera_slack(remaining, expected) -> None:
    engine = ProductionEngine(config_path=Path("pipeline/runtime/config.json"), registry_path=Path("registry.json"))
    engine._last_anti_spoof_service_at = time.monotonic()
    engine.anti_spoof = SimpleNamespace(batch_seconds={1: .004, 2: .007})
    engine.streams = {"A": SimpleNamespace(recognition=SimpleNamespace(
        pending_anti_spoof_count=lambda: 2, approved_face_count=lambda: 0,
    ))}
    engine.scheduler = SimpleNamespace(has_nominal_slack=lambda required: required <= remaining)
    batches = []
    engine._service_anti_spoof = lambda *, batch_size: batches.append(batch_size) or True

    assert engine._service_one_slack_unit() is bool(expected)
    assert batches == ([expected] if expected else [])


@pytest.mark.parametrize("remaining,expected", [(.012, 1), (.015, 2), (.008, 0)])
def test_live_recognition_uses_measured_cost_and_smaller_batches_before_faces_pass(remaining, expected) -> None:
    engine = ProductionEngine(config_path=Path("pipeline/runtime/config.json"), registry_path=Path("registry.json"))
    engine.face_embedder = SimpleNamespace(batch_seconds={1: .008, 2: .011})
    engine.streams = {"B": SimpleNamespace(recognition=SimpleNamespace(
        pending_anti_spoof_count=lambda: 0, approved_face_count=lambda: 2,
    ))}
    engine.scheduler = SimpleNamespace(has_nominal_slack=lambda required: required <= remaining)
    engine._last_recognition_service_at = time.monotonic()
    batches = []
    engine._service_anti_spoof = lambda: False
    engine._service_recognition_gpu = lambda *, batch_size: batches.append(batch_size) or True
    engine._service_enrollment_gpu = lambda: False

    assert engine._service_one_slack_unit() is bool(expected)
    assert batches == ([expected] if expected else [])


def test_slack_scheduler_bounds_adaface_starvation_without_queued_camera_work() -> None:
    engine = ProductionEngine(
        config_path=Path("pipeline/runtime/config.json"),
        registry_path=Path("registry.json"),
    )
    recognition = SimpleNamespace(
        pending_anti_spoof_count=lambda: 0,
        approved_face_count=lambda: 1,
    )
    engine.streams = {"A": SimpleNamespace(recognition=recognition)}
    engine.scheduler = SimpleNamespace(
        has_nominal_slack=lambda _minimum: False,
        has_waiting_frame=lambda: False,
    )
    engine._last_recognition_service_at = 0.0
    batches = []
    engine._service_recognition_gpu = lambda *, batch_size: batches.append(batch_size) or True
    engine._service_enrollment_gpu = lambda: False

    assert engine._service_one_slack_unit() is True
    assert engine._last_recognition_service_at > 0.0
    assert batches == [1]


def test_overdue_adaface_progresses_with_waiting_camera_frame() -> None:
    engine = ProductionEngine(
        config_path=Path("pipeline/runtime/config.json"),
        registry_path=Path("registry.json"),
    )
    recognition = SimpleNamespace(
        pending_anti_spoof_count=lambda: 0,
        approved_face_count=lambda: 1,
    )
    engine.streams = {"A": SimpleNamespace(recognition=recognition)}
    engine.scheduler = SimpleNamespace(
        has_nominal_slack=lambda _minimum: False,
        has_waiting_frame=lambda: True,
    )
    engine._last_recognition_service_at = 0.0
    batches = []
    engine._service_recognition_gpu = lambda *, batch_size: batches.append(batch_size) or True

    assert engine._service_one_slack_unit() is True
    assert batches == [1]


@pytest.mark.parametrize("camera_waiting", [False, True])
def test_pad_timing_spike_cannot_strand_face_work(camera_waiting: bool) -> None:
    engine = ProductionEngine(config_path=Path("pipeline/runtime/config.json"), registry_path=Path("registry.json"))
    engine.anti_spoof = SimpleNamespace(batch_seconds={1: .020})
    engine.streams = {"A": SimpleNamespace(recognition=SimpleNamespace(
        pending_anti_spoof_count=lambda: 1, approved_face_count=lambda: 0,
    ))}
    engine.scheduler = SimpleNamespace(
        has_nominal_slack=lambda required: required <= .005,
        has_waiting_frame=lambda: camera_waiting,
    )
    engine._last_anti_spoof_service_at = 0.0
    batches = []
    engine._service_anti_spoof = lambda *, batch_size: batches.append(batch_size) or True
    assert engine._service_one_slack_unit() is True
    assert batches == [1]


@pytest.mark.parametrize("camera_waiting", [False, True])
def test_overdue_pad_batches_two_ready_faces(camera_waiting: bool) -> None:
    engine = ProductionEngine(
        config_path=Path("pipeline/runtime/config.json"),
        registry_path=Path("registry.json"),
    )
    engine.anti_spoof = SimpleNamespace(batch_seconds={1: .004, 2: .004})
    engine.streams = {
        "A": SimpleNamespace(
            recognition=SimpleNamespace(
                pending_anti_spoof_count=lambda: 2,
                approved_face_count=lambda: 0,
            )
        )
    }
    engine.scheduler = SimpleNamespace(
        has_nominal_slack=lambda _minimum: False,
        has_waiting_frame=lambda: camera_waiting,
    )
    engine._last_anti_spoof_service_at = 0.0
    batches = []
    engine._service_anti_spoof = (
        lambda *, batch_size: batches.append(batch_size) or True
    )

    assert engine._service_one_slack_unit() is True
    assert batches == [2]


@pytest.mark.parametrize("method", ["pose", "embed_detections_batch"])
@pytest.mark.parametrize("camera_waiting", [False, True])
def test_continuous_live_faces_cannot_strand_overdue_enrollment(method: str, camera_waiting: bool) -> None:
    from pipeline.runtime.gpu_queue import GpuRequest

    engine = ProductionEngine(
        config_path=Path("pipeline/runtime/config.json"),
        registry_path=Path("registry.json"),
    )
    engine.scheduler = SimpleNamespace(
        has_nominal_slack=lambda _minimum: False,
        has_waiting_frame=lambda: camera_waiting,
    )
    engine.streams = {
        "A": SimpleNamespace(
            recognition=SimpleNamespace(
                pending_anti_spoof_count=lambda: 1,
                approved_face_count=lambda: 1,
            )
        )
    }
    engine.anti_spoof = SimpleNamespace(batch_seconds={1: .004})
    engine.tracker = SimpleNamespace(
        pose=SimpleNamespace(
            batch_seconds={1: .040},
            enrollment_prepare_seconds=.001,
            prepare_mixed_input=lambda *_args: None,
            infer_frames=lambda items, **_kwargs: (
                [value * 2 for value in items],
                0.0,
                0.0,
                0.0,
            ),
        )
    )
    engine.face_embedder = SimpleNamespace(
        batch_seconds={1: .040},
        embed_detections_batch=lambda items: [value * 2 for value in items],
    )
    request = GpuRequest(
        method,
        ([1, 2],),
        time.monotonic() + 10,
        last_progress_at=time.monotonic() - 1,
    )
    engine.gpu_queue._pending = request
    engine._service_recognition_gpu = lambda **_kwargs: pytest.fail(
        "overdue enrollment gets one item first"
    )
    engine._service_anti_spoof = lambda **_kwargs: pytest.fail(
        "overdue enrollment gets one item first"
    )

    assert engine._service_one_slack_unit() is True
    assert request.batch_outputs == [2]
    assert request.batch_offset == 1
    assert not engine.gpu_queue.has_overdue_pending(FACE_GPU_MAX_DEFER_SECONDS)


def test_fresh_enrollment_request_does_not_preempt_waiting_camera() -> None:
    from pipeline.runtime.gpu_queue import GpuRequest

    engine = ProductionEngine(
        config_path=Path("pipeline/runtime/config.json"),
        registry_path=Path("registry.json"),
    )
    engine.scheduler = SimpleNamespace(
        has_nominal_slack=lambda _minimum: False,
        has_waiting_frame=lambda: True,
    )
    engine.streams = {
        "A": SimpleNamespace(
            recognition=SimpleNamespace(
                pending_anti_spoof_count=lambda: 1,
                approved_face_count=lambda: 0,
            )
        )
    }
    engine.anti_spoof = SimpleNamespace(batch_seconds={1: .040})
    engine._last_anti_spoof_service_at = time.monotonic()
    engine.face_embedder = SimpleNamespace(batch_seconds={1: .040})
    request = GpuRequest(
        "embed_detections_batch",
        ([1, 2],),
        time.monotonic() + 10,
        last_progress_at=time.monotonic(),
    )
    engine.gpu_queue._pending = request
    engine._service_enrollment_gpu = lambda **_kwargs: pytest.fail(
        "fresh enrollment must wait for camera slack"
    )
    engine._service_anti_spoof = lambda **_kwargs: pytest.fail(
        "fresh PAD must wait for camera slack"
    )

    assert engine._service_one_slack_unit() is False
    assert request.batch_offset == 0


def test_face_presence_records_attendance_directly() -> None:
    engine = ProductionEngine(
        config_path=Path("pipeline/runtime/config.json"),
        registry_path=Path("registry.json"),
    )
    recorded: list[dict[str, object]] = []
    engine.streams = {
        "A": SimpleNamespace(device=SimpleNamespace(role="inside_cam")),
    }
    engine.attendance = SimpleNamespace(
        record_presence=lambda **payload: recorded.append(payload)
    )

    engine._record_identity_observation(
        slot_id="A",
        track_id=7,
        label="Known",
        timestamp_ms=123.0,
        confidence=0.91,
    )

    assert recorded == [
        {
            "label": "Known",
            "camera_role": "inside",
            "track_id": 7,
            "timestamp_ms": 123.0,
            "confidence": 0.91,
        }
    ]


def test_production_config_rejects_enabled_passage_without_model(
    tmp_path: Path,
) -> None:
    payload = _production_payload()
    payload["passage"]["enabled"] = True
    payload["passage"].pop("model_path", None)
    path = tmp_path / "production.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="requires passage.model_path"):
        load_production_config(path)


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="Unix sockets are unavailable")
def test_control_server_round_trip(tmp_path: Path) -> None:
    socket_path = tmp_path / "control.sock"
    with ControlServer(socket_path, lambda request: {"action": request.action}):
        request = ControlRequest.create("camera.controls.get", {"camera": "inside"})
        response = send_control_request(socket_path, request)

    assert response == ControlResponse.success(
        request.request_id,
        {"action": "camera.controls.get"},
    )
    assert not socket_path.exists()


def test_rolling_metric_is_bounded_but_retains_lifetime_summary() -> None:
    metric = RollingMetric(window_seconds=30.0)
    metric.add(10.0, now=0.0)
    metric.add(20.0, now=29.0)
    metric.add(30.0, now=31.0)

    snapshot = metric.snapshot(now=31.0)

    assert snapshot["current_2s"] == 25.0
    assert snapshot["count_2s"] == 2
    assert snapshot["count_30s"] == 2
    assert snapshot["p50_30s"] == 20.0
    assert snapshot["p95_30s"] == 30.0
    assert snapshot["lifetime_mean"] == 20.0
    assert snapshot["lifetime_count"] == 3

    expired = metric.snapshot(now=63.0)
    assert expired["current_2s"] is None
    assert expired["count_2s"] == expired["count_30s"] == 0
    assert expired["p50_30s"] is expired["p95_30s"] is None
    assert expired["lifetime_count"] == 3


def _packet(slot_id: str, frame_index: int, published_at: float) -> FramePacket:
    return FramePacket(
        slot_id=slot_id,
        frame_index=frame_index,
        captured_at=published_at,
        published_at=published_at,
        observed_period=1.0 / 30.0,
        frame=np.zeros((2, 2, 3), dtype=np.uint8),
    )


def test_scheduler_pairs_a_due_frame_without_queuing_history() -> None:
    now = {"value": 1.0}
    scheduler = LatestFrameScheduler(
        ("A", "B"),
        {"A": 30.0, "B": 30.0},
        clock=lambda: now["value"],
    )
    scheduler.publish(_packet("A", 1, 0.99))
    scheduler.publish(_packet("A", 2, 1.0))
    scheduler.publish(_packet("B", 1, 1.0))

    packets, waited = scheduler.next_batch(stop_event=threading.Event())

    assert [(packet.slot_id, packet.frame_index) for packet in packets] == [
        ("A", 2),
        ("B", 1),
    ]
    assert scheduler.replaced_frames["A"] == 1
    assert waited == 0.0


def test_scheduler_peek_does_not_consume_and_newer_pair_still_wins() -> None:
    scheduler = LatestFrameScheduler(("A", "B"), {"A": 30.0, "B": 30.0})
    scheduler.publish(_packet("A", 1, 1.0))
    scheduler.publish(_packet("B", 1, 1.0))

    peeked = scheduler.peek_batch()
    assert [(packet.slot_id, packet.frame_index) for packet in peeked] == [("A", 1), ("B", 1)]

    scheduler.publish(_packet("A", 2, 1.01))
    scheduler.publish(_packet("B", 2, 1.01))
    packets, _waited = scheduler.next_batch(stop_event=threading.Event())

    assert [(packet.slot_id, packet.frame_index) for packet in packets] == [("A", 2), ("B", 2)]
    assert scheduler.replaced_frames == {"A": 1, "B": 1}


def test_scheduler_at_full_rate_dispatches_as_soon_as_both_frames_are_fresh() -> None:
    now = {"value": 1.0}
    scheduler = LatestFrameScheduler(
        ("A", "B"),
        {"A": 30.0, "B": 30.0},
        clock=lambda: now["value"],
    )
    for slot_id in ("A", "B"):
        scheduler.publish(_packet(slot_id, 1, now["value"]))
    first, _waited = scheduler.next_batch(stop_event=threading.Event())
    assert len(first) == 2

    now["value"] += 0.010
    for slot_id in ("A", "B"):
        scheduler.publish(_packet(slot_id, 2, now["value"]))
    second, waited = scheduler.next_batch(stop_event=threading.Event())

    assert [(packet.slot_id, packet.frame_index) for packet in second] == [
        ("A", 2),
        ("B", 2),
    ]
    assert waited == 0.0


def test_scheduler_nominal_slack_reserves_the_next_camera_tick() -> None:
    now = {"value": 1.0}
    scheduler = LatestFrameScheduler(
        ("A", "B"),
        {"A": 30.0, "B": 30.0},
        clock=lambda: now["value"],
    )
    assert scheduler.has_nominal_slack(0.020)

    for slot_id in ("A", "B"):
        scheduler.publish(_packet(slot_id, 1, now["value"]))
    scheduler.next_batch(stop_event=threading.Event())

    now["value"] += 0.010
    assert scheduler.has_nominal_slack(0.020)
    assert not scheduler.has_nominal_slack(0.024)

    scheduler.publish(_packet("A", 2, now["value"]))
    assert scheduler.has_waiting_frame()
    # One out-of-phase camera frame alone cannot dispatch a pair; nominal slack still holds.
    assert scheduler.has_nominal_slack(0.020)
    assert not scheduler.has_nominal_slack(0.024)
    scheduler.publish(_packet("B", 2, now["value"]))
    assert not scheduler.has_nominal_slack(0.0)


@pytest.mark.parametrize("fail_second", [False, True])
def test_recording_handoff_only_retains_a_complete_camera_pair(fail_second) -> None:
    released, published = [], []
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    packets = [
        FramePacket(slot, 0, 1.0, 1.0, None, frame, lease=FrameLease(frame, lambda s=slot: released.append(s)))
        for slot in ("A", "B")
    ]

    def telemetry(slot):
        if slot == "B" and fail_second:
            raise RuntimeError("second camera unavailable")
        return {}

    engine = ProductionEngine.__new__(ProductionEngine)
    engine.streams = {
        p.slot_id: SimpleNamespace(
            stage_metrics=SimpleNamespace(add=lambda *_: None),
            capture=SimpleNamespace(restart_count=0, reconnect_count=0),
            exposure_capture_state=(0, 0),
            exposure=SimpleNamespace(update=lambda *a, **kw: None, recording_telemetry=lambda s=p.slot_id: telemetry(s)),
            processed_rate=SimpleNamespace(mark=lambda: None),
        )
        for p in packets
    }
    engine.tracker = SimpleNamespace(last_tracking_ms_by_stream=(0.0, 0.0))
    engine.passage_identity = SimpleNamespace(observe=lambda *a, **kw: None)
    engine.run_id, engine.batch_count = "test", 1
    engine.preview = SimpleNamespace(overlay_options=lambda: {"diagnostics": False}, submit=lambda item: item.release())
    engine.recording_preview = SimpleNamespace(submit_batch=published.extend)
    prepared = SimpleNamespace(candidates=[], face_candidate_ms=0, face_path_metrics={}, quality_ms=0, match_ms=0)
    tracked = SimpleNamespace(person_tracks=[], tracker_lost_ids=())
    batch = SimpleNamespace(prepared=[prepared] * 2, tracked=[tracked] * 2, snapshots=[[], []])

    def publish():
        engine._publish_camera_outputs(packets=packets, processed=batch, tracker_lifecycle_by_slot={"A": {}, "B": {}})

    if fail_second:
        with pytest.raises(RuntimeError, match="second camera"):
            publish()
        assert not published
    else:
        publish()
        assert [item.slot_id for item in published] == ["A", "B"]
    for packet in packets:
        packet.release()
    if not fail_second:
        assert not released
        for item in published:
            item.release()
    assert released == ["A", "B"]


def test_frame_lease_releases_only_after_last_consumer() -> None:
    released: list[str] = []
    lease = FrameLease(
        np.zeros((2, 2, 3), dtype=np.uint8),
        lambda: released.append("released"),
    )

    lease.retain()
    lease.release()
    assert released == []

    lease.release()
    lease.release()
    assert released == ["released"]

    with pytest.raises(RuntimeError, match="released frame lease"):
        lease.retain()


def test_scheduler_releases_replaced_borrowed_frame() -> None:
    released: list[int] = []
    scheduler = LatestFrameScheduler(("A",), {"A": 30.0})
    first = FrameLease(
        np.zeros((2, 2, 3), dtype=np.uint8),
        lambda: released.append(1),
    )
    second = FrameLease(
        np.zeros((2, 2, 3), dtype=np.uint8),
        lambda: released.append(2),
    )

    scheduler.publish(
        FramePacket(
            slot_id="A",
            frame_index=1,
            captured_at=1.0,
            published_at=1.0,
            observed_period=1.0 / 30.0,
            frame=first.frame,
            lease=first,
        )
    )
    scheduler.publish(
        FramePacket(
            slot_id="A",
            frame_index=2,
            captured_at=1.0,
            published_at=1.0,
            observed_period=1.0 / 30.0,
            frame=second.frame,
            lease=second,
        )
    )

    assert released == [1]
    scheduler.close()
    assert released == [1, 2]


def test_scheduler_releases_unconsumed_lease_when_slot_goes_down() -> None:
    released: list[str] = []
    scheduler = LatestFrameScheduler(("A", "B"), {"A": 30.0, "B": 30.0})
    lease = FrameLease(
        np.zeros((2, 2, 3), dtype=np.uint8),
        lambda: released.append("released"),
    )
    scheduler.publish(
        FramePacket(
            slot_id="B",
            frame_index=1,
            captured_at=1.0,
            published_at=1.0,
            observed_period=1.0 / 30.0,
            frame=lease.frame,
            lease=lease,
        )
    )

    scheduler.set_slot_state("B", "down")

    assert released == ["released"]
    assert scheduler.latest("B") is None


def test_preview_copies_and_releases_borrowed_frame_before_queueing(tmp_path: Path) -> None:
    released: list[str] = []
    publisher = PreviewPublisher(
        ("A",),
        ipc_dir=tmp_path,
        max_width=8,
        max_height=8,
    )
    lease = FrameLease(
        np.zeros((4, 6, 3), dtype=np.uint8),
        lambda: released.append("released"),
    )
    publisher.start()
    try:
        publisher.submit(
            PreviewItem(
                slot_id="A",
                frame_index=1,
                captured_at=1.0,
                frame=lease.frame,
                snapshots=(),
                lease=lease,
            )
        )

        assert released == ["released"]
    finally:
        publisher.close()


def test_preview_queue_preserves_annotation_scale(tmp_path: Path) -> None:
    publisher = PreviewPublisher(
        ("A",),
        ipc_dir=tmp_path,
        max_width=8,
        max_height=8,
    )
    try:
        publisher.submit(
            PreviewItem(
                slot_id="A",
                frame_index=1,
                captured_at=1.0,
                frame=np.zeros((4, 6, 3), dtype=np.uint8),
                snapshots=(),
                annotation_scale=1.0 / 3.0,
            )
        )

        assert publisher._latest["A"].annotation_scale == pytest.approx(1.0 / 3.0)
    finally:
        publisher.close()


def test_preview_can_take_ownership_of_prepared_frame_without_copy(tmp_path: Path) -> None:
    publisher = PreviewPublisher(
        ("A",),
        ipc_dir=tmp_path,
        max_width=8,
        max_height=8,
    )
    frame = np.zeros((4, 6, 3), dtype=np.uint8)
    try:
        publisher.submit(
            PreviewItem(
                slot_id="A",
                frame_index=1,
                captured_at=1.0,
                frame=frame,
                snapshots=(),
                copy_frame=False,
            )
        )

        assert publisher._latest["A"].frame is frame
    finally:
        publisher.close()


def test_raw_detector_overlay_is_optional_and_does_not_modify_source(tmp_path: Path) -> None:
    publisher = PreviewPublisher(("A",), ipc_dir=tmp_path, max_width=100, max_height=100)
    source = np.zeros((100, 100, 3), dtype=np.uint8)
    rendered = {}
    publisher.writers["A"].publish = lambda frame, *, frame_index, captured_at_ns: rendered.setdefault(frame_index, frame.copy())
    publisher.start()
    try:
        for frame_index, enabled in enumerate((False, True, False), start=1):
            publisher.set_overlay_enabled("diagnostics", enabled)
            publisher.submit(PreviewItem(
                slot_id="A", frame_index=frame_index, captured_at=1.0,
                frame=source, snapshots=(), detector_boxes=((20, 30, 80, 90, .9),),
            ))
            deadline = time.monotonic() + 1.0
            while frame_index not in rendered and time.monotonic() < deadline:
                time.sleep(.01)
            assert frame_index in rendered
        assert not rendered[1].any() and not rendered[3].any()
        np.testing.assert_array_equal(rendered[2][35, 20], [255, 255, 0])
        np.testing.assert_array_equal(rendered[2][50, 20], [0, 0, 0])
        assert not source.any()
    finally:
        publisher.close()


def test_diagnostics_distinguishes_same_id_recovery_from_new_visible_id(tmp_path: Path) -> None:
    publisher = PreviewPublisher(("A", "B"), ipc_dir=tmp_path)
    def item(frame, active, lost=(), slot="A"):
        return PreviewItem(slot, frame, float(frame), np.zeros((100, 100, 3), dtype=np.uint8),
                           tuple(SimpleNamespace(track_id=track_id) for track_id in active),
                           tracker_lost_ids=lost)
    try:
        assert "IDs 3" in publisher._diagnostic_lines(item(1, [3]))[0]
        assert "F2: DISAPPEARED ID 3 | YOLO 0" in publisher._diagnostic_lines(item(2, [], [3]))[-1]
        assert "RECOVERED same ID 3" in publisher._diagnostic_lines(item(3, [3]))[-1]
        publisher._diagnostic_lines(item(4, [], [3]))
        assert "NEW visible ID 4" in publisher._diagnostic_lines(item(5, [4], [3]))[-1]
        assert len(publisher._diagnostic_lines(item(6, [4], [3]))) == 3
        assert len(publisher._diagnostic_lines(item(7, [4], slot="B"))) == 1
        assert len(publisher._diagnostic_lines(item(20, [4], [3]))) == 1
        for frame in range(21, 2021):
            publisher._diagnostic_lines(item(frame, [frame], [frame - 1]))
        assert len(publisher._diagnostic_membership) == 2
        assert publisher._diagnostic_membership["A"] == ({2020}, {2019})
        assert len(publisher._diagnostic_history["A"]) == 2
    finally:
        publisher.close()
    assert not publisher._diagnostic_membership
    assert not publisher._diagnostic_history


def test_preview_recovers_after_publish_error(tmp_path: Path) -> None:
    publisher = PreviewPublisher(
        ("A",),
        ipc_dir=tmp_path,
        max_width=8,
        max_height=8,
    )
    writer = publisher.writers["A"]
    published: list[int] = []

    def publish(_frame, *, frame_index, captured_at_ns):
        if not published:
            published.append(-1)
            raise OSError("preview unavailable")
        published.append(frame_index)

    writer.publish = publish  # type: ignore[method-assign]
    publisher.start()
    try:
        for frame_index in (1, 2):
            publisher.submit(
                PreviewItem(
                    slot_id="A",
                    frame_index=frame_index,
                    captured_at=1.0,
                    frame=np.zeros((4, 6, 3), dtype=np.uint8),
                    snapshots=(),
                )
            )
            deadline = time.monotonic() + 1.0
            while len(published) < frame_index and time.monotonic() < deadline:
                time.sleep(0.01)

        assert publisher.error == "OSError: preview unavailable"
        assert published == [-1, 2]
        assert publisher.last_frame_indices["A"] == 2
        assert publisher._thread.is_alive()
    finally:
        publisher.close()


def test_tracker_lifecycle_snapshot_is_anonymous_sorted_membership() -> None:
    tracker = SimpleNamespace(
        tracked_stracks=[
            SimpleNamespace(track_id=np.int64(7)),
            SimpleNamespace(track_id=3),
            SimpleNamespace(track_id=7),
        ],
        lost_stracks=[SimpleNamespace(track_id=11)],
    )

    assert tracker_lifecycle_snapshot(tracker) == {
        "active_track_ids": [3, 7],
        "lost_track_ids": [11],
    }


def test_recording_metadata_is_built_on_publisher_thread(tmp_path: Path) -> None:
    publisher = RecordingPublisher(("A",), ipc_dir=tmp_path)
    token = request_recording_pair(tmp_path)
    published: list[dict[str, object]] = []
    caller_thread = threading.get_ident()
    payload_threads: list[int] = []
    snapshot = SimpleNamespace(
        track_id=7,
        payload=lambda: (
            payload_threads.append(threading.get_ident())
            or {"track_id": 7}
        )
    )

    def publish(_frame, *, frame_index, captured_at_ns, metadata):
        published.append(metadata)

    publisher.writers["A"].publish = publish  # type: ignore[method-assign]
    publisher.start()
    try:
        publisher.submit(
            RecordingPublishItem(
                slot_id="A",
                frame_index=1,
                captured_at=1.0,
                frame=np.zeros((4, 6, 3), dtype=np.uint8),
                source_frame_size=(1920, 1080),
                snapshots=(snapshot,),
                tracker_lifecycle={
                    "active_track_ids": [7],
                    "lost_track_ids": [9],
                },
            )
        )
        deadline = time.monotonic() + 1.0
        while not published and time.monotonic() < deadline:
            time.sleep(0.01)

        assert published == [
            {
                "source_frame_size": [1920, 1080],
                "tracks": [{"track_id": 7}],
                "request_token": token,
                "recording_available": True,
                "tracker_lifecycle": {
                    "active_track_ids": [7],
                    "lost_track_ids": [9],
                },
            }
        ]
        assert payload_threads and payload_threads[0] != caller_thread
    finally:
        publisher.close()


def test_recording_publisher_materializes_raw_yuyv_only_after_request(tmp_path: Path) -> None:
    publisher = RecordingPublisher(("A",), ipc_dir=tmp_path, max_width=6, max_height=4)
    published: list[np.ndarray] = []

    def publish(frame, *, frame_index, captured_at_ns, metadata):
        published.append(frame.copy())

    publisher.writers["A"].publish = publish  # type: ignore[method-assign]
    raw = np.zeros((4, 6, 2), dtype=np.uint8)
    raw[..., 0] = 96
    raw[..., 1] = 128
    expected = cv2.cvtColor(raw, cv2.COLOR_YUV2BGR_YUY2)
    publisher.start()
    try:
        publisher.submit(
            RecordingPublishItem(
                slot_id="A",
                frame_index=1,
                captured_at=1.0,
                frame=raw,
                source_frame_size=(6, 4),
                snapshots=(),
            )
        )
        time.sleep(0.03)
        assert published == []

        request_recording_pair(tmp_path)
        publisher.submit(
            RecordingPublishItem(
                slot_id="A",
                frame_index=2,
                captured_at=2.0,
                frame=raw,
                source_frame_size=(6, 4),
                snapshots=(),
            )
        )
        deadline = time.monotonic() + 1.0
        while not published and time.monotonic() < deadline:
            time.sleep(0.01)

        assert len(published) == 1
        np.testing.assert_array_equal(published[0], expected)
    finally:
        publisher.close()


def test_recording_publisher_uses_native_yuyv_recording_derivation(
    tmp_path: Path, monkeypatch
) -> None:
    publisher = RecordingPublisher(("B",), ipc_dir=tmp_path, max_width=960, max_height=540)
    published: list[np.ndarray] = []
    raw = np.zeros((1080, 1920, 2), dtype=np.uint8)
    expected = np.full((540, 960, 3), 73, dtype=np.uint8)
    calls: list[np.ndarray | None] = []

    def native(frame, *, dst=None):
        assert frame is raw
        calls.append(dst)
        if dst is None:
            return expected.copy()
        np.copyto(dst, expected)
        return dst

    def unexpected_yuyv(_frame):
        raise AssertionError("full-frame YUYV conversion should be skipped")

    monkeypatch.setattr(
        "pipeline.recording.publish.prepare_recording_frame_native", native
    )
    monkeypatch.setattr(
        "pipeline.recording.publish.yuyv_to_bgr", unexpected_yuyv
    )
    publisher.writers["B"].publish = (
        lambda frame, **_kwargs: published.append(frame.copy())
    )  # type: ignore[method-assign]
    request_recording_pair(tmp_path)
    publisher.start()
    try:
        publisher.submit(RecordingPublishItem(
            slot_id="B", frame_index=1, captured_at=1.0, frame=raw,
            source_frame_size=(1920, 1080), snapshots=(),
        ))
        deadline = time.monotonic() + 1.0
        while not published and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(published) == 1
        np.testing.assert_array_equal(published[0], expected)
        assert calls == [None]
    finally:
        publisher.close()


@pytest.mark.parametrize("box_count", (1, 12, 30))
def test_recording_preserves_detector_rows_and_tracks_excluded_from_face_id(
    tmp_path: Path, box_count: int,
) -> None:
    from pipeline.recording.ipc import RecordingStreamReader
    from pipeline.detection.prepare import detector_to_original_xyxy

    publisher = RecordingPublisher(("A",), ipc_dir=tmp_path)
    reader = RecordingStreamReader("A", ipc_dir=tmp_path)
    rows = np.asarray([[10, 20, 50, 80, .9, 0]], dtype=np.float32)
    if box_count > 1:
        other = np.random.default_rng(20261030 + box_count).uniform(
            -100, 420, (box_count - 1, 6)
        ).astype(np.float32)
        rows = np.concatenate((rows, other), axis=0)
    before = rows.copy()
    expected = rows.copy()
    for row in expected:
        row[:4] = detector_to_original_xyxy(row[:4], (180, 320), (1080, 1920))
    recognized = SimpleNamespace(
        track_id=7,
        payload=lambda: {"track_id": 7, "bbox": [60, 120, 300, 480], "is_known": True},
    )
    excluded = PersonTrack(9, (70, 130, 290, 470), .85, pose_keypoints=((1, 2, .9),))
    request_recording_pair(tmp_path)
    publisher.start()
    try:
        publisher.submit(RecordingPublishItem(
            "A", 42, 1.0, np.zeros((18, 32, 3), dtype=np.uint8), (1920, 1080),
            (recognized,), person_tracks=(PersonTrack(7, (60, 120, 300, 480), .9), excluded),
            detection_rows=rows, detection_frame_shape=(180, 320),
        ))
        deadline = time.monotonic() + 1.0
        saved = reader.read()
        while saved is None and time.monotonic() < deadline:
            time.sleep(.01)
            saved = reader.read()
        assert saved is not None
        assert saved.metadata["detections"] == expected.tolist()
        np.testing.assert_array_equal(rows, before)
        tracks = saved.metadata["tracks"]
        assert [track["track_id"] for track in tracks] == [7, 9]
        assert tracks[0]["is_known"] is True
        assert tracks[1]["bbox"] == list(excluded.bbox)
        assert tracks[1]["pose_keypoints"] == [[1, 2, .9]]
        assert "is_known" not in tracks[1] and "label" not in tracks[1]
        assert tracks[1]["frame_index"] == 42
    finally:
        publisher.close()
        reader.close()


def test_recording_resize_runs_off_caller_thread_and_releases_frame_lease(tmp_path: Path) -> None:
    prepared_threads: list[int] = []
    publisher = RecordingPublisher(
        ("A",),
        ipc_dir=tmp_path,
        max_width=6,
        max_height=4,
        prepare_timing_callback=lambda _value: prepared_threads.append(threading.get_ident()),
    )
    request_recording_pair(tmp_path)
    caller_thread = threading.get_ident()
    source = np.arange(8 * 12 * 3, dtype=np.uint8).reshape(8, 12, 3)
    released = threading.Event()
    lease = FrameLease(source, released.set)
    published_frames: list[np.ndarray] = []

    def publish(frame, *, frame_index, captured_at_ns, metadata):
        published_frames.append(frame.copy())

    publisher.writers["A"].publish = publish  # type: ignore[method-assign]
    publisher.start()
    try:
        publisher.submit(
            RecordingPublishItem(
                slot_id="A",
                frame_index=1,
                captured_at=1.0,
                frame=source,
                source_frame_size=(12, 8),
                snapshots=(),
                lease=lease,
            )
        )
        assert released.wait(timeout=1.0)
        deadline = time.monotonic() + 1.0
        while not published_frames and time.monotonic() < deadline:
            time.sleep(0.01)

        expected = cv2.resize(source, (6, 4), interpolation=cv2.INTER_AREA)
        assert len(published_frames) == 1
        np.testing.assert_array_equal(published_frames[0], expected)
        assert prepared_threads and prepared_threads[0] != caller_thread
    finally:
        publisher.close()


def test_recording_unavailable_frame_keeps_sync_without_storing_camera_pixels(
    tmp_path: Path,
    monkeypatch,
) -> None:
    publisher = RecordingPublisher(
        ("A",),
        ipc_dir=tmp_path,
        max_width=320,
        max_height=180,
    )
    request_recording_pair(tmp_path)
    published: list[tuple[np.ndarray, dict[str, object]]] = []
    snapshot = SimpleNamespace(payload=lambda: pytest.fail("dark-frame tracks were serialized"))

    def unexpected_resize(*_args, **_kwargs):
        pytest.fail("dark camera pixels were resized")

    def publish(frame, *, frame_index, captured_at_ns, metadata):
        published.append((frame.copy(), metadata))

    monkeypatch.setattr("pipeline.recording.publish.resize_preview", unexpected_resize)
    publisher.writers["A"].publish = publish  # type: ignore[method-assign]
    publisher.start()
    try:
        publisher.submit(
            RecordingPublishItem(
                slot_id="A",
                frame_index=7,
                captured_at=1.25,
                frame=None,
                source_frame_size=(640, 360),
                snapshots=(snapshot,),
                recording_available=False,
                recording_unavailable_reason="low_light",
                detector_signal={"enabled": True, "usable": False, "luma": 8.5},
            )
        )
        deadline = time.monotonic() + 1.0
        while not published and time.monotonic() < deadline:
            time.sleep(0.01)

        assert len(published) == 1
        frame, metadata = published[0]
        assert frame.shape == (180, 320, 3)
        assert np.count_nonzero(frame) > 0
        assert metadata["tracks"] == []
        assert metadata["recording_available"] is False
        assert metadata["recording_unavailable_reason"] == "low_light"
        assert metadata["detector_signal"] == {
            "enabled": True,
            "usable": False,
            "luma": 8.5,
        }
    finally:
        publisher.close()


def test_recording_latest_only_queue_releases_replaced_and_closed_leases(tmp_path: Path) -> None:
    publisher = RecordingPublisher(("A",), ipc_dir=tmp_path)
    released: list[int] = []
    frame1 = np.zeros((4, 6, 3), dtype=np.uint8)
    frame2 = np.ones((4, 6, 3), dtype=np.uint8)
    lease1 = FrameLease(frame1, lambda: released.append(1))
    lease2 = FrameLease(frame2, lambda: released.append(2))

    publisher.submit(
        RecordingPublishItem("A", 1, 1.0, frame1, (6, 4), (), lease=lease1)
    )
    publisher.submit(
        RecordingPublishItem("A", 2, 2.0, frame2, (6, 4), (), lease=lease2)
    )
    assert released == [1]

    publisher.close()
    assert released == [1, 2]


def test_prepared_detector_content_removes_letterbox_without_cropping_camera() -> None:
    detector = np.full((384, 640, 3), 114, dtype=np.uint8)
    detector[12:372] = 23

    content, scale = prepared_detector_content(detector, (1080, 1920, 3))

    assert content.shape == (360, 640, 3)
    assert scale == pytest.approx(1.0 / 3.0)
    assert np.all(content == 23)


def test_preview_annotation_can_reuse_its_owned_frame_buffer() -> None:
    frame = np.zeros((24, 32, 3), dtype=np.uint8)
    snapshot = SimpleNamespace(
        pose_keypoints=None,
        bbox=(2, 3, 20, 21),
        is_known=False,
        label="unknown",
        track_id=4,
        pose_direction=None,
    )

    rendered = annotate_preview(frame, (snapshot,), scale=1.0, copy=False)

    assert rendered is frame
    assert np.any(frame)


def test_preview_dense_same_color_boxes_match_simple_rectangles() -> None:
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    snapshots = tuple(
        SimpleNamespace(
            pose_keypoints=None,
            bbox=(5 + index * 7, 8 + index * 3, 80 + index * 7, 150),
            is_known=False,
            label=f"Unknown-{index}",
            pad_status="ambiguous",
            track_id=index,
        )
        for index in range(20)
    )
    expected = frame.copy()
    for snapshot in snapshots:
        x1, y1, x2, y2 = snapshot.bbox
        cv2.rectangle(expected, (x1, y1), (x2, y2), (0, 190, 255), 2)

    rendered = annotate_preview(
        frame.copy(),
        snapshots,
        scale=1.0,
        copy=False,
        show_pose=False,
        show_labels=False,
    )

    np.testing.assert_array_equal(rendered, expected)


def test_preview_preserves_mixed_color_overlap_order() -> None:
    frame = np.zeros((100, 120, 3), dtype=np.uint8)
    snapshots = (
        SimpleNamespace(
            pose_keypoints=None, bbox=(5, 5, 90, 80), is_known=False,
            label="Unknown-1", pad_status="ambiguous", track_id=1,
        ),
        SimpleNamespace(
            pose_keypoints=None, bbox=(20, 10, 100, 90), is_known=True,
            label="Known", pad_status="live", track_id=2,
        ),
        SimpleNamespace(
            pose_keypoints=None, bbox=(10, 20, 110, 70), is_known=True,
            label="Known", pad_status="spoof", track_id=3,
        ),
    )
    expected = frame.copy()
    for snapshot in snapshots:
        x1, y1, x2, y2 = snapshot.bbox
        cv2.rectangle(
            expected,
            (x1, y1),
            (x2, y2),
            _preview_color(snapshot),
            2,
        )

    rendered = annotate_preview(
        frame.copy(),
        snapshots,
        scale=1.0,
        copy=False,
        show_pose=False,
        show_labels=False,
    )

    np.testing.assert_array_equal(rendered, expected)


def test_preview_box_color_survives_yuv420_chroma_subsampling() -> None:
    frame = np.full((180, 320, 3), 240, dtype=np.uint8)
    snapshot = SimpleNamespace(
        pose_keypoints=None,
        bbox=(41, 51, 201, 151),
        is_known=False,
        label="Unknown",
        pad_status="ambiguous",
        track_id=1,
    )

    rendered = annotate_preview(
        frame,
        (snapshot,),
        scale=1.0,
        copy=False,
        show_pose=False,
        show_labels=False,
    )
    yuv420 = cv2.cvtColor(rendered, cv2.COLOR_BGR2YUV_I420)
    decoded = cv2.cvtColor(yuv420, cv2.COLOR_YUV2BGR_I420)

    blue, green, red = (int(value) for value in decoded[80, 41])
    assert red - blue > 150
    assert green - blue > 100


def test_preview_identity_badge_uses_confirmed_name_and_spoof_state() -> None:
    known = SimpleNamespace(is_known=True, label="Alice", pad_status="live")
    unknown = SimpleNamespace(is_known=False, label="Unknown-97", pad_status="ambiguous")
    spoof = SimpleNamespace(is_known=True, label="Alice", pad_status="spoof")

    assert _preview_label(known) == "Alice"
    assert _preview_color(known) == (70, 220, 120)
    assert _preview_label(unknown) is None
    assert _preview_color(unknown) == (0, 190, 255)
    assert _preview_label(spoof) == "Alice"
    assert _preview_color(spoof) == (40, 40, 235)


def test_diagnostics_names_scores_and_geometry_stay_distinct(monkeypatch) -> None:
    import cv2

    snapshot = SimpleNamespace(
        pose_keypoints=None, bbox=(40, 150, 160, 300), is_known=True,
        label="Test Person", track_id=3, confidence=.87,
        candidate_score=.67, candidate_margin=.08, match_frame_index=99,
        pad_status="live", pad_live_score=.98, pad_frame_index=98,
        face_work_status="confirmed", face_rejection_reason=None,
        association_cost=.12, association_margin=None,
    )
    texts = []
    original_put_text = cv2.putText
    def capture(image, text, *args, **kwargs):
        texts.append(text)
        return original_put_text(image, text, *args, **kwargs)
    monkeypatch.setattr(cv2, "putText", capture)
    frame = np.zeros((360, 640, 3), dtype=np.uint8)

    rendered = annotate_preview(frame, (snapshot,), scale=1, show_diagnostics=True)
    assert "ID 3 | Test Person" in texts
    assert "YOLO 87% | Last face score 0.67 gap 0.08 @F99" in texts
    assert "PAD live score 0.98 @F98 | confirmed" in texts
    assert "Tracker cost 0.120 | no competitor" in texts
    np.testing.assert_array_equal(rendered[250, 40], [255, 255, 255])
    assert not frame.any()

    texts.clear()
    annotate_preview(frame, (snapshot,), scale=1, show_diagnostics=True, show_labels=False)
    assert "ID 3 | Confirmed" in texts
    assert all("Test Person" not in text for text in texts)


def test_preview_can_hide_each_overlay_without_changing_inference_data() -> None:
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    snapshot = SimpleNamespace(
        pose_keypoints=None,
        bbox=(40, 50, 120, 160),
        is_known=True,
        label="Alice",
    )
    rendered = annotate_preview(
        frame.copy(),
        (snapshot,),
        scale=1.0,
        copy=False,
        show_boxes=False,
        show_pose=False,
        show_labels=False,
    )
    assert not np.any(rendered)


def test_preview_badge_overlap_stays_near_its_box() -> None:
    occupied = [(100, 96, 250, 120)]
    badge = _place_preview_badge(
        anchor_x=180,
        anchor_y=120,
        width=150,
        height=24,
        frame_width=640,
        frame_height=360,
        occupied=occupied,
    )

    assert badge == (204, 88, 354, 112)
    assert _badge_connector((180, 120, 300, 260), badge) == (
        (180, 120),
        (204, 112),
    )


def test_capture_worker_frame_index_survives_child_sequence_reset() -> None:
    worker = CaptureWorker(
        "A",
        SimpleNamespace(index=0),
        {},
        LatestFrameScheduler(("A",), {"A": 30.0}),
        threading.Event(),
        1.0,
    )

    first_reader_indices = [worker._allocate_frame_index() for _ in range(3)]
    restarted_reader_indices = [worker._allocate_frame_index() for _ in range(2)]

    assert first_reader_indices == [0, 1, 2]
    assert restarted_reader_indices == [3, 4]


def test_capture_worker_restart_waits_for_reopened_reader_to_be_ready() -> None:
    worker = CaptureWorker(
        "A",
        SimpleNamespace(index=0),
        {},
        LatestFrameScheduler(("A",), {"A": 30.0}),
        threading.Event(),
        1.0,
    )
    replacement = SimpleNamespace(is_alive=lambda: True)

    class Previous:
        @staticmethod
        def is_alive() -> bool:
            return True

        @staticmethod
        def stop() -> None:
            with worker._reader_lock:
                worker._reader = replacement
            with worker._state_lock:
                worker._ready_generation += 1

    worker._reader = Previous()
    worker._ready_generation = 1

    worker.restart(timeout=1.0)

    assert worker.restart_count == 1
    assert worker._reader is replacement


def test_engine_can_publish_starting_status_before_config_is_loaded(
    tmp_path: Path,
) -> None:
    engine = ProductionEngine(
        config_path=tmp_path / "config.json",
        registry_path=tmp_path / "registry.json",
        ipc_dir=tmp_path / "ipc",
    )

    engine._publish_status("starting")

    status = json.loads((tmp_path / "ipc" / "status.json").read_text())
    assert status["state"] == "starting"
    assert status["health"]["yolo_runtime"] is None
    assert status["health"]["topdown_pose_runtime"] is None

    engine.scheduler = LatestFrameScheduler(("A", "B"), {"A": 30.0, "B": 25.0})
    engine._publish_status("starting")
    status = json.loads((tmp_path / "ipc" / "status.json").read_text())
    assert status["health"]["target_pair_fps"] == 25.0


def test_shutdown_persists_confirmed_crossing_from_last_passage_batch(tmp_path: Path) -> None:
    engine = ProductionEngine(
        config_path=tmp_path / "config.json",
        registry_path=tmp_path / "registry.json",
        ipc_dir=tmp_path / "ipc",
    )
    path = tmp_path / "attendance.sqlite3"
    engine.attendance = AttendanceStore(path=path, run_id=engine.run_id)
    history = []

    def drain():
        event = {"status": "confirmed", "direction": "entry", "timestamp_ms": time.monotonic() * 1000}
        history.append(dict(event, event_id="last", identity_label="Example"))
        history.append(dict(event, event_id="anonymous"))

    engine.passage = engine.passage_worker = SimpleNamespace(
        close=drain, snapshot=lambda: {"events": list(history)},
    )
    engine._shutdown()
    records = read_attendance_events(path=path)["events"]
    assert [(r["passage_event_id"], r["kind"]) for r in records] == [("last", "entered")]


@pytest.mark.parametrize("blocked_store", ["attendance", "face_gallery"])
def test_status_heartbeat_survives_slow_evidence_flush_and_coalesces_backlog(
    tmp_path: Path, monkeypatch, blocked_store: str,
) -> None:
    engine = ProductionEngine(
        config_path=tmp_path / "config.json",
        registry_path=tmp_path / "registry.json",
        ipc_dir=tmp_path / "ipc",
    )
    started, release, retried = threading.Event(), threading.Event(), threading.Event()
    published = threading.Event()
    calls = []

    def flush():
        calls.append(threading.get_ident())
        if len(calls) == 1:
            started.set()
            release.wait(8)
        else:
            retried.set()

    setattr(engine, blocked_store, SimpleNamespace(flush=flush, status=lambda: {"enabled": True}))
    publish = engine._publish_status

    def signal(state, **kwargs):
        publish(state, **kwargs)
        published.set()

    monkeypatch.setattr(engine, "_publish_status", signal)
    engine._start_status_publisher()
    try:
        engine._request_status("starting")
        assert started.wait(3)
        assert published.wait(2)
        # The real IPC document must advance while the prior flush is blocked.
        for state in ("running", "starting", "running"):
            published.clear()
            engine._request_status(state)
            assert published.wait(2)
            status = json.loads((engine.ipc_dir / "status.json").read_text())
            assert status["state"] == state
            assert len(calls) == 1
        release.set()
        assert retried.wait(3)
    finally:
        release.set()
        engine._stop_status_publisher()
    assert len(calls) == 2 and calls[0] == calls[1]


def test_status_publish_survives_candidate_gallery_flush_failure(
    tmp_path: Path,
    caplog,
) -> None:
    engine = ProductionEngine(
        config_path=tmp_path / "config.json",
        registry_path=tmp_path / "registry.json",
        ipc_dir=tmp_path / "ipc",
    )
    engine.production_config = load_production_config(
        Path("pipeline/runtime/config.json")
    )

    class FailingCandidateGallery:
        @staticmethod
        def flush() -> None:
            raise OSError("simulated candidate persistence outage")

        @staticmethod
        def status() -> dict[str, object]:
            return {
                "enabled": True,
                "pending": 3,
                "persisted": 100,
                "dropped_pending": 2,
            }

    engine.face_gallery = FailingCandidateGallery()
    engine._flush_evidence()
    engine._publish_status("starting")

    status = json.loads((tmp_path / "ipc" / "status.json").read_text())
    assert status["state"] == "starting"
    assert status["health"]["face_gallery"]["enabled"] is True
    assert status["health"]["face_gallery"]["pending"] == 3
    assert "Could not flush candidate face evidence" in caplog.text


def test_camera_roles_are_derived_from_viewpoint_not_slot_order() -> None:
    assert _camera_role("outside_cam") == "outside"
    assert _camera_role("Inside Camera") == "inside"
    assert _camera_role("standalone") is None


def test_pose_keypoints_follow_bytetrack_detection_index() -> None:
    pose_data = np.zeros((2, 17, 3), dtype=np.float32)
    pose_data[1, 0] = (100.0, 50.0, 0.9)
    tracked_row = np.array([0, 0, 200, 400, 7, 0.8, 0, 1], dtype=np.float32)

    keypoints = BatchedPersonTracker._pose_for_tracked_row(
        tracked_row,
        pose_data,
    )

    assert keypoints is not None
    assert keypoints[0] == pytest.approx((100.0, 50.0, 0.9))


def test_pose_direction_is_conservative_and_camera_relative() -> None:
    keypoints = np.zeros((17, 3), dtype=np.float32)
    keypoints[0] = (100, 80, 0.9)
    keypoints[1] = (80, 70, 0.9)
    keypoints[2] = (120, 70, 0.9)

    assert estimate_pose_direction(keypoints, (20, 20, 180, 300)) == "FRONT"
    keypoints[0, 0] = 70
    assert estimate_pose_direction(keypoints, (20, 20, 180, 300)) == "CAMERA LEFT"


def test_scheduler_never_emits_single_while_both_cameras_are_healthy() -> None:
    scheduler = LatestFrameScheduler(("A", "B"), {"A": 30.0, "B": 29.9})
    scheduler.set_slot_state("A", "healthy")
    scheduler.set_slot_state("B", "healthy")
    scheduler.publish(_packet("A", 1, 1.0))
    result: list[list[FramePacket]] = []

    worker = threading.Thread(
        target=lambda: result.append(
            scheduler.next_batch(stop_event=threading.Event(), idle_poll_seconds=1.0)[0]
        )
    )
    worker.start()
    worker.join(timeout=0.05)
    assert worker.is_alive()

    scheduler.publish(_packet("B", 1, 1.01))
    worker.join(timeout=1.0)

    assert [packet.slot_id for packet in result[0]] == ["A", "B"]


def test_scheduler_degrades_to_single_only_after_other_camera_is_down() -> None:
    scheduler = LatestFrameScheduler(("A", "B"), {"A": 30.0, "B": 30.0})
    scheduler.set_slot_state("A", "healthy")
    scheduler.set_slot_state("B", "healthy")
    scheduler.set_slot_state("B", "down")
    scheduler.publish(_packet("A", 1, 1.0))

    packets, _waited = scheduler.next_batch(stop_event=threading.Event())

    assert [packet.slot_id for packet in packets] == ["A"]


def test_scheduler_does_not_degrade_before_every_camera_has_started() -> None:
    scheduler = LatestFrameScheduler(("A", "B"), {"A": 30.0, "B": 30.0})
    scheduler.set_slot_state("A", "healthy")
    scheduler.set_slot_state("B", "down")
    scheduler.publish(_packet("A", 1, 1.0))
    stop = threading.Event()
    result: list[list[FramePacket]] = []
    worker = threading.Thread(
        target=lambda: result.append(
            scheduler.next_batch(stop_event=stop, idle_poll_seconds=1.0)[0]
        )
    )
    worker.start()
    worker.join(timeout=0.05)
    assert worker.is_alive()

    scheduler.set_slot_state("B", "healthy")
    scheduler.publish(_packet("B", 1, 1.01))
    worker.join(timeout=1.0)

    assert [packet.slot_id for packet in result[0]] == ["A", "B"]


def test_enrollment_gpu_proxy_runs_only_when_engine_services_the_queue() -> None:
    class Target:
        backend_id = "test"

        def embed_detections_batch(self, values):
            return [(value + 1, None) for value in values]

    gpu_queue = LowPriorityGpuQueue()
    proxy = EnrollmentEmbedderProxy("test", gpu_queue, detection_preparer=lambda frames: frames, detection_finisher=lambda frames, prepared, outputs: outputs)
    result: list[object] = []
    worker = threading.Thread(target=lambda: result.append(proxy.embed_detection(41)))
    worker.start()
    worker.join(timeout=0.05)
    assert worker.is_alive()

    assert gpu_queue.process_one(Target()) == "embed_detections_batch"
    worker.join(timeout=1.0)

    assert result == [(42, None)]


def test_enrollment_gpu_queue_close_unblocks_pending_call() -> None:
    gpu_queue = LowPriorityGpuQueue()
    errors: list[BaseException] = []

    def call() -> None:
        try:
            gpu_queue.call("embed_detections_batch", [41])
        except BaseException as exc:
            errors.append(exc)

    worker = threading.Thread(target=call)
    worker.start()
    deadline = time.monotonic() + 1.0
    while gpu_queue._pending is None and time.monotonic() < deadline:
        time.sleep(0.01)

    gpu_queue.close()
    worker.join(timeout=1.0)

    assert not worker.is_alive()
    assert len(errors) == 1
    assert str(errors[0]) == "GPU request queue closed"
    with pytest.raises(RuntimeError, match="GPU request queue is closed"):
        gpu_queue.call("embed_detections_batch", [42])


def test_enrollment_gpu_timeout_retracts_unserviced_request() -> None:
    class Target:
        calls = 0

        def embed_detections_batch(self, values):
            self.calls += 1
            return [value + 1 for value in values]

    gpu_queue = LowPriorityGpuQueue()
    target = Target()

    with pytest.raises(TimeoutError, match="timed out"):
        gpu_queue.call("embed_detections_batch", [41], timeout=0.03)

    assert gpu_queue._pending is None
    assert gpu_queue.process_one(target) is None
    assert target.calls == 0

    result: list[object] = []
    worker = threading.Thread(
        target=lambda: result.append(gpu_queue.call("embed_detections_batch", [42], timeout=1.0))
    )
    worker.start()
    deadline = time.monotonic() + 1.0
    while gpu_queue._pending is None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert gpu_queue.process_one(target) == "embed_detections_batch"
    worker.join(timeout=1.0)

    assert result == [[43]]
    assert target.calls == 1


def test_enrollment_gpu_timeout_budget_includes_waiting_for_pending_slot() -> None:
    gpu_queue = LowPriorityGpuQueue()
    first_errors: list[BaseException] = []

    def first_call() -> None:
        try:
            gpu_queue.call("embed_detections_batch", [1], timeout=1.0)
        except BaseException as exc:
            first_errors.append(exc)

    first = threading.Thread(target=first_call)
    first.start()
    deadline = time.monotonic() + 1.0
    while gpu_queue._pending is None and time.monotonic() < deadline:
        time.sleep(0.01)

    started = time.monotonic()
    with pytest.raises(TimeoutError, match="timed out"):
        gpu_queue.call("embed_detections_batch", [2], timeout=0.04)
    elapsed = time.monotonic() - started

    assert elapsed < 0.25
    assert gpu_queue._pending is not None
    gpu_queue.close()
    first.join(timeout=1.0)
    assert len(first_errors) == 1
    assert str(first_errors[0]) == "GPU request queue closed"


def test_enrollment_gpu_close_unblocks_caller_waiting_for_pending_slot() -> None:
    gpu_queue = LowPriorityGpuQueue()
    errors: list[BaseException] = []

    first = threading.Thread(
        target=lambda: pytest.raises(RuntimeError, gpu_queue.call, "embed_detections_batch", [1], timeout=1.0)
    )
    first.start()
    deadline = time.monotonic() + 1.0
    while gpu_queue._pending is None and time.monotonic() < deadline:
        time.sleep(0.01)

    def second_call() -> None:
        try:
            gpu_queue.call("embed_detections_batch", [2], timeout=1.0)
        except BaseException as exc:
            errors.append(exc)

    second = threading.Thread(target=second_call)
    second.start()
    time.sleep(0.02)
    gpu_queue.close()
    first.join(timeout=1.0)
    second.join(timeout=1.0)

    assert not second.is_alive()
    assert len(errors) == 1
    assert str(errors[0]) == "GPU request queue is closed"


def test_enrollment_gpu_proxy_batches_embeddings_on_the_engine_thread() -> None:
    class Target:
        def embed_detections_batch(self, values):
            return [value * 2 for value in values]

    gpu_queue = LowPriorityGpuQueue()
    proxy = EnrollmentEmbedderProxy("test", gpu_queue, max_embedding_batch_size=4, detection_preparer=lambda frames: frames, detection_finisher=lambda frames, prepared, outputs: outputs)
    assert proxy.max_embedding_batch_size == 4
    result: list[object] = []
    worker = threading.Thread(
        target=lambda: result.append(proxy.embed_detections_batch([1, 2, 3, 4]))
    )
    worker.start()
    worker.join(timeout=0.05)
    assert worker.is_alive()

    assert gpu_queue.process_one(Target()) == "embed_detections_batch"
    worker.join(timeout=1.0)

    assert result == [[2, 4, 6, 8]]


def test_enrollment_embedding_request_waits_and_splits_to_fit_available_time() -> None:
    queue = LowPriorityGpuQueue()
    result = []
    worker = threading.Thread(target=lambda: result.append(queue.call("embed_detections_batch", [1, 2, 3, 4], timeout=2)))
    worker.start()
    deadline = time.monotonic() + 1
    while queue._pending is None and time.monotonic() < deadline:
        time.sleep(.001)
    batches = []
    target = SimpleNamespace(embed_detections_batch=lambda values: batches.append(list(values)) or [value * 2 for value in values])
    assert queue.process_one(target, embedding_capacity=0) is None
    assert queue._pending is not None and worker.is_alive()
    assert queue.process_one(target, embedding_capacity=3) == "embed_detections_batch"
    assert worker.is_alive()
    assert queue.process_one(target, embedding_capacity=1) == "embed_detections_batch"
    worker.join(timeout=1)
    assert result == [[2, 4, 6, 8]]
    assert batches == [[1, 2, 3], [4]]


@pytest.mark.parametrize("remaining,expected", [(.030, 2), (.023, 1), (.013, 0)])
def test_enrollment_pose_admission_keeps_live_b2_and_uses_only_remaining_camera_time(remaining, expected) -> None:
    engine = ProductionEngine(config_path=Path("pipeline/runtime/config.json"), registry_path=Path("registry.json"))
    engine.tracker = SimpleNamespace(pose=SimpleNamespace(batch_seconds={1: .008, 2: .013, 3: .018, 4: .023}, enrollment_prepare_seconds=.001))
    engine.scheduler = SimpleNamespace(has_nominal_slack=lambda required: required <= remaining)
    assert engine._enrollment_pose_capacity(2) == expected
    engine.streams = {"A": SimpleNamespace(recognition=SimpleNamespace(pending_anti_spoof_count=lambda: 1, approved_face_count=lambda: 0))}
    assert engine._enrollment_pose_capacity(2) == 0
    engine.streams = {}
    engine.scheduler.has_nominal_slack = lambda required: False
    assert engine._enrollment_pose_capacity(2) == 0


def test_enrollment_recovers_after_busy_scene_without_removing_cpu_reserve(monkeypatch) -> None:
    engine = ProductionEngine(config_path=Path("pipeline/runtime/config.json"), registry_path=Path("registry.json"))
    engine.tracker = SimpleNamespace(pose=SimpleNamespace(
        last_finished_at=1.0, batch_seconds={1: .008, 2: .013, 3: .018, 4: .023},
        enrollment_prepare_seconds=.001,
    ))
    engine.scheduler = SimpleNamespace(has_nominal_slack=lambda required: required <= .020)
    monkeypatch.setattr("pipeline.runtime.engine.time.monotonic", lambda: 2.0)
    engine.tracker.pose.last_finished_at = 1.975
    engine._update_pose_tail(1.0, 1.999)
    assert engine._pose_tail_seconds == pytest.approx(.025)
    assert engine._enrollment_pose_capacity(0) == 0
    for _ in range(100):
        engine._update_pose_tail(1.975, 1.999)
    assert .002 <= engine._pose_tail_seconds < .004
    assert engine._enrollment_pose_capacity(0) == 2
    engine._update_pose_tail(1.975, 1.970)
    assert engine._pose_tail_seconds == pytest.approx(.030)
    assert engine._enrollment_pose_capacity(0) == 0


def test_enrollment_pose_batch_keeps_cpu_prep_and_finish_off_engine_thread() -> None:
    caller_thread = threading.get_ident()
    calls: list[tuple[str, int]] = []

    def prepare(values):
        calls.append(("prepare", threading.get_ident()))
        return list(values)

    def finish(values, prepared, outputs):
        calls.append(("finish", threading.get_ident()))
        assert list(values) == prepared
        return outputs

    class Target:
        def prepare_mixed_input(self, shared_input, indices, prepared):
            return None

        def infer_frames(self, prepared, **kwargs):
            calls.append(("forward", threading.get_ident()))
            return [value + 10 for value in prepared], 0.0, 0.0, 0.0

    gpu_queue = LowPriorityGpuQueue()
    proxy = EnrollmentEmbedderProxy(
        "test",
        gpu_queue,
        max_detection_batch_size=2,
        detection_preparer=prepare,
        detection_finisher=finish,
    )
    result: list[object] = []
    worker = threading.Thread(
        target=lambda: result.append(proxy.detect_best_batch([1, 2]))
    )
    worker.start()
    worker.join(timeout=0.05)
    assert worker.is_alive()

    assert gpu_queue.process_one(None, pose_runner=Target()) == "pose"
    worker.join(timeout=1.0)

    assert result == [[11, 12]]
    worker_thread = calls[0][1]
    assert worker_thread != caller_thread
    assert calls == [
        ("prepare", worker_thread),
        ("forward", caller_thread),
        ("finish", worker_thread),
    ]


def test_capture_sequence_missing_accounting_handles_gaps_and_restarts() -> None:
    worker = CaptureWorker(
        "A", SimpleNamespace(index=0), {},
        LatestFrameScheduler(("A",), {"A": 30.0}), threading.Event(), 1.0,
    )
    for previous, current in ((None, 1), (1, 2), (2, 5), (5, 1), (1, 3)):
        worker._record_capture_sequence_gap(previous, current)
    assert worker.capture_sequence_missing_total == 3
    assert worker.snapshot(now=0.0)["capture_sequence_missing_total"] == 3
