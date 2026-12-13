from __future__ import annotations

import json
import os
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
import threading
import time

import pytest
import numpy as np

from pipeline.recording.recorder import (
    AutomaticRecorder,
    AutomaticRecordingPolicy,
    FACE_EVIDENCE_POST_ROLL_SECONDS,
    RECORDING_LOOKBACK_SECONDS,
    RecorderHealthDecision,
    RecorderHealthGate,
    RecordingRetention,
    RETENTION_BACKGROUND,
    RETENTION_CONTEXT,
    RETENTION_EVENT,
    _next_periodic_deadline,
    activity_from_status,
    useful_face_capture_epochs,
    recover_interrupted_sessions,
)
from pipeline.runtime.doorway import PASSAGE_CONTACT_PAIR_SECONDS, touches_bottom
from pipeline.recording.ipc import RecordingFrame
from pipeline.recording.sidecars import (
    TRACKS_30FPS_JSONL,
    TRACKS_30FPS_JSONL_GZ,
    compress_samples_sidecar,
    open_jsonl_text,
)
from pipeline.recording.writer import (
    DualPreviewRecorder,
    RECORDING_COMPLETE_MARKER,
    REVIEW_LEASE_MARKER,
    VALIDATION_AUDIT_COMPLETE_MARKER,
    VALIDATION_AUDIT_MARKER,
)


def _policy(tmp_path: Path, **overrides):
    values = {
        "root": tmp_path,
        "recording_reserve_bytes": 0,
        "health_suspend_seconds": 5.0,
    }
    values.update(overrides)
    return AutomaticRecordingPolicy(**values)


def _status(*, tracks=False, pending=0, event=None, events=None, memory="healthy", rate=29.0, ring=0):
    return {
        "state": "running",
        "published_at_monotonic_ns": 10_000_000_000,
        "health": {
            "memory_pressure": memory,
            "cpu_temp_c": 58.0,
            "gpu_temp_c": 58.0,
            "target_pair_fps": 29.4,
        },
        "streams": {
            slot: {
                "camera": {"role": "inside_cam" if slot == "A" else "outside_cam"},
                "processed": {"current_2s": rate},
                "capture_health": {"ring_no_free_slots": ring},
                "last_bottom_contact_at_ns": 10_000_000_000 if tracks else 0,
                "tracks": (
                    [
                        {
                            "track_id": 1,
                            "pose_keypoints": [[1.0, 1.0, 0.9]],
                        }
                    ]
                    if tracks and slot == "A"
                    else []
                ),
            }
            for slot in ("A", "B")
        },
        "passage": {
            "pending": pending,
            "events": list(events or ([] if event is None else [event])),
            "last_event": event,
        },
    }


def _status_with_inside_signal(*, usable: bool | None, enabled: bool = True):
    status = _status(tracks=True, event={"event_id": "private-event", "status": "confirmed"})
    status["streams"]["A"]["detector_signal"] = {
        "enabled": enabled,
        "usable": usable,
        "luma": 19.25,
        "contrast": 10.5,
    }
    status["passage"].update(
        {
            "mode": "production",
            "candidate_id": "production-candidate",
            "model_sha256": "a" * 64,
        }
    )
    return status


def _opportunity_rows(recorder: AutomaticRecorder):
    path = recorder.validation_audit_opportunities_path
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _session(
    root: Path,
    name: str,
    retention_class: str,
    started_at: str,
    size: int,
    *,
    state="complete",
    validation_audit: bool = False,
    trigger_reasons: list[str] | None = None,
    event_group_id: str | None = None,
    passage_events: list[dict] | None = None,
):
    session = root / name
    session.mkdir(parents=True)
    (session / "payload.bin").write_bytes(b"x" * size)
    (session / "manifest.json").write_text(
        json.dumps(
            {
                "state": state,
                "started_at": started_at,
                "metadata": {
                    "automatic": True,
                    "retention_class": retention_class,
                    "trigger_reasons": list(trigger_reasons or ()),
                    "event_group_id": event_group_id,
                },
                "review_summary": {"passage_events": list(passage_events or ())},
            }
        ),
        encoding="utf-8",
    )
    if validation_audit:
        (session / VALIDATION_AUDIT_MARKER).write_bytes(b"")
    return session


def test_periodic_deadline_stays_phase_aligned_and_skips_missed_slots():
    assert _next_periodic_deadline(0.0, 10.0, 0.1) == 10.1
    assert _next_periodic_deadline(10.1, 10.12, 0.1) == 10.2
    assert _next_periodic_deadline(10.2, 10.56, 0.1) == 10.6


def test_status_publishes_recorder_queue_pressure(tmp_path):
    from pipeline.recording.writer import DualPreviewRecorder

    status_path = tmp_path / "status.json"
    automatic = AutomaticRecorder(
        _policy(tmp_path / "recordings"),
        ipc_dir=tmp_path / "ipc", status_path=status_path,
    )
    automatic.recorder = DualPreviewRecorder(tmp_path / "session", queue_size=8)
    automatic.recorder._queue_high_watermark = 8
    automatic.recorder._queue_full_events = 2
    automatic._publish_state(force=True)
    status = json.loads(status_path.read_text())
    assert status["writer_queue_pressure"] == {
        "capacity": 8, "high_watermark": 8, "full_events": 2,
    }
    assert status["session_started_at_monotonic_ns"] is None
    automatic.current_session = tmp_path / "session"
    automatic.session_started_at = 12.5
    automatic._publish_state(force=True)
    assert json.loads(status_path.read_text())["session_started_at_monotonic_ns"] == 12_500_000_000


def test_recorder_waits_for_real_deadlines_instead_of_polling_at_50hz(tmp_path, monkeypatch):
    recorder = AutomaticRecorder(
        _policy(tmp_path / "recordings"),
        ipc_dir=tmp_path / "ipc",
        status_path=tmp_path / "status.json",
    )
    monkeypatch.setattr("pipeline.recording.recorder.time.monotonic", lambda: 10.0)
    recorder.next_status_poll_at = 10.2
    recorder.next_retention_at = 70.0
    recorder.next_state_publish_at = 11.0

    assert recorder._seconds_until_next_work() == pytest.approx(0.2)

    recorder.recorder = object()  # only presence matters for scheduling
    recorder._effective_fps = 2.0
    recorder._last_health = RecorderHealthDecision(True, 2.0, ())
    recorder.next_sample_at = 10.05
    assert recorder._seconds_until_next_work() == pytest.approx(0.05 - 1.0 / 30.0)

    recorder._source_request_token = 123
    assert recorder._seconds_until_next_work() == pytest.approx(0.05)

    recorder.next_sample_at = 9.99
    assert recorder._seconds_until_next_work() == pytest.approx(0.01)


def test_recorder_primes_one_persistent_source_request_before_sample_deadline(tmp_path, monkeypatch):
    requests: list[int] = []

    def request(_path):
        token = 100 + len(requests)
        requests.append(token)
        return token

    monkeypatch.setattr("pipeline.recording.recorder.request_recording_pair", request)
    recorder = AutomaticRecorder(
        _policy(tmp_path / "recordings"),
        ipc_dir=tmp_path / "ipc",
        status_path=tmp_path / "status.json",
    )
    recorder.recorder = object()  # sampling stops before submit while not due
    recorder._effective_fps = 15.0
    recorder._last_health = RecorderHealthDecision(True, 15.0, ())
    recorder.next_sample_at = 1.0

    recorder._sample_if_due(0.96)
    assert requests == []
    recorder._sample_if_due(0.967)
    assert requests == [100]
    recorder._sample_if_due(0.98)
    assert requests == [100]
    assert recorder._source_request_token == 100


def test_activity_promotes_paired_bottom_contact():
    active, reasons = activity_from_status(_status(tracks=True))
    assert active
    assert reasons == ("paired_bottom_contact",)


def test_useful_face_capture_epochs_require_live_pad_and_eligible_quality():
    status = _status()
    status["streams"]["A"]["tracks"] = [
        {
            "track_id": 7,
            "face_capture": {
                "track_epoch_frame_index": 101,
                "source_frame_index": 120,
                "pad_status": "live",
                "quality": {"eligible": True},
            },
        },
        {
            "track_id": 8,
            "face_capture": {
                "track_epoch_frame_index": 201,
                "source_frame_index": 220,
                "pad_status": "spoof",
                "quality": {"eligible": True},
            },
        },
        {
            "track_id": 9,
            "face_capture": {
                "track_epoch_frame_index": 301,
                "source_frame_index": 320,
                "pad_status": "live",
                "quality": {"eligible": False},
            },
        },
    ]

    assert useful_face_capture_epochs(status) == {("A", 7, 101)}


def test_useful_face_capture_epochs_keep_queued_capture_after_later_rejection():
    status = _status()
    status["streams"]["A"]["tracks"] = [
        {
            "track_id": 7,
            "face_capture": {
                "track_epoch_frame_index": 101,
                "source_frame_index": 140,
                "pad_status": "live",
                "quality": {"eligible": False},
                "status": "quality",
                "last_queued_source_frame_index": 120,
                "last_queued_source_timestamp_ms": 4000.0,
                "last_queued_track_epoch_frame_index": 101,
            },
        }
    ]

    assert useful_face_capture_epochs(status) == {("A", 7, 101)}


def test_useful_face_capture_epochs_include_recently_retired_queued_capture():
    status = _status()
    status["streams"]["A"]["tracks"] = []
    status["streams"]["A"]["recognition_progress"] = {
        "recent_retirements": [
            {
                "track_id": 7,
                "last_queued_source_frame_index": 120,
                "last_queued_source_timestamp_ms": 4000.0,
                "last_queued_track_epoch_frame_index": 101,
            }
        ]
    }

    assert useful_face_capture_epochs(status) == {("A", 7, 101)}


def test_useful_face_capture_keeps_retrospective_high_rate_as_background(tmp_path, monkeypatch):
    recorder = AutomaticRecorder(_policy(tmp_path, validation_audit_interval_seconds=0))
    recorder._last_health = RecorderHealthDecision(True, 15.0, ())
    saved = []
    sessions = []

    class Writer:
        error = None
        dropped_pairs = 0
        written_pairs = 0
        active = True

        def __init__(self, root, *, fps, **_kwargs):
            self.fps = fps
            self.session = root / str(len(sessions))
            sessions.append(self.session)

        def start(self, *, metadata, **_kwargs):
            self.session.mkdir()
            (self.session / "manifest.json").write_text(json.dumps({"metadata": metadata}))
            return self.session

        def submit(self, a, b, *, tracks, timeout=0.0):
            saved.append((a.frame_index, b.frame_index, self.fps, tracks["marker"]))
            self.written_pairs += 1
            return True

        def stop(self):
            self.active = False
            return self.session

    monkeypatch.setattr("pipeline.recording.recorder.DualPreviewRecorder", Writer)
    monkeypatch.setattr(recorder, "_track_metadata", lambda status: {"marker": status["marker"]})
    status = _status()
    status["streams"]["A"]["tracks"] = [
        {
            "track_id": 7,
            "face_capture": {
                "track_epoch_frame_index": 101,
                "source_frame_index": 120,
                "pad_status": "live",
                "quality": {"eligible": True},
            },
        }
    ]
    monkeypatch.setattr("pipeline.recording.recorder.read_status", lambda **_kwargs: status)
    pixels = np.zeros((24, 32, 3), dtype=np.uint8)
    trigger_at = RECORDING_LOOKBACK_SECONDS + 1.0
    trigger_index = int(round(trigger_at * 15))
    total_frames = int(round((trigger_at + FACE_EVIDENCE_POST_ROLL_SECONDS + 3.0) * 15)) + 1
    for index in range(total_frames):
        now = index / 15
        if index == trigger_index:
            recorder._poll_status(now)
            assert recorder.face_evidence_started_at == pytest.approx(1.0)
            assert recorder.face_evidence_until == pytest.approx(trigger_at + FACE_EVIDENCE_POST_ROLL_SECONDS)
        frames = [
            RecordingFrame(slot, index, index, int(now * 1e9), int(now * 1e9), pixels, {})
            for slot in ("A", "B")
        ]
        recorder._pending_pairs.append((now, *frames, {"marker": index}, False, 15.0))
        recorder._flush_pending(now)
    recorder._flush_pending(total_frames / 15, drain=True)

    evidence_end = trigger_at + FACE_EVIDENCE_POST_ROLL_SECONDS
    evidence = [row for row in saved if 1.0 <= row[0] / 15 < evidence_end]
    assert len(evidence) == int(round((evidence_end - 1.0) * 15))
    assert all(a == b == marker and fps == 15 for a, b, fps, marker in evidence)
    assert all(row[2] == 2 for row in saved if row[0] / 15 < 1.0)
    assert all(row[2] == 2 for row in saved if row[0] / 15 >= evidence_end)

    recorder._close_session()
    manifests = [load_json(path) for path in sessions]
    assert [row["metadata"]["retention_class"] for row in manifests] == [
        RETENTION_BACKGROUND,
        RETENTION_BACKGROUND,
        RETENTION_BACKGROUND,
    ]
    assert "sampling_reasons" not in manifests[0]["metadata"]
    assert manifests[1]["metadata"]["sampling_reasons"] == ["useful_face_capture"]
    assert "sampling_reasons" not in manifests[2]["metadata"]
    assert all(row["metadata"]["event_group_id"] is None for row in manifests)


def test_delayed_selection_preserves_the_first_side_before_paired_contact(tmp_path, monkeypatch):
    recorder = AutomaticRecorder(_policy(tmp_path, validation_audit_interval_seconds=0))
    recorder._last_health = RecorderHealthDecision(True, 15.0, ())
    saved = []
    sessions = []

    class Writer:
        error = None
        dropped_pairs = 0
        written_pairs = 0
        active = True

        def __init__(self, root, *, fps, **_kwargs):
            self.fps = fps
            self.session = root / str(len(sessions))
            sessions.append(self.session)

        def start(self, *, metadata, **_kwargs):
            self.session.mkdir()
            (self.session / "manifest.json").write_text(json.dumps({"metadata": metadata}))
            return self.session

        def submit(self, a, b, *, tracks, timeout=0.0):
            saved.append((a.frame_index, b.frame_index, self.fps, tracks["marker"]))
            self.written_pairs += 1
            return True

        def stop(self):
            self.active = False
            return self.session

    monkeypatch.setattr("pipeline.recording.recorder.DualPreviewRecorder", Writer)
    monkeypatch.setattr(recorder, "_track_metadata", lambda status: {"marker": status["marker"]})
    status = _status()
    trigger_at = RECORDING_LOOKBACK_SECONDS + 1.0
    trigger_index = int(round(trigger_at * 15))
    first_contact = trigger_at - 3.5
    status["published_at_monotonic_ns"] = int(trigger_at * 1_000_000_000)
    status["streams"]["A"]["last_bottom_contact_at_ns"] = int(first_contact * 1_000_000_000)
    status["streams"]["B"]["last_bottom_contact_at_ns"] = int((trigger_at - 0.1) * 1_000_000_000)
    monkeypatch.setattr("pipeline.recording.recorder.read_status", lambda **_kwargs: status)
    pixels = np.zeros((24, 32, 3), dtype=np.uint8)
    total_frames = int(round((trigger_at + 4.0) * 15)) + 1
    for index in range(total_frames):
        now = index / 15 + (0.01 if index % 2 == 0 else 0)
        if index == trigger_index:
            recorder._poll_status(now)
        frames = [RecordingFrame(slot, index, index, int(now * 1e9), int(now * 1e9), pixels, {}) for slot in ("A", "B")]
        recorder._pending_pairs.append((now, *frames, {"marker": index}, False, 15.0))
        recorder._flush_pending(now)
        if now < RECORDING_LOOKBACK_SECONDS:
            assert not saved
    monkeypatch.setattr("pipeline.recording.recorder.read_status", lambda **_kwargs: None)
    end_now = total_frames / 15 + 0.1
    recorder._poll_status(end_now)
    recorder._flush_pending(end_now)
    assert recorder.mode == "suspended"
    assert recorder._buffer_dropped_pairs == 0
    approach = [row for row in saved if 1.1 <= row[0] / 15 < first_contact]
    assert len(approach) > 0
    assert all(a == b == marker and fps == 15 for a, b, fps, marker in approach)
    lead_up = [row for row in saved if first_contact <= row[0] / 15 < trigger_at]
    assert len(lead_up) > 0
    assert all(a == b == marker and fps == 15 for a, b, fps, marker in lead_up)
    background = [row for row in saved if row[0] / 15 < 1]
    assert len(background) == 2
    assert all(row[2] == 2 for row in background)
    assert len({row[0] for row in saved}) == len(saved)
    assert not recorder._pending_pairs
    recorder._close_session()
    assert len(sessions) == 2
    assert all((path / RECORDING_COMPLETE_MARKER).exists() for path in sessions)
    assert load_json(sessions[0])["metadata"]["retention_class"] == RETENTION_CONTEXT
    assert load_json(sessions[1])["metadata"]["retention_class"] == RETENTION_EVENT
    assert load_json(sessions[1])["metadata"]["trigger_reasons"] == ["paired_bottom_contact"]


def test_capture_buffer_is_bounded_and_health_suspension_releases_it(tmp_path, monkeypatch):
    recorder = AutomaticRecorder(_policy(tmp_path, validation_audit_interval_seconds=0))
    recorder._last_health = RecorderHealthDecision(True, 15.0, ())
    monkeypatch.setattr("pipeline.recording.recorder.request_recording_pair", lambda _path: 100)

    class Reader:
        item = None

        def read(self, **_kwargs):
            return self.item

    recorder.readers = {slot: Reader() for slot in ("A", "B")}
    for index in range(recorder._buffer_limit + 25):
        for slot, reader in recorder.readers.items():
            reader.item = RecordingFrame(slot, index, index, index, time.monotonic_ns(),
                np.zeros((24, 32, 3), dtype=np.uint8), {"request_token": 100})
        recorder._sample_if_due(index / 15)
    assert len(recorder._pending_pairs) <= recorder._buffer_limit
    assert recorder._buffer_dropped_pairs > 0
    recorder._source_request_token = 999
    recorder._last_health = RecorderHealthDecision(False, 0, ("memory_critical",))
    recorder._flush_pending(10.0)
    assert not recorder._pending_pairs
    assert not recorder.latest_previews
    assert recorder._source_request_token is None
    assert recorder.mode == "suspended"


def test_engine_run_change_does_not_reschedule_independent_validation_audit(tmp_path, monkeypatch):
    recorder = AutomaticRecorder(
        _policy(tmp_path / "recordings"),
        ipc_dir=tmp_path / "ipc",
        status_path=tmp_path / "status.json",
    )
    recorder.engine_run_id = "run-a"
    recorder.next_validation_audit_at = 90.0
    recorder.validation_audit_until = 20.0
    status = _status()
    status["engine_run_id"] = "run-b"
    monkeypatch.setattr(
        "pipeline.recording.recorder.read_status",
        lambda **_kwargs: status,
    )

    recorder._poll_status(10.0)

    assert recorder.engine_run_id == "run-b"
    assert recorder.next_validation_audit_at == 90.0
    assert recorder.validation_audit_until == 20.0


def test_activity_requires_both_cameras_not_pose_or_one_contact():
    far = _status()
    far["streams"]["A"]["tracks"] = [
        {"track_id": 1, "pose_keypoints": [[1.0, 1.0, 0.9]]}
    ]
    assert activity_from_status(far) == (False, ())

    outside_walk_by = _status()
    outside_walk_by["streams"]["B"]["tracks"] = [
        {"track_id": 2, "pose_keypoints": [[1.0, 1.0, 0.9]]}
    ]
    assert activity_from_status(outside_walk_by) == (False, ())

    outside_near_door = _status()
    outside_near_door["streams"]["B"]["last_bottom_contact_at_ns"] = 10_000_000_000
    assert activity_from_status(outside_near_door) == (False, ())
    inside_near_door = _status(tracks=True)
    inside_near_door["streams"]["B"]["last_bottom_contact_at_ns"] = 0
    assert activity_from_status(inside_near_door) == (False, ())


_PAIR_NS = int(PASSAGE_CONTACT_PAIR_SECONDS * 1_000_000_000)


@pytest.mark.parametrize("inside,outside,published,active", [
    (10_000_000_000 - _PAIR_NS, 10_000_000_000, 10_100_000_000, True),
    (10_000_000_000, 10_000_000_000 - _PAIR_NS, 10_100_000_000, True),
    (10_000_000_000 - _PAIR_NS - 1, 10_000_000_000, 10_100_000_000, False),
    (10_000_000_000, 10_000_000_000, 10_000_000_000 + _PAIR_NS + 1, False),
    (10_000_000_000, 10_000_000_000, 9_000_000_000, False),
])
def test_contact_pairing_uses_source_time_and_expires(inside, outside, published, active):
    status = _status()
    status["streams"]["A"]["last_bottom_contact_at_ns"] = inside
    status["streams"]["B"]["last_bottom_contact_at_ns"] = outside
    status["published_at_monotonic_ns"] = published
    assert activity_from_status(status) == (
        (True, ("paired_bottom_contact",)) if active else (False, ())
    )


def test_bottom_contact_has_no_height_or_horizontal_position_gate():
    assert not touches_bottom((700, 100, 900, 500), 1080)
    assert touches_bottom((0, 1000, 100, 1070), 1080)
    assert touches_bottom((1800, 1000, 1920, 1070), 1080)


def test_health_gate_degrades_before_it_suspends(tmp_path):
    gate = RecorderHealthGate(_policy(tmp_path))
    warning = gate.evaluate(_status(memory="warning"), now=10.0)
    assert warning.allowed
    assert warning.max_fps == 5.0
    assert warning.reasons == ("memory_warning",)

    gate.evaluate(_status(ring=0), now=11.0)
    backpressure = gate.evaluate(_status(ring=1), now=12.0)
    assert not backpressure.allowed
    assert backpressure.reasons == ("camera_ring_backpressure",)

    cooldown = gate.evaluate(_status(ring=1), now=14.0)
    assert not cooldown.allowed
    assert cooldown.reasons == ("health_cooldown",)
    recovered = gate.evaluate(_status(ring=1), now=18.0)
    assert recovered.allowed


def test_health_gate_does_not_hide_evidence_for_engine_throughput_dips(tmp_path):
    gate = RecorderHealthGate(_policy(tmp_path))
    for now in range(1, 8):
        decision = gate.evaluate(_status(rate=20.0), now=float(now))
        assert decision.allowed
        assert decision.max_fps == 15.0
        assert decision.reasons == ()


@pytest.mark.parametrize("unavailable", [False, True])
def test_storage_pressure_uses_current_disk_and_recovers_without_waiting_for_cleanup(tmp_path, monkeypatch, unavailable):
    recorder = AutomaticRecorder(
        _policy(tmp_path / "recordings", recording_reserve_bytes=100, recording_working_bytes=200),
        ipc_dir=tmp_path / "ipc",
        status_path=tmp_path / "status.json",
    )
    status = _status()
    status["engine_run_id"] = "run-a"
    recorder._last_retention = {"storage_pressure": False, "disk_free_bytes": 1000}
    free = 50

    class Disk:
        total = 2000

        @property
        def free(self):
            if unavailable:
                raise OSError("disk unavailable")
            return free

    monkeypatch.setattr("pipeline.recording.recorder.shutil.disk_usage", lambda _path: Disk())
    monkeypatch.setattr(
        "pipeline.recording.recorder.read_status",
        lambda **_kwargs: status,
    )

    recorder._poll_status(10.0)
    recorder._service_mode(10.0)

    assert recorder._last_health.allowed is False
    assert recorder._last_health.reasons == ("storage_unavailable" if unavailable else "storage_pressure",)
    assert recorder.mode == "suspended"
    assert recorder.current_session is None
    assert recorder._retention_wake.is_set() == (not unavailable)
    recorder._retention_wake.clear()
    recorder._poll_status(10.25)
    assert not recorder._retention_wake.is_set()
    recorder._last_retention = {"storage_pressure": True, "disk_free_bytes": 50}
    free, unavailable = 200, False
    recorder._poll_status(10.5)
    assert recorder._last_health.allowed
    recorder._publish_state(force=True)
    assert json.loads((tmp_path / "status.json").read_text())["retention"]["disk_free_bytes"] == 200
    recorder._retention_wake.clear()
    free = 150
    recorder._poll_status(10.75)
    assert recorder._last_health.allowed
    assert recorder._retention_wake.is_set()


def test_track_metadata_comes_from_the_exact_recording_frame(tmp_path):
    recorder = AutomaticRecorder(
        _policy(tmp_path / "recordings"),
        ipc_dir=tmp_path / "ipc",
        status_path=tmp_path / "status.json",
    )
    recorder.latest_previews = {
        slot: RecordingFrame(
            slot_id=slot,
            sequence=2,
            frame_index=123,
            captured_at_ns=1_000,
            published_at_ns=1_001,
            frame=np.zeros((24, 32, 3), dtype=np.uint8),
            metadata={
                "source_frame_size": [1920, 1080],
                "tracks": [] if slot == "A" else [{
                    "track_id": 8,
                    "face_blur_score": 123.0,
                    "decision_reason": "Need 1 more strong sample(s)",
                    "candidate_margin": 0.12,
                    "face_bbox": [100, 200, 220, 340],
                    "face_age_frames": 3,
                    "face_checks": 2,
                    "face_rejection_reason": "Pose face keypoints below confidence",
                    "face_work_status": "waiting_pad",
                    "pad_frame_index": 32,
                    "face_quality_metrics": {"inter_eye_distance_px": 24.5},
                    "face_capture": {"source_frame_index": 115, "status": "quality",
                                     "quality": {"eligible": False, "defects": ["Small native face"]}},
                    "second_candidate_score": 0.48,
                    "match_frame_index": 115,
                    "pad_live_score": 0.92,
                    "embedding": [0.1, 0.2],
                }],
                "recording_available": slot != "A",
                "recording_unavailable_reason": "low_light" if slot == "A" else None,
                "detector_signal": {
                    "enabled": slot == "A",
                    "usable": slot != "A",
                    "luma": 8.5 if slot == "A" else None,
                },
            },
        )
        for slot in ("A", "B")
    }
    status = _status(
        event={
            "event_id": "passage-now",
            "status": "confirmed",
            "direction": "entry",
            "timestamp_ms": 1234.0,
            "source": {"slot_id": "A", "camera_role": "inside", "bbox": [1, 2, 3, 4]},
            "settlement": {"debug": "not-recorded"},
        }
    )
    status["streams"]["A"]["frame_index"] = 3
    status["streams"]["B"]["frame_index"] = 4

    payload = recorder._track_metadata(status)

    assert payload["A"]["matched"] is True
    assert payload["B"]["matched"] is True
    assert payload["A"]["frame_index"] == 123
    assert payload["A"]["tracks"] == []
    assert payload["A"]["recording_available"] is False
    assert payload["A"]["recording_unavailable_reason"] == "low_light"
    assert payload["A"]["detector_signal"]["luma"] == 8.5
    assert payload["B"]["recording_available"] is True
    assert payload["B"]["tracks"][0]["track_id"] == 8
    assert payload["B"]["tracks"][0]["decision_reason"] == "Need 1 more strong sample(s)"
    assert payload["B"]["tracks"][0]["candidate_margin"] == 0.12
    assert payload["B"]["tracks"][0]["face_bbox"] == [100, 200, 220, 340]
    assert payload["B"]["tracks"][0]["face_age_frames"] == 3
    assert payload["B"]["tracks"][0]["face_checks"] == 2
    assert payload["B"]["tracks"][0]["face_rejection_reason"] == "Pose face keypoints below confidence"
    assert payload["B"]["tracks"][0]["face_work_status"] == "waiting_pad"
    assert payload["B"]["tracks"][0]["pad_frame_index"] == 32
    assert payload["B"]["tracks"][0]["face_blur_score"] == 123.0
    assert payload["B"]["tracks"][0]["face_quality_metrics"]["inter_eye_distance_px"] == 24.5
    assert payload["B"]["tracks"][0]["face_capture"] == {
        "source_frame_index": 115, "status": "quality",
        "quality": {"eligible": False, "defects": ["Small native face"]},
    }
    assert payload["B"]["tracks"][0]["second_candidate_score"] == 0.48
    assert payload["B"]["tracks"][0]["match_frame_index"] == 115
    assert payload["B"]["tracks"][0]["pad_live_score"] == 0.92
    assert "embedding" not in payload["B"]["tracks"][0]
    assert payload["passage"] == {
        "events": [
            {
                "event_id": "passage-now",
                "direction": "entry",
                "status": "confirmed",
                "timestamp_ms": 1234.0,
                "source": {"slot_id": "A", "camera_role": "inside"},
            }
        ],
    }


def test_event_metadata_contains_only_current_trigger_state(tmp_path):
    recorder = AutomaticRecorder(
        _policy(tmp_path / "recordings"),
        ipc_dir=tmp_path / "ipc",
        status_path=tmp_path / "status.json",
    )
    recorder.event_reasons.add("paired_bottom_contact")
    recorder._event_group_id = "group-a"

    metadata = recorder._event_link_metadata(RETENTION_EVENT)

    assert metadata == {
        "retention_class": RETENTION_EVENT,
        "trigger_reasons": ["paired_bottom_contact"],
        "event_group_id": "group-a",
    }


def test_late_status_keeps_live_same_run_lookback_without_replaying_triggers(tmp_path, monkeypatch):
    recorder = AutomaticRecorder(_policy(tmp_path, validation_audit_interval_seconds=0))
    status = {**_status(), "engine_run_id": "run-a", "age_seconds": 0.1}

    def read(**kwargs):
        assert kwargs["max_age_seconds"] == 5.0
        return status if status["age_seconds"] <= kwargs["max_age_seconds"] else None

    monkeypatch.setattr("pipeline.recording.recorder.read_status", read)
    recorder._poll_status(10.0)
    now = time.monotonic_ns()
    frames = [
        RecordingFrame(slot, 1, 1, now, now, np.zeros((24, 32, 3), dtype=np.uint8),
                       {"engine_run_id": "run-a", "dispatch_id": "run-a:1"})
        for slot in ("A", "B")
    ]
    recorder._pending_pairs.append((12.5, *frames, status, False, 15.0))
    status = {**_status(tracks=True), "engine_run_id": "run-a", "age_seconds": 2.61}
    recorder._poll_status(12.61)
    assert recorder._last_health == RecorderHealthDecision(True, 15.0, ("engine_status_delayed",))
    assert not recorder.event_until
    stream = recorder.latest_status["streams"]["A"]
    assert stream["camera"]["role"] == "inside_cam"
    assert not {"detector_signal", "tracks", "last_bottom_contact_at_ns"}.intersection(stream)
    assert "events" not in recorder.latest_status["passage"]
    assert len(recorder._pending_pairs) == 1

    status["age_seconds"] = 0.1
    recorder._poll_status(12.7)
    assert recorder.event_started_at < 12.5 < recorder.event_until
    assert len(recorder._pending_pairs) == 1
    assert not recorder._last_health.reasons


@pytest.mark.parametrize("condition,reason", [
    ("missing", "engine_status_unavailable"),
    ("expired", "engine_status_unavailable"),
    ("old_pair", "engine_status_unavailable"),
    ("other_run", "engine_status_unavailable"),
    ("other_dispatch", "engine_status_unavailable"),
    ("unavailable", "engine_status_unavailable"),
    ("stopped", "engine_not_running"),
    ("critical", "memory_critical"),
])
def test_late_status_still_fails_closed(tmp_path, monkeypatch, condition, reason):
    recorder = AutomaticRecorder(_policy(tmp_path, validation_audit_interval_seconds=0))
    recorder.engine_run_id = "run-a"
    recorder._last_health = RecorderHealthDecision(True, 15.0, ())
    status = {
        **_status(memory="critical" if condition == "critical" else "healthy"),
        "engine_run_id": "run-b" if condition == "other_run" else "run-a",
        "state": "stopped" if condition == "stopped" else "running",
        "age_seconds": 5.1 if condition == "expired" else 2.6,
    }
    monkeypatch.setattr("pipeline.recording.recorder.read_status",
                        lambda **kw: status if status["age_seconds"] <= kw["max_age_seconds"] else None)
    monkeypatch.setattr(recorder, "_flush_pending", lambda *args, **kwargs: None)
    now = time.monotonic_ns()
    frames = [
        RecordingFrame(slot, 1, 1, now, now, np.zeros((24, 32, 3), dtype=np.uint8), {
            "engine_run_id": "run-a",
            "dispatch_id": slot if condition == "other_dispatch" else "run-a:1",
            "recording_available": condition != "unavailable" or slot == "A",
        })
        for slot in ("A", "B")
    ]
    if condition != "missing":
        recorder._pending_pairs.append((10 if condition == "old_pair" else 12.5, *frames, status, False, 15.0))
    recorder._poll_status(12.6)
    assert not recorder._last_health.allowed
    assert recorder._last_health.reasons == (reason,)


@pytest.mark.parametrize("old_token", [None, 99])
def test_recorder_waits_for_requested_pair_and_shared_engine_dispatch(tmp_path, monkeypatch, old_token):
    monkeypatch.setattr("pipeline.recording.recorder.request_recording_pair", lambda _path: 100)
    recorder = AutomaticRecorder(
        _policy(tmp_path / "recordings"),
        ipc_dir=tmp_path / "ipc",
        status_path=tmp_path / "status.json",
    )

    def frame(slot: str, sequence: int, dispatch_id: str) -> RecordingFrame:
        return RecordingFrame(
            slot_id=slot,
            sequence=sequence,
            frame_index=sequence,
            captured_at_ns=1_000,
            published_at_ns=time.monotonic_ns(),
            frame=np.zeros((24, 32, 3), dtype=np.uint8),
            metadata={
                "engine_run_id": "run-a",
                "request_token": 100,
                "dispatch_id": dispatch_id,
                "source_frame_size": [32, 24],
                "tracks": [],
            },
        )

    class Reader:
        def __init__(self, item: RecordingFrame) -> None:
            self.item = item

        def read(self, *, after_sequence=None):
            return None if after_sequence == self.item.sequence else self.item

    class Writer:
        error = None
        dropped_pairs = 0
        written_pairs = 0

        def submit(self, *_args, **_kwargs):
            self.written_pairs += 1
            return True

    writer = Writer()
    reader_a = Reader(frame("A", 2, "run-a:10"))
    reader_b = Reader(frame("B", 4, "run-a:9"))
    recorder.readers = {"A": reader_a, "B": reader_b}
    recorder.recorder = writer  # type: ignore[assignment]
    recorder._effective_fps = 15.0
    recorder._last_health = RecorderHealthDecision(True, 15.0, ())

    reader_a.item.metadata.pop("request_token")
    if old_token is not None:
        reader_a.item.metadata["request_token"] = old_token
    recorder._sample_if_due(0.99)
    assert writer.written_pairs == 0
    assert recorder.next_sample_at == 0.0
    reader_a.item.metadata["request_token"] = 100
    recorder._sample_if_due(1.0)
    assert writer.written_pairs == 0
    assert recorder.sequences == {"A": None, "B": None}

    reader_b.item = frame("B", 6, "run-a:10")
    recorder._sample_if_due(1.01)
    assert writer.written_pairs == 0  # encoding waits for the retrospective decision
    assert len(recorder._pending_pairs) == 1
    assert recorder.sequences == {"A": 2, "B": 6}
    reader_a.item = frame("A", 3, "run-a:11")
    reader_b.item = frame("B", 7, "run-a:11")
    reader_a.item = replace(reader_a.item, published_at_ns=time.monotonic_ns() - 2_000_000_000)
    reader_b.item = replace(reader_b.item, published_at_ns=time.monotonic_ns() - 2_000_000_000)
    recorder._sample_if_due(2.0)
    assert recorder._source_request_token is None
    assert len(recorder._pending_pairs) == 1
    reader_a.item = replace(reader_a.item, published_at_ns=time.monotonic_ns())
    reader_b.item = replace(reader_b.item, published_at_ns=time.monotonic_ns())
    recorder._sample_if_due(2.01)
    assert len(recorder._pending_pairs) == 2


def test_retention_overwrites_oldest_completed_recording_to_restore_reserve(tmp_path, monkeypatch):
    old_background = _session(
        tmp_path,
        "old-background",
        RETENTION_BACKGROUND,
        "2026-01-01T00:00:00+00:00",
        8_000,
    )
    new_background = _session(
        tmp_path,
        "new-background",
        RETENTION_BACKGROUND,
        "2026-01-02T00:00:00+00:00",
        8_000,
    )
    context = _session(
        tmp_path,
        "context",
        RETENTION_CONTEXT,
        "2026-01-03T00:00:00+00:00",
        8_000,
    )
    event = _session(
        tmp_path,
        "event",
        RETENTION_EVENT,
        "2026-01-04T00:00:00+00:00",
        8_000,
    )
    retention = RecordingRetention(_policy(tmp_path, recording_reserve_bytes=1))

    class Disk:
        total = 100_000

        @property
        def free(self):
            return 0 if old_background.exists() else 10_000

    monkeypatch.setattr("pipeline.recording.recorder.shutil.disk_usage", lambda _path: Disk())
    result = retention.enforce()

    assert not old_background.exists()
    assert new_background.exists()
    assert context.exists()
    assert event.exists()
    assert "old-background" in result["deleted"]


def test_retention_keeps_continuous_background_without_storage_pressure(tmp_path, monkeypatch):
    oldest = _session(
        tmp_path,
        "pre-roll-oldest",
        RETENTION_BACKGROUND,
        "2026-01-01T00:00:00+00:00",
        8_000,
    )
    middle = _session(
        tmp_path,
        "pre-roll-middle",
        RETENTION_BACKGROUND,
        "2026-01-02T00:00:00+00:00",
        8_000,
    )
    newest = _session(
        tmp_path,
        "pre-roll-newest",
        RETENTION_BACKGROUND,
        "2026-01-03T00:00:00+00:00",
        8_000,
    )
    retention = RecordingRetention(
        _policy(
            tmp_path,
            recording_reserve_bytes=0,
            pre_roll_chunks=2,
        )
    )

    class Disk:
        total = 100_000
        free = 50_000

    monkeypatch.setattr("pipeline.recording.recorder.shutil.disk_usage", lambda _path: Disk())
    result = retention.enforce()

    assert oldest.exists()
    assert middle.exists()
    assert newest.exists()
    assert result["deleted"] == []
    assert result["counts"][RETENTION_BACKGROUND] == 3
    assert result["background_count"] == 3
    assert result["background_bytes"] == result["bytes"][RETENTION_BACKGROUND]
    assert result["validation_audit_count"] == 0
    assert result["validation_audit_bytes"] == 0
    assert result["pre_roll_chunks"] == 2
    assert result["pre_roll_chunk_seconds"] == 60.0


def test_retention_publishes_union_coverage_by_campus_day(tmp_path, monkeypatch):
    first = _session(
        tmp_path,
        "20260101_000000_first",
        RETENTION_BACKGROUND,
        "2026-01-01T00:00:00+07:00",
        8_000,
    )
    second = _session(
        tmp_path,
        "20260101_003000_second",
        RETENTION_BACKGROUND,
        "2026-01-01T00:30:00+07:00",
        8_000,
    )
    for session in (first, second):
        manifest_path = session / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["duration_seconds"] = 3600.0
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    class Disk:
        total = 100_000
        free = 50_000

    monkeypatch.setattr("pipeline.recording.recorder.shutil.disk_usage", lambda _path: Disk())
    result = RecordingRetention(
        _policy(tmp_path, recording_reserve_bytes=0)
    ).enforce()

    assert result["day_summaries"] == [
        {"date": "2026-01-01", "coverage_seconds": 5400.0}
    ]


@pytest.mark.parametrize("working_bytes", [0, 200, None])
def test_retention_refills_working_room_with_background_before_event_evidence(tmp_path, monkeypatch, working_bytes):
    old_event = _session(
        tmp_path,
        "old-event",
        RETENTION_EVENT,
        "2026-01-01T00:00:00+00:00",
        8_000,
    )
    newer_background = _session(
        tmp_path,
        "newer-background",
        RETENTION_BACKGROUND,
        "2026-01-02T00:00:00+00:00",
        8_000,
    )
    retention = RecordingRetention(_policy(tmp_path, recording_reserve_bytes=100, recording_working_bytes=working_bytes or 0))

    class Disk:
        total = 100_000

        @property
        def free(self):
            if working_bytes is None:
                raise OSError("disk unavailable")
            return (150 if working_bytes else 0) if newer_background.exists() else 400

    monkeypatch.setattr("pipeline.recording.recorder.shutil.disk_usage", lambda _path: Disk())
    if working_bytes is None:
        with pytest.raises(OSError, match="disk unavailable"):
            retention.enforce()
        assert newer_background.exists() and old_event.exists()
        return
    result = retention.enforce()

    assert not newer_background.exists()
    assert old_event.exists()
    assert result["deleted"] == ["newer-background"]


def test_retention_keeps_passage_evidence_after_ordinary_event(tmp_path, monkeypatch):
    passage = _session(
        tmp_path,
        "passage-event",
        RETENTION_EVENT,
        "2026-01-01T00:00:00+00:00",
        8_000,
        event_group_id="passage-group",
        passage_events=[{"event_id": "passage:1", "status": "confirmed"}],
    )
    ordinary = _session(
        tmp_path,
        "ordinary-event",
        RETENTION_EVENT,
        "2026-01-02T00:00:00+00:00",
        8_000,
    )
    retention = RecordingRetention(_policy(tmp_path, recording_reserve_bytes=1))

    class Disk:
        total = 100_000

        @property
        def free(self):
            return 0 if ordinary.exists() else 10_000

    monkeypatch.setattr("pipeline.recording.recorder.shutil.disk_usage", lambda _path: Disk())
    result = retention.enforce()

    assert passage.exists()
    assert not ordinary.exists()
    assert result["deleted"] == ["ordinary-event"]
    assert result["passage_evidence_count"] == 1


def test_retention_preserves_recognized_event_context_and_recent_background(tmp_path, monkeypatch):
    old = _session(tmp_path, "old", RETENTION_BACKGROUND, "2026-09-01T00:00:00+00:00", 8000)
    recent = _session(tmp_path, "recent", RETENTION_BACKGROUND, "2026-09-08T23:00:00+00:00", 8000)
    ordinary = _session(tmp_path, "ordinary", RETENTION_CONTEXT, "2026-09-01T01:00:00+00:00", 8000)
    known = _session(tmp_path, "known", RETENTION_EVENT, "2026-09-01T00:00:00+00:00", 8000, event_group_id="known-group")
    context = _session(tmp_path, "context", RETENTION_CONTEXT, "2026-09-01T00:00:00+00:00", 8000, event_group_id="known-group")
    manifest_path = known / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["review_summary"] = {"known_presence": [{"camera": "A"}]}
    manifest_path.write_text(json.dumps(manifest))

    class Disk:
        total = 100000

        @property
        def free(self):
            return 0 if ordinary.exists() else 10000

    monkeypatch.setattr("pipeline.recording.recorder.shutil.disk_usage", lambda _path: Disk())
    result = RecordingRetention(_policy(tmp_path, recording_reserve_bytes=1)).enforce(
        now=datetime(2026, 9, 9, tzinfo=timezone.utc),
    )
    assert result["deleted"] == ["old", "ordinary"]
    assert not old.exists()
    assert recent.exists() and known.exists() and context.exists()


def test_retention_preserves_recent_continuous_review_during_working_room_cleanup(
    tmp_path,
    monkeypatch,
):
    old_event = _session(
        tmp_path,
        "old-event",
        RETENTION_EVENT,
        "2026-09-01T00:00:00+00:00",
        8_000,
    )
    recent_background = _session(
        tmp_path,
        "recent-background",
        RETENTION_BACKGROUND,
        "2026-09-08T23:00:00+00:00",
        8_000,
    )
    recent_event = _session(
        tmp_path,
        "recent-event",
        RETENTION_EVENT,
        "2026-09-08T23:30:00+00:00",
        8_000,
    )
    retention = RecordingRetention(
        _policy(
            tmp_path,
            recording_reserve_bytes=100,
            recording_working_bytes=200,
            continuous_review_seconds=48 * 3600,
        )
    )

    class Disk:
        total = 100_000

        @property
        def free(self):
            return 150 if old_event.exists() else 400

    monkeypatch.setattr("pipeline.recording.recorder.shutil.disk_usage", lambda _path: Disk())
    result = retention.enforce(now=datetime(2026, 9, 9, tzinfo=timezone.utc))

    assert not old_event.exists()
    assert recent_background.exists()
    assert recent_event.exists()
    assert result["deleted"] == ["old-event"]
    assert result["continuous_review_seconds"] == 48 * 3600


def test_low_disk_emergency_can_delete_recent_continuous_review(tmp_path, monkeypatch):
    recent = _session(
        tmp_path,
        "recent",
        RETENTION_BACKGROUND,
        "2026-09-08T23:00:00+00:00",
        8_000,
    )
    retention = RecordingRetention(
        _policy(
            tmp_path,
            recording_reserve_bytes=100,
            recording_working_bytes=200,
            continuous_review_seconds=48 * 3600,
        )
    )

    class Disk:
        total = 100_000

        @property
        def free(self):
            return 0 if recent.exists() else 500

    monkeypatch.setattr("pipeline.recording.recorder.shutil.disk_usage", lambda _path: Disk())
    result = retention.enforce(now=datetime(2026, 9, 9, tzinfo=timezone.utc))

    assert not recent.exists()
    assert result["deleted"] == ["recent"]
    assert result["storage_pressure"] is False


def test_retention_keeps_passage_group_context_with_its_event(tmp_path, monkeypatch):
    context = _session(
        tmp_path,
        "passage-context",
        RETENTION_CONTEXT,
        "2026-01-01T00:00:00+00:00",
        8_000,
        event_group_id="passage-group",
    )
    passage = _session(
        tmp_path,
        "passage-event",
        RETENTION_EVENT,
        "2026-01-01T00:01:00+00:00",
        8_000,
        event_group_id="passage-group",
        passage_events=[{"event_id": "passage:1", "status": "confirmed"}],
    )
    ordinary = _session(
        tmp_path,
        "ordinary-event",
        RETENTION_EVENT,
        "2026-01-02T00:00:00+00:00",
        8_000,
    )
    retention = RecordingRetention(_policy(tmp_path, recording_reserve_bytes=1))

    class Disk:
        total = 100_000

        @property
        def free(self):
            return 0 if ordinary.exists() else 10_000

    monkeypatch.setattr("pipeline.recording.recorder.shutil.disk_usage", lambda _path: Disk())
    result = retention.enforce()

    assert context.exists()
    assert passage.exists()
    assert not ordinary.exists()
    assert result["deleted"] == ["ordinary-event"]
    assert result["passage_evidence_count"] == 2


@pytest.mark.parametrize("working_bytes", [0, 20_000])
def test_retention_keeps_recent_validation_audit_when_only_working_room_is_low(tmp_path, monkeypatch, working_bytes):
    audit = _session(
        tmp_path,
        "audit",
        RETENTION_BACKGROUND,
        "2026-09-08T23:00:00+00:00",
        8_000,
        validation_audit=True,
    )
    ordinary = _session(
        tmp_path,
        "ordinary",
        RETENTION_BACKGROUND,
        "2026-09-08T23:30:00+00:00",
        8_000,
    )
    retention = RecordingRetention(
        _policy(
            tmp_path,
            recording_reserve_bytes=1,
            recording_working_bytes=working_bytes,
            validation_audit_min_retention_seconds=7 * 24 * 60 * 60,
        )
    )

    class Disk:
        total = 100_000

        @property
        def free(self):
            return 0 if ordinary.exists() else 10_000

    monkeypatch.setattr("pipeline.recording.recorder.shutil.disk_usage", lambda _path: Disk())

    result = retention.enforce(now=datetime(2026, 9, 9, 0, 0, tzinfo=timezone.utc))

    assert audit.exists()
    assert result["validation_audit_count"] == 1
    assert result["validation_audit_bytes"] == result["bytes"][RETENTION_BACKGROUND]
    assert not ordinary.exists()
    assert result["deleted"] == ["ordinary"]


def test_retention_allows_old_validation_audit_to_be_overwritten(tmp_path, monkeypatch):
    audit = _session(
        tmp_path,
        "old-audit",
        RETENTION_BACKGROUND,
        "2026-09-01T00:00:00+00:00",
        8_000,
        validation_audit=True,
    )
    retention = RecordingRetention(
        _policy(
            tmp_path,
            recording_reserve_bytes=1,
            validation_audit_min_retention_seconds=7 * 24 * 60 * 60,
        )
    )

    class Disk:
        total = 100_000

        @property
        def free(self):
            return 0 if audit.exists() else 10_000

    monkeypatch.setattr("pipeline.recording.recorder.shutil.disk_usage", lambda _path: Disk())

    retention.enforce(now=datetime(2026, 9, 9, 0, 0, tzinfo=timezone.utc))

    assert not audit.exists()


def test_retention_overwrites_old_event_when_disk_reserve_is_low(tmp_path, monkeypatch):
    event = _session(
        tmp_path,
        "event-evidence",
        RETENTION_EVENT,
        "2026-01-01T00:00:00+00:00",
        8_000,
    )
    retention = RecordingRetention(
        _policy(
            tmp_path,
            recording_reserve_bytes=1,
        )
    )

    class Disk:
        total = 100_000

        @property
        def free(self):
            return 0 if event.exists() else 10_000

    monkeypatch.setattr("pipeline.recording.recorder.shutil.disk_usage", lambda _path: Disk())
    result = retention.enforce(now=datetime(2026, 9, 9, 0, 0, tzinfo=timezone.utc))

    assert not event.exists()
    assert result["storage_pressure"] is False
    assert result["deleted"] == ["event-evidence"]


def test_low_disk_emergency_can_delete_young_validation_audit(tmp_path, monkeypatch):
    audit = _session(
        tmp_path,
        "audit",
        RETENTION_BACKGROUND,
        "2026-09-08T23:00:00+00:00",
        8_000,
        validation_audit=True,
    )
    retention = RecordingRetention(
        _policy(
            tmp_path,
            recording_reserve_bytes=1,
            validation_audit_min_retention_seconds=7 * 24 * 60 * 60,
        )
    )

    class Disk:
        total = 100_000


        @property
        def free(self):
            return 0 if audit.exists() else 10_000

    monkeypatch.setattr("pipeline.recording.recorder.shutil.disk_usage", lambda _path: Disk())
    retention.enforce(now=datetime(2026, 9, 9, 0, 0, tzinfo=timezone.utc))

    assert not audit.exists()


@pytest.mark.parametrize("protection", [
    "active", "explicit", "lease", "findings", "retractions", "reviewed_intervals",
    "deferred_intervals", "resolved_deferred_intervals", "truth", "unreadable",
])
def test_retention_preserves_protected_source_pixels(tmp_path, monkeypatch, protection):
    session = _session(tmp_path / "archive", "protected", RETENTION_BACKGROUND,
                       "2026-01-01T00:00:00+00:00", 20_000,
                       state="recording" if protection == "active" else "complete")
    review_root = tmp_path / "reviews"
    monkeypatch.setattr("pipeline.passage.review.DEFAULT_REVIEW_ROOT", review_root)
    saved = review_root / session.name
    if protection == "lease":
        (session / REVIEW_LEASE_MARKER).write_text(json.dumps({
            "expires_at_unix": datetime(2026, 9, 9, 1, tzinfo=timezone.utc).timestamp(),
        }))
    elif protection not in ("active", "explicit"):
        saved.mkdir(parents=True)
        if protection == "truth":
            (saved / "frozen_truth.json").write_text("{}")
        else:
            (saved / "review.json").write_text(
                "broken" if protection == "unreadable" else json.dumps({protection: [{"note": "saved evidence"}]}))
    class Disk:
        free = 0
        total = 100_000
    monkeypatch.setattr("pipeline.recording.recorder.shutil.disk_usage", lambda _path: Disk())
    retention = RecordingRetention(_policy(tmp_path / "archive", recording_reserve_bytes=1))
    retention.enforce(now=datetime(2026, 9, 9, tzinfo=timezone.utc),
                      protected_paths=(session,) if protection == "explicit" else ())
    assert session.exists()


def test_empty_review_draft_does_not_pin_source_pixels(tmp_path, monkeypatch):
    session = _session(tmp_path / "archive", "draft", RETENTION_BACKGROUND,
                       "2026-01-01T00:00:00+00:00", 20_000)
    review_root = tmp_path / "reviews"
    monkeypatch.setattr("pipeline.passage.review.DEFAULT_REVIEW_ROOT", review_root)
    saved = review_root / session.name
    saved.mkdir(parents=True)
    (saved / "review.json").write_text(json.dumps({"findings": [], "reviewed_intervals": []}))
    class Disk:
        free = 0
        total = 100_000
    monkeypatch.setattr("pipeline.recording.recorder.shutil.disk_usage", lambda _path: Disk())
    RecordingRetention(_policy(tmp_path / "archive", recording_reserve_bytes=1)).enforce()
    assert not session.exists()


def test_retention_expires_stale_review_lease_marker(tmp_path, monkeypatch):
    session = _session(
        tmp_path,
        "expired-review-protection",
        RETENTION_BACKGROUND,
        "2026-01-01T00:00:00+00:00",
        20_000,
    )
    (session / REVIEW_LEASE_MARKER).write_text(json.dumps({
        "schema_version": 1,
        "session_id": session.name,
        "owner": "review-agent",
        "expires_at_unix": datetime(2026, 9, 8, 23, 0, tzinfo=timezone.utc).timestamp(),
    }), encoding="utf-8")
    retention = RecordingRetention(
        _policy(tmp_path, recording_reserve_bytes=1)
    )

    class Disk:
        free = 0
        total = 100_000

    monkeypatch.setattr("pipeline.recording.recorder.shutil.disk_usage", lambda _path: Disk())
    retention.enforce(now=datetime(2026, 9, 9, 0, 0, tzinfo=timezone.utc))

    assert not (session / REVIEW_LEASE_MARKER).exists()
    assert not session.exists()


@pytest.mark.parametrize("pressure_wake", [False, True])
def test_retention_runs_off_the_sampling_thread_on_deadline_or_pressure(tmp_path, monkeypatch, pressure_wake):
    recorder = AutomaticRecorder(
        _policy(tmp_path / "recordings", retention_check_seconds=600 if pressure_wake else 0.02),
        ipc_dir=tmp_path / "ipc",
        status_path=tmp_path / "status.json",
    )
    started = threading.Event()
    release = threading.Event()
    retention_threads: list[int] = []

    def slow_enforce(**_kwargs):
        retention_threads.append(threading.get_ident())
        started.set()
        assert release.wait(timeout=1.0)
        return {
            "bytes": {},
            "counts": {},
            "disk_free_bytes": 0,
            "disk_total_bytes": 0,
            "deleted": [],
        }

    monkeypatch.setattr(recorder.retention, "enforce", slow_enforce)
    caller_thread = threading.get_ident()
    recorder._last_retention = {"state": "ready"}
    recorder._start_retention_worker()
    try:
        if pressure_wake:
            recorder._retention_wake.set()
        assert started.wait(timeout=1.0)
        assert recorder._retention_running
        assert retention_threads == [recorder._retention_thread.ident]
        assert retention_threads[0] != caller_thread
        recorder.next_status_poll_at = time.monotonic() + 0.1
        recorder.next_state_publish_at = time.monotonic() + 0.2
        assert recorder._seconds_until_next_work() <= 0.1 + 1e-6
    finally:
        recorder.request_stop()
        release.set()
        deadline = time.monotonic() + 1.0
        while recorder._retention_running and time.monotonic() < deadline:
            time.sleep(0.005)
        recorder._stop_retention_worker()

    assert recorder._retention_run_count == 1
    assert recorder._retention_last_duration_seconds is not None
    assert recorder._retention_last_started_at is not None
    assert recorder._retention_last_completed_at is not None


def test_event_promotes_recent_context_without_attaching_later_passages_to_old_footage(tmp_path):
    policy = _policy(tmp_path / "recordings", pre_roll_chunks=2)
    recorder = AutomaticRecorder(
        policy,
        ipc_dir=tmp_path / "ipc",
        status_path=tmp_path / "status.json",
    )
    recorder.latest_status = _status()
    recorder.mode = "background"
    recorder._start_session(0.0, RETENTION_BACKGROUND)
    first = recorder.current_session
    recorder._rotate_background(31.0)
    second = recorder.current_session
    recorder._rotate_background(62.0)
    third = recorder.current_session

    recorder.event_reasons.add("paired_bottom_contact")
    recorder._enter_event(70.0)
    event = recorder.current_session
    assert first is not None and second is not None and third is not None and event is not None
    assert first.exists()
    assert load_json(second)["metadata"]["retention_class"] == RETENTION_CONTEXT
    assert load_json(third)["metadata"]["retention_class"] == RETENTION_CONTEXT

    recorder._enter_background(85.0)

    second_context = load_json(second)["metadata"]
    third_context = load_json(third)["metadata"]
    assert second_context["event_group_id"] == load_json(event)["metadata"]["event_group_id"]
    assert third_context["event_group_id"] == load_json(event)["metadata"]["event_group_id"]
    assert second_context["trigger_reasons"] == ["paired_bottom_contact"]
    assert third_context["trigger_reasons"] == ["paired_bottom_contact"]
    event_metadata = load_json(event)["metadata"]
    assert "paired_bottom_contact" in event_metadata["trigger_reasons"]
    assert "linked_event_ids" not in event_metadata
    assert "linked_events" not in event_metadata
    recorder._close_session()


def load_json(session_dir: Path):
    return json.loads((session_dir / "manifest.json").read_text(encoding="utf-8"))


def test_service_mode_rotates_event_chunk_without_leaving_event_mode(tmp_path):
    policy = _policy(tmp_path / "recordings", event_chunk_seconds=60.0)
    recorder = AutomaticRecorder(
        policy,
        ipc_dir=tmp_path / "ipc",
        status_path=tmp_path / "status.json",
    )
    recorder.latest_status = _status()
    recorder.mode = "event"
    recorder.event_until = 120.0
    recorder._event_group_id = "event-group"
    recorder._last_health = RecorderHealthDecision(True, 10.0, ())
    recorder._start_session(0.0, RETENTION_EVENT)
    first = recorder.current_session
    assert first is not None
    assert not (first / RECORDING_COMPLETE_MARKER).exists()

    recorder._service_mode(60.0)

    assert recorder.mode == "event"
    assert recorder.current_session is not None
    assert recorder.current_session != first
    assert recorder._event_group_id == "event-group"
    assert (first / RECORDING_COMPLETE_MARKER).is_file()
    assert (first / RECORDING_COMPLETE_MARKER).stat().st_size == 0
    recorder._close_session()


def test_validation_audit_schedule_survives_recorder_restart_on_same_boot(tmp_path, monkeypatch):
    monkeypatch.setattr("pipeline.recording.recorder.read_boot_id", lambda: "boot-a")
    policy = _policy(
        tmp_path / "recordings",
        validation_audit_interval_seconds=30.0,
        validation_audit_duration_seconds=10.0,
        validation_audit_jitter_seconds=0.0,
    )
    status_path = tmp_path / "status.json"
    first = AutomaticRecorder(
        policy,
        ipc_dir=tmp_path / "ipc-first",
        status_path=status_path,
    )

    assert not first._validation_audit_active(10.0)
    assert first.next_validation_audit_at == 40.0
    assert first.validation_audit_schedule_persisted

    second = AutomaticRecorder(
        policy,
        ipc_dir=tmp_path / "ipc-second",
        status_path=status_path,
    )
    assert not second._validation_audit_active(12.0)
    assert second.next_validation_audit_at == 40.0
    assert second.validation_audit_missed_count == 0


def test_validation_audit_scope_is_canonical_and_validated(tmp_path):
    path = tmp_path / "selected.json"
    path.write_text(json.dumps({"recording": {
        "validation_audit_local_utc_offset_minutes": 420,
        "validation_audit_weekdays": [5, 1, 3, 2, 4, 1],
        "validation_audit_local_windows": ["08:00-11:00", "14:00-17:00"],
    }}))
    policy = AutomaticRecordingPolicy.from_config(path)

    assert policy.validation_audit_local_utc_offset_minutes == 420
    assert policy.validation_audit_weekdays == (1, 2, 3, 4, 5)
    assert policy.validation_audit_local_windows == ("08:00-11:00", "14:00-17:00")

    with pytest.raises(ValueError, match="end after it starts"):
        _policy(tmp_path, validation_audit_local_windows=("17:00-14:00",))


def test_validation_audit_scope_requires_full_capture_inside_declared_window(tmp_path):
    recorder = AutomaticRecorder(
        _policy(
            tmp_path / "recordings",
            validation_audit_duration_seconds=300.0,
            validation_audit_local_utc_offset_minutes=420,
            validation_audit_weekdays=(1, 2, 3, 4, 5),
            validation_audit_local_windows=("08:00-11:00", "14:00-17:00"),
        ),
        ipc_dir=tmp_path / "ipc",
        status_path=tmp_path / "status.json",
    )

    monday_1055_local = datetime(2026, 9, 14, 3, 55, tzinfo=timezone.utc).timestamp()
    monday_1056_local = datetime(2026, 9, 14, 3, 56, tzinfo=timezone.utc).timestamp()
    saturday_0800_local = datetime(2026, 9, 12, 1, 0, tzinfo=timezone.utc).timestamp()

    assert recorder._validation_audit_deadline_in_scope(
        10.0, now_monotonic=10.0, now_wall_seconds=monday_1055_local
    )
    assert not recorder._validation_audit_deadline_in_scope(
        10.0, now_monotonic=10.0, now_wall_seconds=monday_1056_local
    )
    assert not recorder._validation_audit_deadline_in_scope(
        10.0, now_monotonic=10.0, now_wall_seconds=saturday_0800_local
    )


def test_out_of_scope_audit_deadline_is_not_an_opportunity_or_miss(tmp_path, monkeypatch):
    recorder = AutomaticRecorder(
        _policy(
            tmp_path / "recordings",
            validation_audit_interval_seconds=301.0,
            validation_audit_duration_seconds=300.0,
            validation_audit_jitter_seconds=0.0,
            validation_audit_require_passage_input_usable=True,
            validation_audit_local_utc_offset_minutes=420,
            validation_audit_weekdays=(1, 2, 3, 4, 5),
            validation_audit_local_windows=("08:00-11:00", "14:00-17:00"),
        ),
        ipc_dir=tmp_path / "ipc",
        status_path=tmp_path / "status.json",
    )
    recorder.next_validation_audit_at = 5.0
    monkeypatch.setattr(
        "pipeline.recording.recorder.time.time",
        lambda: datetime(2026, 9, 12, 1, 0, tzinfo=timezone.utc).timestamp(),
    )

    assert not recorder._validation_audit_active(5.0, available=False)

    assert recorder.next_validation_audit_at == pytest.approx(306.0)
    assert recorder.validation_audit_opportunity_count == 0
    assert recorder.validation_audit_missed_count == 0
    assert recorder.validation_audit_operational_missed_count == 0
    assert _opportunity_rows(recorder) == []


def test_in_scope_weekday_audit_still_uses_normal_input_qualified_ledger(tmp_path, monkeypatch):
    recorder = AutomaticRecorder(
        _policy(
            tmp_path / "recordings",
            validation_audit_interval_seconds=301.0,
            validation_audit_duration_seconds=300.0,
            validation_audit_jitter_seconds=0.0,
            validation_audit_require_passage_input_usable=True,
            validation_audit_local_utc_offset_minutes=420,
            validation_audit_weekdays=(1, 2, 3, 4, 5),
            validation_audit_local_windows=("08:00-11:00", "14:00-17:00"),
        ),
        ipc_dir=tmp_path / "ipc",
        status_path=tmp_path / "status.json",
    )
    recorder.latest_status = _status_with_inside_signal(usable=False)
    recorder.next_validation_audit_at = 5.0
    monkeypatch.setattr(
        "pipeline.recording.recorder.time.time",
        lambda: datetime(2026, 9, 14, 1, 0, tzinfo=timezone.utc).timestamp(),
    )

    assert not recorder._validation_audit_active(5.0, available=True)

    assert recorder.validation_audit_opportunity_count == 1
    assert recorder.validation_audit_input_unavailable_count == 1
    assert recorder.validation_audit_missed_count == 0
    assert [row["disposition"] for row in _opportunity_rows(recorder)] == ["input_unavailable"]


def test_run_publishes_starting_status_before_archive_scan(tmp_path, monkeypatch):
    monkeypatch.setattr("pipeline.recording.recorder.read_boot_id", lambda: "boot-a")
    monkeypatch.setattr("pipeline.recording.recorder.signal.signal", lambda *_args: None)
    policy = _policy(
        tmp_path / "recordings",
        validation_audit_interval_seconds=30.0,
        validation_audit_duration_seconds=10.0,
        validation_audit_jitter_seconds=0.0,
    )
    status_path = tmp_path / "status.json"
    recorder = AutomaticRecorder(policy, ipc_dir=tmp_path / "ipc", status_path=status_path)
    deadline = time.monotonic() + 30.0
    recorder.next_validation_audit_at = deadline
    observed: dict[str, object] = {}

    def fake_recover(_root: Path) -> int:
        observed.update(json.loads(status_path.read_text(encoding="utf-8")))
        recorder.request_stop()
        return 0

    monkeypatch.setattr("pipeline.recording.recorder.recover_interrupted_sessions", fake_recover)
    monkeypatch.setattr(
        recorder.retention,
        "enforce",
        lambda **_kwargs: {
            "bytes": {},
            "counts": {},
            "disk_free_bytes": 0,
            "disk_total_bytes": 0,
            "deleted": [],
        },
    )

    assert recorder.run() == 0

    assert observed["pid"] == os.getpid()
    assert observed["implementation_sha256"] == recorder.implementation_sha256
    assert len(observed["implementation_sha256"]) == 64
    assert observed["mode"] == "starting"
    assert observed["health_allowed"] is False
    assert observed["health_reasons"] == ["starting"]
    assert observed["retention"] == {"state": "starting"}
    assert observed["validation_audit_schedule_persisted"] is True
    assert observed["validation_audit_schedule_boot_id"] == "boot-a"
    assert observed["validation_audit_interval_seconds"] == policy.validation_audit_interval_seconds
    assert observed["validation_audit_duration_seconds"] == policy.validation_audit_duration_seconds
    assert observed["validation_audit_jitter_seconds"] == policy.validation_audit_jitter_seconds
    persisted = json.loads(status_path.with_name("validation_audit_schedule.json").read_text(encoding="utf-8"))
    assert persisted["next_monotonic_seconds"] == deadline


def test_validation_audit_due_while_recorder_is_down_is_missed_not_postponed(tmp_path, monkeypatch):
    monkeypatch.setattr("pipeline.recording.recorder.read_boot_id", lambda: "boot-a")
    policy = _policy(
        tmp_path / "recordings",
        validation_audit_interval_seconds=30.0,
        validation_audit_duration_seconds=10.0,
        validation_audit_jitter_seconds=0.0,
    )
    status_path = tmp_path / "status.json"
    first = AutomaticRecorder(
        policy,
        ipc_dir=tmp_path / "ipc-first",
        status_path=status_path,
    )
    first.next_validation_audit_at = 5.0
    first._load_validation_audit_schedule(0.0)

    restarted = AutomaticRecorder(
        policy,
        ipc_dir=tmp_path / "ipc-second",
        status_path=status_path,
    )
    assert not restarted._validation_audit_active(20.0, available=True)
    assert restarted.validation_audit_missed_count == 1
    assert restarted.next_validation_audit_at == 35.0
    assert restarted.validation_audit_until == 0.0


def _audit_recorder(tmp_path):
    policy = _policy(
        tmp_path / "recordings",
        validation_audit_interval_seconds=30.0,
        validation_audit_duration_seconds=10.0,
        validation_audit_jitter_seconds=0.0,
    )
    return AutomaticRecorder(
        policy,
        ipc_dir=tmp_path / "ipc",
        status_path=tmp_path / "status.json",
    )


def test_validation_audit_due_during_health_suspension_is_counted_and_skipped(tmp_path):
    recorder = _audit_recorder(tmp_path)
    recorder.next_validation_audit_at = 5.0
    recorder._last_health = RecorderHealthDecision(False, 0.0, ("memory_critical",))

    recorder._service_mode(5.0)

    assert recorder.mode == "suspended"
    assert recorder.validation_audit_missed_count == 1
    assert recorder.next_validation_audit_at == 35.0
    recorder._last_health = RecorderHealthDecision(True, 15.0, ())
    assert not recorder._validation_audit_active(10.0, available=True)
    assert recorder.validation_audit_until == 0.0


def test_input_qualified_audit_skips_unusable_inside_signal_without_rotating_video(tmp_path):
    policy = _policy(
        tmp_path / "recordings",
        validation_audit_interval_seconds=30.0,
        validation_audit_duration_seconds=10.0,
        validation_audit_jitter_seconds=0.0,
        validation_audit_require_passage_input_usable=True,
    )
    recorder = AutomaticRecorder(
        policy,
        ipc_dir=tmp_path / "ipc",
        status_path=tmp_path / "status.json",
    )
    recorder.latest_status = _status_with_inside_signal(usable=False)
    recorder.mode = "background"
    recorder._last_health = RecorderHealthDecision(True, 15.0, ())
    recorder._start_session(0.0, RETENTION_BACKGROUND, fps=2.0)
    before = recorder.current_session
    recorder.next_validation_audit_at = 5.0

    recorder._service_mode(5.0)

    assert recorder.current_session == before
    assert recorder.recorder is not None and recorder.recorder.fps == 2.0
    assert recorder.validation_audit_until == 0.0
    assert recorder.next_validation_audit_at == 35.0
    assert recorder.validation_audit_opportunity_count == 1
    assert recorder.validation_audit_input_usable_count == 0
    assert recorder.validation_audit_input_unavailable_count == 1
    assert recorder.validation_audit_input_unknown_count == 0
    assert recorder.validation_audit_operational_missed_count == 0
    assert recorder.validation_audit_missed_count == 0
    rows = _opportunity_rows(recorder)
    assert [row["disposition"] for row in rows] == ["input_unavailable"]
    assert rows[0]["input"]["usable"] is False
    assert rows[0]["runtime_binding"] == {
        "mode": "production",
        "candidate_id": "production-candidate",
        "model_sha256": "a" * 64,
    }
    serialized = json.dumps(rows)
    assert "private-event" not in serialized
    assert "tracks" not in serialized
    recorder._close_session()


def test_input_qualified_audit_treats_missing_signal_state_as_unknown(tmp_path):
    recorder = AutomaticRecorder(
        _policy(
            tmp_path / "recordings",
            validation_audit_interval_seconds=30.0,
            validation_audit_duration_seconds=10.0,
            validation_audit_jitter_seconds=0.0,
            validation_audit_require_passage_input_usable=True,
        ),
        ipc_dir=tmp_path / "ipc",
        status_path=tmp_path / "status.json",
    )
    recorder.latest_status = _status_with_inside_signal(usable=None)
    recorder.next_validation_audit_at = 5.0

    assert not recorder._validation_audit_active(5.0, available=True)

    assert recorder.validation_audit_opportunity_count == 1
    assert recorder.validation_audit_input_unknown_count == 1
    assert recorder.validation_audit_missed_count == 0
    assert [row["disposition"] for row in _opportunity_rows(recorder)] == ["input_unknown"]


def test_input_qualified_audit_records_eligible_then_started_with_same_opportunity_id(tmp_path):
    recorder = AutomaticRecorder(
        _policy(
            tmp_path / "recordings",
            validation_audit_interval_seconds=30.0,
            validation_audit_duration_seconds=10.0,
            validation_audit_jitter_seconds=0.0,
            validation_audit_require_passage_input_usable=True,
        ),
        ipc_dir=tmp_path / "ipc",
        status_path=tmp_path / "status.json",
    )
    recorder.latest_status = _status_with_inside_signal(usable=True)
    recorder.mode = "background"
    recorder._last_health = RecorderHealthDecision(True, 15.0, ())
    recorder._start_session(0.0, RETENTION_BACKGROUND, fps=2.0)
    before = recorder.current_session
    recorder.next_validation_audit_at = 5.0

    recorder._service_mode(5.0)

    audit = recorder.current_session
    assert audit is not None and audit != before
    assert recorder.recorder is not None and recorder.recorder.fps == 15.0
    assert (audit / VALIDATION_AUDIT_MARKER).is_file()
    assert recorder.validation_audit_opportunity_count == 1
    assert recorder.validation_audit_input_usable_count == 1
    assert recorder.validation_audit_operational_missed_count == 0
    rows = _opportunity_rows(recorder)
    assert [row["disposition"] for row in rows] == ["recording_eligible", "recording_started"]
    assert rows[0]["opportunity_id"] == rows[1]["opportunity_id"]
    assert rows[1]["session_id"] == audit.name
    assert "private-event" not in json.dumps(rows)
    recorder._close_session()


def test_input_qualified_audit_records_recorder_unavailable_without_signal_guess(tmp_path):
    recorder = AutomaticRecorder(
        _policy(
            tmp_path / "recordings",
            validation_audit_interval_seconds=30.0,
            validation_audit_duration_seconds=10.0,
            validation_audit_jitter_seconds=0.0,
            validation_audit_require_passage_input_usable=True,
        ),
        ipc_dir=tmp_path / "ipc",
        status_path=tmp_path / "status.json",
    )
    recorder.latest_status = _status_with_inside_signal(usable=True)
    recorder.next_validation_audit_at = 5.0

    assert not recorder._validation_audit_active(5.0, available=False)

    assert recorder.validation_audit_opportunity_count == 1
    assert recorder.validation_audit_operational_missed_count == 1
    assert recorder.validation_audit_missed_count == 1
    assert recorder.validation_audit_input_usable_count == 0
    rows = _opportunity_rows(recorder)
    assert [row["disposition"] for row in rows] == ["recorder_unavailable"]
    assert rows[0]["input"]["usable"] is None


def test_input_qualified_audit_writer_failure_is_a_durable_operational_miss(tmp_path, monkeypatch):
    recorder = AutomaticRecorder(
        _policy(
            tmp_path / "recordings",
            validation_audit_interval_seconds=30.0,
            validation_audit_duration_seconds=10.0,
            validation_audit_jitter_seconds=0.0,
            validation_audit_require_passage_input_usable=True,
        ),
        ipc_dir=tmp_path / "ipc",
        status_path=tmp_path / "status.json",
    )
    recorder.latest_status = _status_with_inside_signal(usable=True)
    recorder.mode = "background"
    recorder._last_health = RecorderHealthDecision(True, 15.0, ())
    recorder._start_session(0.0, RETENTION_BACKGROUND, fps=2.0)
    recorder.next_validation_audit_at = 5.0

    def fail_start(*_args, **_kwargs):
        raise OSError("writer start failed")

    monkeypatch.setattr("pipeline.recording.recorder.DualPreviewRecorder.start", fail_start)

    with pytest.raises(OSError, match="writer start failed"):
        recorder._service_mode(5.0)

    rows = _opportunity_rows(recorder)
    assert [row["disposition"] for row in rows] == [
        "recording_eligible",
        "recording_start_failed",
    ]
    assert rows[0]["opportunity_id"] == rows[1]["opportunity_id"]
    assert recorder.validation_audit_opportunity_count == 1
    assert recorder.validation_audit_input_usable_count == 1
    assert recorder.validation_audit_operational_missed_count == 1
    assert recorder.validation_audit_missed_count == 1


def test_input_qualified_audit_fails_closed_when_opportunity_ledger_is_not_durable(
    tmp_path, monkeypatch
):
    recorder = AutomaticRecorder(
        _policy(
            tmp_path / "recordings",
            validation_audit_interval_seconds=30.0,
            validation_audit_duration_seconds=10.0,
            validation_audit_jitter_seconds=0.0,
            validation_audit_require_passage_input_usable=True,
        ),
        ipc_dir=tmp_path / "ipc",
        status_path=tmp_path / "status.json",
    )
    recorder.latest_status = _status_with_inside_signal(usable=True)
    recorder.next_validation_audit_at = 5.0
    monkeypatch.setattr(
        "pipeline.recording.recorder._append_jsonl_durable",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("read-only")),
    )

    assert not recorder._validation_audit_active(5.0, available=True)

    assert recorder.validation_audit_opportunity_count == 1
    assert recorder.validation_audit_input_usable_count == 0
    assert recorder.validation_audit_operational_missed_count == 1
    assert recorder.validation_audit_missed_count == 1
    assert recorder.validation_audit_until == 0.0
    assert "validation_audit_opportunity_write" in recorder._last_error


def test_input_qualified_opportunity_counters_survive_same_boot_restart(tmp_path, monkeypatch):
    monkeypatch.setattr("pipeline.recording.recorder.read_boot_id", lambda: "boot-a")
    policy = _policy(
        tmp_path / "recordings",
        validation_audit_interval_seconds=30.0,
        validation_audit_duration_seconds=10.0,
        validation_audit_jitter_seconds=0.0,
        validation_audit_require_passage_input_usable=True,
    )
    status_path = tmp_path / "status.json"
    first = AutomaticRecorder(policy, ipc_dir=tmp_path / "ipc-first", status_path=status_path)
    first.latest_status = _status_with_inside_signal(usable=False)
    first.next_validation_audit_at = 5.0
    assert not first._validation_audit_active(5.0, available=True)

    restarted = AutomaticRecorder(
        policy,
        ipc_dir=tmp_path / "ipc-second",
        status_path=status_path,
    )
    assert not restarted._validation_audit_active(6.0, available=True)

    assert restarted.next_validation_audit_at == 35.0
    assert restarted.validation_audit_opportunity_count == 1
    assert restarted.validation_audit_input_unavailable_count == 1
    assert restarted.validation_audit_input_usable_count == 0
    assert restarted.validation_audit_operational_missed_count == 0


def test_validation_audit_schedule_resets_explicitly_on_new_boot(tmp_path, monkeypatch):
    boot_id = ["boot-a"]
    monkeypatch.setattr("pipeline.recording.recorder.read_boot_id", lambda: boot_id[0])
    policy = _policy(
        tmp_path / "recordings",
        validation_audit_interval_seconds=30.0,
        validation_audit_duration_seconds=10.0,
        validation_audit_jitter_seconds=0.0,
    )
    status_path = tmp_path / "status.json"
    first = AutomaticRecorder(policy, ipc_dir=tmp_path / "ipc-first", status_path=status_path)
    assert not first._validation_audit_active(10.0)
    assert first.next_validation_audit_at == 40.0

    boot_id[0] = "boot-b"
    after_reboot = AutomaticRecorder(
        policy,
        ipc_dir=tmp_path / "ipc-second",
        status_path=status_path,
    )
    assert not after_reboot._validation_audit_active(3.0)
    assert after_reboot.next_validation_audit_at == 33.0
    assert after_reboot.validation_audit_schedule_reset_count == 1


def test_validation_audit_corrupt_schedule_resets_and_counts_reset(tmp_path, monkeypatch):
    monkeypatch.setattr("pipeline.recording.recorder.read_boot_id", lambda: "boot-a")
    policy = _policy(
        tmp_path / "recordings",
        validation_audit_interval_seconds=30.0,
        validation_audit_duration_seconds=10.0,
        validation_audit_jitter_seconds=0.0,
    )
    status_path = tmp_path / "status.json"
    status_path.with_name("validation_audit_schedule.json").write_text("{broken", encoding="utf-8")
    recorder = AutomaticRecorder(policy, ipc_dir=tmp_path / "ipc", status_path=status_path)

    assert not recorder._validation_audit_active(10.0)
    assert recorder.next_validation_audit_at == 40.0
    assert recorder.validation_audit_schedule_reset_count == 1
    assert recorder.validation_audit_schedule_persisted


def test_validation_audit_disabled_policy_clears_stale_deadline(tmp_path, monkeypatch):
    monkeypatch.setattr("pipeline.recording.recorder.read_boot_id", lambda: "boot-a")
    status_path = tmp_path / "status.json"
    enabled = _policy(
        tmp_path / "recordings",
        validation_audit_interval_seconds=30.0,
        validation_audit_duration_seconds=10.0,
        validation_audit_jitter_seconds=0.0,
    )
    first = AutomaticRecorder(enabled, ipc_dir=tmp_path / "ipc-first", status_path=status_path)
    assert not first._validation_audit_active(10.0)
    assert first.next_validation_audit_at == 40.0
    first.validation_audit_missed_count = 4
    first.validation_audit_schedule_reset_count = 2
    first._persist_validation_audit_schedule()

    disabled = _policy(
        tmp_path / "recordings",
        validation_audit_interval_seconds=0.0,
        validation_audit_duration_seconds=10.0,
        validation_audit_jitter_seconds=0.0,
    )
    off = AutomaticRecorder(disabled, ipc_dir=tmp_path / "ipc-off", status_path=status_path)
    assert not off._validation_audit_active(12.0)
    assert off.next_validation_audit_at == 0.0
    assert off.validation_audit_missed_count == 4
    assert off.validation_audit_schedule_reset_count == 2
    persisted = json.loads(status_path.with_name("validation_audit_schedule.json").read_text(encoding="utf-8"))
    assert persisted["next_monotonic_seconds"] == 0.0
    assert persisted["missed_count"] == 4
    assert persisted["reset_count"] == 2

    restarted = AutomaticRecorder(enabled, ipc_dir=tmp_path / "ipc-restarted", status_path=status_path)
    assert not restarted._validation_audit_active(100.0)
    assert restarted.validation_audit_missed_count == 4
    assert restarted.validation_audit_schedule_reset_count == 2
    assert restarted.next_validation_audit_at == 130.0


def test_validation_audit_long_downtime_batches_missed_schedule_write(tmp_path, monkeypatch):
    recorder = AutomaticRecorder(
        _policy(
            tmp_path / "recordings",
            validation_audit_interval_seconds=30.0,
            validation_audit_duration_seconds=10.0,
            validation_audit_jitter_seconds=0.0,
        ),
        ipc_dir=tmp_path / "ipc",
        status_path=tmp_path / "status.json",
    )
    recorder.validation_audit_schedule_loaded = True
    recorder.next_validation_audit_at = 5.0
    writes = []
    monkeypatch.setattr(recorder, "_persist_validation_audit_schedule", lambda: writes.append(True))

    assert not recorder._validation_audit_active(100.0, available=False)
    assert recorder.validation_audit_missed_count == 4
    assert recorder.next_validation_audit_at == 125.0
    assert len(writes) == 1


def test_validation_audit_schedule_write_failure_is_visible(tmp_path, monkeypatch):
    monkeypatch.setattr("pipeline.recording.recorder.read_boot_id", lambda: "boot-a")

    def fail_write(*_args, **_kwargs):
        raise OSError("read-only")

    monkeypatch.setattr("pipeline.recording.recorder._atomic_json", fail_write)
    recorder = AutomaticRecorder(
        _policy(
            tmp_path / "recordings",
            validation_audit_interval_seconds=30.0,
            validation_audit_duration_seconds=10.0,
            validation_audit_jitter_seconds=0.0,
        ),
        ipc_dir=tmp_path / "ipc",
        status_path=tmp_path / "status.json",
    )

    assert not recorder._validation_audit_active(10.0)
    assert recorder.next_validation_audit_at == 40.0
    assert not recorder.validation_audit_schedule_persisted
    assert "validation_audit_schedule_write" in recorder._last_error

    assert not recorder._validation_audit_active(40.0, available=True)
    assert recorder.validation_audit_missed_count == 1
    assert recorder.next_validation_audit_at == 70.0
    assert recorder.validation_audit_until == 0.0


def test_validation_audit_writer_start_failure_is_counted_as_missed(tmp_path, monkeypatch):
    policy = _policy(
        tmp_path / "recordings",
        validation_audit_interval_seconds=30.0,
        validation_audit_duration_seconds=10.0,
        validation_audit_jitter_seconds=0.0,
    )
    status_path = tmp_path / "status.json"
    recorder = AutomaticRecorder(policy, ipc_dir=tmp_path / "ipc", status_path=status_path)
    recorder.latest_status = _status()
    recorder.mode = "background"
    recorder._last_health = RecorderHealthDecision(True, 15.0, ())
    recorder._start_session(0.0, RETENTION_BACKGROUND, fps=2.0)
    recorder.next_validation_audit_at = 5.0

    def fail_start(*_args, **_kwargs):
        raise OSError("writer start failed")

    monkeypatch.setattr("pipeline.recording.recorder.DualPreviewRecorder.start", fail_start)

    with pytest.raises(OSError, match="writer start failed"):
        recorder._service_mode(5.0)

    assert recorder.validation_audit_missed_count == 1
    assert recorder.validation_audit_until == 0.0
    assert recorder.next_validation_audit_at == 35.0
    state = json.loads(status_path.with_name("validation_audit_schedule.json").read_text(encoding="utf-8"))
    assert state["missed_count"] == 1
    assert state["next_monotonic_seconds"] == 35.0


def test_validation_audit_does_not_restore_deadline_without_boot_id(tmp_path, monkeypatch):
    monkeypatch.setattr("pipeline.recording.recorder.read_boot_id", lambda: None)
    policy = _policy(
        tmp_path / "recordings",
        validation_audit_interval_seconds=30.0,
        validation_audit_duration_seconds=10.0,
        validation_audit_jitter_seconds=0.0,
    )
    status_path = tmp_path / "status.json"
    schedule_path = status_path.with_name("validation_audit_schedule.json")
    schedule_path.write_text(
        json.dumps(
            {
                "version": 1,
                "boot_id": None,
                "next_monotonic_seconds": 40.0,
                "missed_count": 0,
                "reset_count": 0,
            }
        ),
        encoding="utf-8",
    )
    recorder = AutomaticRecorder(policy, ipc_dir=tmp_path / "ipc", status_path=status_path)

    assert not recorder._validation_audit_active(12.0)
    assert recorder.next_validation_audit_at == 42.0
    assert recorder.validation_audit_schedule_reset_count == 1


def test_validation_audit_reuses_background_mode_and_splits_exact_marker_boundaries(tmp_path):
    recorder = _audit_recorder(tmp_path)
    recorder.latest_status = _status()
    recorder.mode = "background"
    recorder._last_health = RecorderHealthDecision(True, 15.0, ())
    recorder._start_session(0.0, RETENTION_BACKGROUND, fps=2.0)
    ordinary = recorder.current_session
    recorder.next_validation_audit_at = 5.0

    recorder._service_mode(5.0)

    audit = recorder.current_session
    assert recorder.mode == "background"
    assert audit is not None and audit != ordinary
    assert recorder.recorder is not None and recorder.recorder.fps == 15.0
    assert (audit / VALIDATION_AUDIT_MARKER).is_file()
    assert not (audit / VALIDATION_AUDIT_COMPLETE_MARKER).exists()
    assert load_json(audit)["metadata"]["validation_audit"] is True

    recorder._service_mode(15.0)

    after = recorder.current_session
    assert (audit / RECORDING_COMPLETE_MARKER).is_file()
    assert (audit / RECORDING_COMPLETE_MARKER).stat().st_size == 0
    assert (audit / VALIDATION_AUDIT_COMPLETE_MARKER).is_file()
    assert (audit / VALIDATION_AUDIT_COMPLETE_MARKER).stat().st_size == 0
    assert recorder.mode == "background"
    assert after is not None and after != audit
    assert recorder.recorder is not None and recorder.recorder.fps == 2.0
    assert not (after / VALIDATION_AUDIT_MARKER).exists()
    recorder._close_session()


def test_validation_audit_recovery_gap_creates_distinct_marked_sessions(tmp_path):
    policy = _policy(
        tmp_path / "recordings",
        validation_audit_interval_seconds=12.0,
        validation_audit_duration_seconds=10.0,
        validation_audit_jitter_seconds=0.0,
        validation_audit_require_passage_input_usable=True,
    )
    recorder = AutomaticRecorder(
        policy,
        ipc_dir=tmp_path / "ipc",
        status_path=tmp_path / "status.json",
    )
    recorder.latest_status = _status_with_inside_signal(usable=True)
    recorder.mode = "background"
    recorder._last_health = RecorderHealthDecision(True, 15.0, ())
    recorder._start_session(0.0, RETENTION_BACKGROUND, fps=2.0)
    recorder.next_validation_audit_at = 5.0

    recorder._service_mode(5.0)
    first_audit = recorder.current_session
    assert first_audit is not None
    assert (first_audit / VALIDATION_AUDIT_MARKER).is_file()

    recorder._service_mode(15.0)
    recovery_session = recorder.current_session
    assert recovery_session is not None and recovery_session != first_audit
    assert (first_audit / VALIDATION_AUDIT_COMPLETE_MARKER).is_file()
    assert not (recovery_session / VALIDATION_AUDIT_MARKER).exists()

    recorder._service_mode(17.0)
    second_audit = recorder.current_session
    assert second_audit is not None
    assert second_audit not in {first_audit, recovery_session}
    assert (second_audit / VALIDATION_AUDIT_MARKER).is_file()
    rows = _opportunity_rows(recorder)
    assert [row["disposition"] for row in rows] == [
        "recording_eligible",
        "recording_started",
        "recording_eligible",
        "recording_started",
    ]
    assert rows[0]["opportunity_id"] == rows[1]["opportunity_id"]
    assert rows[2]["opportunity_id"] == rows[3]["opportunity_id"]
    assert rows[0]["opportunity_id"] != rows[2]["opportunity_id"]
    assert rows[1]["session_id"] == first_audit.name
    assert rows[3]["session_id"] == second_audit.name
    assert recorder.validation_audit_operational_missed_count == 0
    recorder._close_session()


def test_long_validation_audit_stays_one_session_across_normal_chunk_boundaries(tmp_path):
    policy = _policy(
        tmp_path / "recordings",
        background_chunk_seconds=30.0,
        event_chunk_seconds=30.0,
        validation_audit_interval_seconds=900.0,
        validation_audit_duration_seconds=300.0,
        validation_audit_jitter_seconds=0.0,
    )
    recorder = AutomaticRecorder(
        policy,
        ipc_dir=tmp_path / "ipc",
        status_path=tmp_path / "status.json",
    )
    recorder.latest_status = _status()
    recorder.mode = "background"
    recorder._last_health = RecorderHealthDecision(True, 15.0, ())
    recorder._start_session(0.0, RETENTION_BACKGROUND, fps=2.0)
    recorder.next_validation_audit_at = 5.0

    recorder._service_mode(5.0)
    audit = recorder.current_session
    assert audit is not None
    assert (audit / VALIDATION_AUDIT_MARKER).is_file()

    for now in (35.0, 65.0, 125.0, 185.0, 245.0, 304.9):
        recorder._service_mode(now)
        assert recorder.current_session == audit
        assert not (audit / VALIDATION_AUDIT_COMPLETE_MARKER).exists()

    recorder._service_mode(305.0)
    assert (audit / VALIDATION_AUDIT_COMPLETE_MARKER).is_file()
    assert (audit / RECORDING_COMPLETE_MARKER).is_file()
    assert recorder.current_session is not None and recorder.current_session != audit
    recorder._close_session()


def test_failed_writer_does_not_publish_generic_completion_marker(tmp_path):
    session = tmp_path / "recordings" / "failed-session"
    session.mkdir(parents=True)

    class FailedWriter:
        error = "encoder failed"
        written_pairs = 3
        dropped_pairs = 1

        def stop(self):
            return session

    recorder = AutomaticRecorder(
        _policy(tmp_path / "recordings"),
        ipc_dir=tmp_path / "ipc",
        status_path=tmp_path / "status.json",
    )
    recorder.recorder = FailedWriter()  # type: ignore[assignment]
    recorder.current_session = session

    assert recorder._close_session() == session
    assert not (session / RECORDING_COMPLETE_MARKER).exists()
    recorder._publish_state(force=True)
    assert json.loads((tmp_path / "status.json").read_text())["last_error"] == "encoder failed"


@pytest.mark.parametrize("suspended", [False, True])
@pytest.mark.parametrize("later_error", [None, "retention: no space"])
def test_stop_timeout_retains_writer_until_it_can_be_closed(tmp_path, monkeypatch, suspended, later_error):
    session = tmp_path / "recordings" / "slow-session"
    session.mkdir(parents=True)
    (session / "manifest.json").write_text(json.dumps({"metadata": {"retention_class": "background"}}))

    class SlowWriter:
        error = None
        active = True
        written_pairs = 2
        dropped_pairs = 0

        def stop(self):
            if self.active:
                raise RuntimeError("Recording writer did not stop cleanly")
            return session

    recorder = AutomaticRecorder(_policy(tmp_path / "recordings"), ipc_dir=tmp_path / "ipc", status_path=tmp_path / "status.json")
    writer = SlowWriter()
    recorder.recorder = writer
    recorder.current_session = session
    recorder.mode = "event"
    recorder.event_reasons.add("existing-trigger")
    recorder._event_group_id = "existing-group"
    assert recorder._close_session() is None
    assert recorder.recorder is writer and recorder.current_session == session
    assert recorder._last_error == "RuntimeError: Recording writer did not stop cleanly"
    assert not (session / RECORDING_COMPLETE_MARKER).exists()
    monkeypatch.setattr("pipeline.recording.recorder.DualPreviewRecorder", lambda *a, **kw: pytest.fail("must not replace a draining writer"))
    recorder._start_session(1.0, RETENTION_BACKGROUND)
    assert recorder.recorder is writer
    if suspended:
        recorder._last_health = RecorderHealthDecision(False, 0.0, ("storage_pressure",))
        recorder._service_mode(2.0)
        assert recorder.mode == "suspended"
        assert recorder.recorder is writer
        writer.active = False
        if later_error:
            recorder._last_error = later_error
        recorder._service_mode(3.0)
        assert recorder.recorder is None and recorder.current_session is None
        assert (session / RECORDING_COMPLETE_MARKER).is_file()
        assert load_json(session)["metadata"]["ended_reason"] == "health_suspension"
        assert recorder._last_error == later_error
        return
    recorder._enter_background(2.0)
    assert recorder.mode == "event"
    assert recorder._event_group_id == "existing-group"
    assert recorder.event_reasons == {"existing-trigger"}
    writer.active = False
    if later_error:
        recorder._last_error = later_error
    assert recorder._close_session() == session
    assert recorder.recorder is None and recorder.current_session is None
    assert (session / RECORDING_COMPLETE_MARKER).is_file()
    assert recorder._last_error == later_error


def test_validation_audit_splits_an_existing_event_without_changing_event_group(tmp_path):
    recorder = _audit_recorder(tmp_path)
    recorder.latest_status = _status()
    recorder.mode = "event"
    recorder.event_until = 100.0
    recorder._event_group_id = "event-group"
    recorder._last_health = RecorderHealthDecision(True, 15.0, ())
    recorder._start_session(0.0, RETENTION_EVENT, fps=15.0)
    before = recorder.current_session
    recorder.next_validation_audit_at = 5.0

    recorder._service_mode(5.0)

    audit = recorder.current_session
    assert audit is not None and audit != before
    assert recorder.mode == "event"
    assert recorder._event_group_id == "event-group"
    assert (audit / VALIDATION_AUDIT_MARKER).is_file()
    assert not (audit / VALIDATION_AUDIT_COMPLETE_MARKER).exists()
    assert load_json(audit)["metadata"]["event_group_id"] == "event-group"

    recorder._service_mode(15.0)

    after = recorder.current_session
    assert (audit / VALIDATION_AUDIT_COMPLETE_MARKER).is_file()
    assert after is not None and after != audit
    assert recorder.mode == "event"
    assert recorder._event_group_id == "event-group"
    assert not (after / VALIDATION_AUDIT_MARKER).exists()
    assert load_json(after)["metadata"]["event_group_id"] == "event-group"
    recorder._close_session()


def test_validation_audit_defers_event_entry_until_audit_ends(tmp_path):
    recorder = _audit_recorder(tmp_path)
    recorder.latest_status = _status()
    recorder.mode = "background"
    recorder._last_health = RecorderHealthDecision(True, 15.0, ())
    recorder._start_session(0.0, RETENTION_BACKGROUND, fps=2.0)
    recorder.next_validation_audit_at = 5.0

    recorder._service_mode(5.0)
    audit = recorder.current_session
    assert audit is not None and (audit / VALIDATION_AUDIT_MARKER).is_file()

    recorder.event_until = 100.0
    recorder._service_mode(7.0)

    assert recorder.current_session == audit
    assert recorder.mode == "background"
    assert recorder.recorder is not None and recorder.recorder.fps == 15.0

    recorder._service_mode(15.0)

    assert (audit / VALIDATION_AUDIT_COMPLETE_MARKER).is_file()
    assert recorder.current_session is not None and recorder.current_session != audit
    assert recorder.mode == "event"
    assert not (recorder.current_session / VALIDATION_AUDIT_MARKER).exists()
    recorder._close_session()


def test_validation_audit_defers_event_exit_until_audit_ends(tmp_path):
    recorder = _audit_recorder(tmp_path)
    recorder.latest_status = _status()
    recorder.mode = "event"
    recorder.event_until = 100.0
    recorder._event_group_id = "event-group"
    recorder._last_health = RecorderHealthDecision(True, 15.0, ())
    recorder._start_session(0.0, RETENTION_EVENT, fps=15.0)
    recorder.next_validation_audit_at = 5.0

    recorder._service_mode(5.0)
    audit = recorder.current_session
    assert audit is not None and (audit / VALIDATION_AUDIT_MARKER).is_file()

    recorder.event_until = 0.0
    recorder._service_mode(7.0)

    assert recorder.current_session == audit
    assert recorder.mode == "event"
    assert recorder._event_group_id == "event-group"

    recorder._service_mode(15.0)

    assert (audit / VALIDATION_AUDIT_COMPLETE_MARKER).is_file()
    assert recorder.current_session is not None and recorder.current_session != audit
    assert recorder.mode == "background"
    assert not (recorder.current_session / VALIDATION_AUDIT_MARKER).exists()
    recorder._close_session()


def test_validation_audit_remains_fail_closed_under_health_degradation(tmp_path):
    recorder = _audit_recorder(tmp_path)
    recorder.latest_status = _status(memory="warning")
    recorder.mode = "background"
    recorder._last_health = RecorderHealthDecision(True, 5.0, ("memory_warning",))
    recorder._start_session(0.0, RETENTION_BACKGROUND, fps=2.0)
    recorder.next_validation_audit_at = 5.0

    recorder._service_mode(5.0)

    audit = recorder.current_session
    assert audit is not None
    assert (audit / VALIDATION_AUDIT_MARKER).is_file()
    assert not (audit / VALIDATION_AUDIT_COMPLETE_MARKER).exists()
    assert recorder.recorder is not None and recorder.recorder.fps == 5.0
    recorder._close_session()
    assert (audit / VALIDATION_AUDIT_COMPLETE_MARKER).is_file()


def test_event_health_rate_change_rotates_writer_to_truthful_fps(tmp_path):
    recorder = AutomaticRecorder(
        _policy(tmp_path / "recordings"),
        ipc_dir=tmp_path / "ipc",
        status_path=tmp_path / "status.json",
    )
    recorder.latest_status = _status()
    recorder.mode = "event"
    recorder.event_until = 120.0
    recorder._event_group_id = "event-group"
    recorder._last_health = RecorderHealthDecision(True, 5.0, ("memory_warning",))
    recorder._start_session(0.0, RETENTION_EVENT, fps=10.0)
    first = recorder.current_session

    recorder._service_mode(1.0)

    assert recorder.current_session is not None
    assert recorder.current_session != first
    assert recorder.recorder is not None
    assert recorder.recorder.fps == 5.0
    assert recorder._effective_fps == 5.0
    recorder._close_session()


def test_health_suspension_reason_is_saved_with_closed_recording(tmp_path):
    recorder = AutomaticRecorder(
        _policy(tmp_path / "recordings"),
        ipc_dir=tmp_path / "ipc",
        status_path=tmp_path / "status.json",
    )
    recorder.latest_status = _status()
    recorder.mode = "event"
    recorder.event_until = 120.0
    recorder._event_group_id = "event-group"
    recorder._start_session(0.0, RETENTION_EVENT, fps=15.0)
    closed = recorder.current_session
    assert closed is not None

    recorder._last_health = RecorderHealthDecision(
        False,
        0.0,
        ("engine_throughput_low",),
    )
    recorder._service_mode(1.0)

    metadata = load_json(closed)["metadata"]
    assert recorder.mode == "suspended"
    assert recorder.current_session is None
    assert metadata["ended_reason"] == "health_suspension"
    assert metadata["health_reasons"] == ["engine_throughput_low"]


def test_event_rotation_keeps_one_group_without_backfilling_late_passage_ids(tmp_path):
    policy = _policy(tmp_path / "recordings", event_chunk_seconds=60.0)
    recorder = AutomaticRecorder(
        policy,
        ipc_dir=tmp_path / "ipc",
        status_path=tmp_path / "status.json",
    )
    recorder.latest_status = _status()
    recorder.mode = "background"
    recorder._start_session(0.0, RETENTION_BACKGROUND)
    recorder.event_reasons.add("paired_bottom_contact")
    recorder._enter_event(10.0)
    first_event = recorder.current_session
    group_id = recorder._event_group_id

    recorder._rotate_event(70.0)
    second_event = recorder.current_session
    recorder._enter_background(80.0)

    assert first_event is not None and second_event is not None and group_id is not None
    first_metadata = load_json(first_event)["metadata"]
    second_metadata = load_json(second_event)["metadata"]
    assert first_metadata["event_group_id"] == group_id
    assert second_metadata["event_group_id"] == group_id
    assert first_metadata["trigger_reasons"] == ["paired_bottom_contact"]
    assert second_metadata["trigger_reasons"] == ["paired_bottom_contact"]
    assert "linked_event_ids" not in first_metadata
    assert "linked_event_ids" not in second_metadata
    recorder._close_session()


def test_recover_interrupted_automatic_session(tmp_path):
    automatic = _session(
        tmp_path,
        "automatic",
        RETENTION_EVENT,
        "2026-01-01T00:00:00+00:00",
        10,
        state="recording",
    )
    manual = tmp_path / "manual"
    manual.mkdir()
    (manual / "manifest.json").write_text(
        json.dumps({"state": "recording", "started_at": "2026-01-01"}),
        encoding="utf-8",
    )

    assert recover_interrupted_sessions(tmp_path) == 1
    recovered = json.loads((automatic / "manifest.json").read_text(encoding="utf-8"))
    assert recovered["state"] == "interrupted"
    untouched = json.loads((manual / "manifest.json").read_text(encoding="utf-8"))
    assert untouched["state"] == "recording"


def test_recover_interrupted_session_finalizes_saved_timing_and_review(tmp_path):
    automatic = _session(
        tmp_path,
        "automatic",
        RETENTION_EVENT,
        "2026-01-01T00:00:00+00:00",
        10,
        state="recording",
    )
    manifest_path = automatic / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["target_fps"] = 2.0
    manifest["samples_file"] = "samples.jsonl"
    manifest["timing"] = {
        "version": 1,
        "index_file": "timing.jsonl",
        "quality": "recording",
        "anchor": {
            "wall_unix_ns": "0",
            "monotonic_ns": "0",
            "boot_id": "boot-before-restart",
        },
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    (automatic / "timing.jsonl").write_text(
        json.dumps({
            "sample_index": 0,
            "video_index": 0,
            "pair_source_offset_ms": 1000.0,
            "wall_clock_error_ms": 0.0,
        })
        + "\n"
        + json.dumps({
            "sample_index": 1,
            "video_index": 1,
            "pair_source_offset_ms": 1500.0,
            "wall_clock_error_ms": 0.0,
        })
        + "\n",
        encoding="utf-8",
    )
    (automatic / "samples.jsonl").write_text(
        json.dumps({"sample_index": 0, "tracks": {}}) + "\n"
        + json.dumps({"sample_index": 1, "tracks": {}}) + "\n",
        encoding="utf-8",
    )

    assert recover_interrupted_sessions(tmp_path) == 1
    recovered = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert recovered["state"] == "interrupted"
    assert recovered["paired_samples"] == 2
    assert recovered["timing"]["quality"] == "source_indexed"
    assert recovered["timing"]["coverage_duration_seconds"] == pytest.approx(1.0)
    assert recovered["timing"]["anchor"]["boot_id"] == "boot-before-restart"
    assert recovered["review_summary"]["version"] >= 6


def test_validation_audit_output_size_is_audit_only(tmp_path):
    recorder = AutomaticRecorder(
        _policy(
            tmp_path / "recordings",
            validation_audit_output_width=16,
            validation_audit_output_height=12,
        ),
        ipc_dir=tmp_path / "ipc",
        status_path=tmp_path / "status.json",
    )
    recorder.latest_status = _status()
    recorder.latest_status["health"]["recording_evidence"] = {
        "config_sha256": "config-sha",
        "face_policy": {"match_threshold": 0.5},
    }
    recorder.latest_status["passage"].update(
        {
            "enabled": True,
            "mode": "production",
            "candidate_id": "production-candidate",
            "recent_decisions": [{"debug": "not-manifest-provenance"}],
        }
    )

    recorder._start_session(0.0, RETENTION_BACKGROUND, fps=2.0, validation_audit=False)
    assert recorder.recorder is not None
    assert recorder.recorder.output_size is None
    manifest = json.loads((recorder.current_session / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["metadata"]["passage"] == {
        "enabled": True,
        "mode": "production",
        "candidate_id": "production-candidate",
    }
    assert manifest["metadata"]["inference"] == {
        "config_sha256": "config-sha",
        "face_policy": {"match_threshold": 0.5},
    }
    recorder._close_session()

    recorder._start_session(1.0, RETENTION_BACKGROUND, fps=15.0, validation_audit=True)
    assert recorder.recorder is not None
    assert recorder.recorder.output_size == (16, 12)
    manifest = json.loads((recorder.current_session / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["saved_video_size"] == [16, 12]
    recorder._close_session()


def test_validation_audit_output_size_is_bound_as_a_pair(tmp_path):
    path = tmp_path / "selected.json"
    path.write_text(json.dumps({"recording": {
        "event_fps": 12, "root": "archive",
        "validation_audit_output_width": 480, "validation_audit_output_height": 270,
    }}))
    policy = AutomaticRecordingPolicy.from_config(path)
    assert policy.event_fps == 12
    assert policy.root == tmp_path / "archive"
    assert (policy.validation_audit_output_width, policy.validation_audit_output_height) == (480, 270)

    path.write_text(json.dumps({"recording": {"validation_audit_output_width": 480}}))
    with pytest.raises(ValueError, match="must both be zero or both be set"):
        AutomaticRecordingPolicy.from_config(path)


def test_passage_event_triggers_event_recording_without_paired_bottom_contact(tmp_path, monkeypatch):
    import pipeline.recording.recorder as rec_mod

    policy = AutomaticRecordingPolicy(
        root=tmp_path / "archive",
        event_post_roll_seconds=10.0,
        recording_reserve_bytes=0,
    )
    recorder = AutomaticRecorder(ipc_dir=tmp_path / "ipc", policy=policy)
    stale_status = {
        "state": "running",
        "engine_run_id": "run-1",
        "published_at_monotonic_ns": 100_000_000_000,
        "streams": {"A": {"state": "running"}, "B": {"state": "running"}},
        "passage": {
            "events": [
                {"event_id": "passage:stale", "direction": "entry", "status": "confirmed", "timestamp_ms": 10_000.0},
            ]
        },
    }
    monkeypatch.setattr(rec_mod, "read_status", lambda **_kw: stale_status)
    recorder._poll_status(100.0)
    assert recorder.event_until == 0.0
    assert "passage_confirmed" not in recorder.event_reasons

    live_status = {
        "state": "running",
        "engine_run_id": "run-1",
        "published_at_monotonic_ns": 101_000_000_000,
        "streams": {"A": {"state": "running"}, "B": {"state": "running"}},
        "passage": {
            "events": [
                {"event_id": "passage:stale", "direction": "entry", "status": "confirmed", "timestamp_ms": 10_000.0},
                {"event_id": "passage:new", "direction": "exit", "status": "confirmed", "timestamp_ms": 100_500.0},
            ]
        },
    }
    monkeypatch.setattr(rec_mod, "read_status", lambda **_kw: live_status)
    recorder._poll_status(101.0)
    assert recorder.event_until == pytest.approx(111.0)
    assert "passage_confirmed" in recorder.event_reasons


def test_retention_auto_expires_old_empty_background_while_keeping_people_and_events(tmp_path):
    root = tmp_path / "archive"
    old_iso = "2026-12-01T00:00:00+00:00"
    fresh_iso = "2026-12-08T20:00:00+00:00"
    now = datetime(2026, 12, 8, 21, 0, 0, tzinfo=timezone.utc)

    def make_sess(name: str, started_at: str, rclass: str, has_people: bool):
        d = root / name
        d.mkdir(parents=True)
        (d / "camera_a.mp4").write_bytes(b"x" * 1024)
        (d / "manifest.json").write_text(
            json.dumps({
                "started_at": started_at,
                "state": "completed",
                "metadata": {"retention_class": rclass},
                "review_summary": {"has_people": has_people},
            }),
            encoding="utf-8",
        )
        return d

    old_empty = make_sess("old_empty", old_iso, "background", False)
    fresh_empty = make_sess("fresh_empty", fresh_iso, "background", False)
    old_people = make_sess("old_people", old_iso, "background", True)
    old_event = make_sess("old_event", old_iso, "event", False)

    policy = AutomaticRecordingPolicy(
        root=root,
        recording_reserve_bytes=0,
        empty_background_max_age_seconds=6 * 3600,
    )
    result = RecordingRetention(policy).enforce(now=now)
    assert "old_empty" in result["deleted"]
    assert not old_empty.exists()
    assert fresh_empty.exists()
    assert old_people.exists()
    assert old_event.exists()


def test_30fps_tracks_sidecar_written_and_compressed_for_high_fps_only(tmp_path) -> None:
    pixels = np.zeros((24, 32, 3), dtype=np.uint8)
    # High-rate (15 FPS) session writes tracks_30fps.jsonl with paired subframes + main frames
    high_rec = DualPreviewRecorder(tmp_path, fps=15.0)
    high_dir = high_rec.start(camera_metadata={}, metadata={"retention_class": "event"})
    base_ns = time.monotonic_ns()
    for i in range(4):
        t_ns = base_ns + i * 66_000_000
        sub_ns = t_ns - 33_000_000
        meta_a = {"subframes": [{"frame_index": i * 2, "captured_at_ns": sub_ns, "dispatch_id": f"d{i}", "tracks": [{"track_id": 1, "bbox": [10.0, 20.0, 50.0, 100.0], "confidence": 0.9}]}]}
        meta_b = {"subframes": [{"frame_index": i * 2, "captured_at_ns": sub_ns, "dispatch_id": f"d{i}", "tracks": []}]}
        fa = RecordingFrame("A", i + 1, i * 2 + 1, t_ns, t_ns, pixels, meta_a)
        fb = RecordingFrame("B", i + 1, i * 2 + 1, t_ns, t_ns, pixels, meta_b)
        high_rec.submit(fa, fb, tracks={"A": {"tracks": [{"track_id": 1, "bbox": [12.0, 22.0, 52.0, 102.0], "confidence": 0.92}]}, "B": {"tracks": []}}, timeout=1.0)
    high_rec.stop()
    manifest = json.loads((high_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest.get("tracks_30fps_file") == TRACKS_30FPS_JSONL
    rows = [json.loads(line) for line in open_jsonl_text(high_dir / TRACKS_30FPS_JSONL)]
    assert len(rows) == 8  # 4 subframes + 4 main frames
    assert [r["subframe"] for r in rows] == [True, False] * 4
    # Compressing sidecars atomically compresses tracks_30fps.jsonl too
    reclaimed = compress_samples_sidecar(high_dir, min_bytes=1)
    assert reclaimed > 0
    assert (high_dir / TRACKS_30FPS_JSONL_GZ).is_file()
    assert not (high_dir / TRACKS_30FPS_JSONL).exists()
    manifest_after = json.loads((high_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_after.get("tracks_30fps_file") == TRACKS_30FPS_JSONL_GZ

    # Low-rate (2 FPS) background session does NOT write tracks_30fps.jsonl
    low_rec = DualPreviewRecorder(tmp_path, fps=2.0)
    low_dir = low_rec.start(camera_metadata={}, metadata={"retention_class": "background"})
    fa = RecordingFrame("A", 1, 1, base_ns, base_ns, pixels, {})
    fb = RecordingFrame("B", 1, 1, base_ns, base_ns, pixels, {})
    low_rec.submit(fa, fb, tracks={"A": {"tracks": []}, "B": {"tracks": []}}, timeout=1.0)
    low_rec.stop()
    assert not (low_dir / TRACKS_30FPS_JSONL).exists()


def test_buffered_pair_replays_dense_evidence_and_releases_malformed_pair(tmp_path, monkeypatch):
    from pipeline.recording.ipc import RecordingStreamWriter

    saved = []
    ipc = tmp_path / "ipc"
    recorder = AutomaticRecorder(_policy(tmp_path / "recordings"), ipc_dir=ipc, status_path=tmp_path / "state")
    recorder._last_health = RecorderHealthDecision(True, 15.0, ())
    recorder._effective_fps = 15.0
    monkeypatch.setattr(recorder, "_service_mode", lambda *args, **kwargs: None)

    class Sink:
        def submit(self, a, b, *, tracks, timeout):
            saved.append((a.metadata["dispatch_id"], tracks["B"]["tracks"][0]["track_id"]))
            recorder._release_in_flight_pair(a, b)
            return True

    recorder.recorder = Sink()
    writers = [RecordingStreamWriter(slot, ipc_dir=ipc, max_width=8, max_height=8) for slot in "AB"]
    try:
        pixels = np.zeros((8, 8, 3), dtype=np.uint8)
        for i in (1, 2, 3):
            metadata = {
                "request_token": i, "dispatch_id": str(i),
                "tracks": [{"track_id": i, "pose_keypoints": [[0.0, 1.0, 0.5]] * 60}],
            }
            if i == 2:
                metadata["tracks"][0][42] = "invalid nested MessagePack key"
            for writer in writers:
                writer.publish(pixels, frame_index=i, captured_at_ns=i, metadata=metadata)
            recorder._source_request_token = i
            recorder.next_sample_at = 100.0 + i
            recorder._sample_if_due(recorder.next_sample_at)
        recorder._flush_pending(120.0)
        assert saved == [("1", 1), ("3", 3)]
        assert recorder._buffer_dropped_pairs == 1
        assert recorder._last_error == "Invalid buffered recording metadata"
        assert not recorder._in_flight_backings
        assert len(recorder._frame_pool) == 4  # Last pair remains owned by the preview.
    finally:
        for reader in recorder.readers.values():
            reader.close()
        for writer in writers:
            writer.close()


def test_automatic_recorder_reuses_frame_buffers_without_aliasing(tmp_path) -> None:
    from pipeline.recording.ipc import RecordingStreamWriter

    ipc_dir = tmp_path / "ipc"
    data_dir = tmp_path / "data"
    status_path = tmp_path / "recorder_status.json"
    ipc_dir.mkdir()
    data_dir.mkdir()
    writer_a = RecordingStreamWriter("A", ipc_dir=ipc_dir, max_width=64, max_height=48)
    writer_b = RecordingStreamWriter("B", ipc_dir=ipc_dir, max_width=64, max_height=48)
    policy = AutomaticRecordingPolicy(
        root=data_dir,
        background_fps=2.0,
        event_fps=15.0,
        background_chunk_seconds=60.0,
        event_chunk_seconds=60.0,
    )
    recorder = AutomaticRecorder(policy, ipc_dir=ipc_dir, status_path=status_path)
    recorder._last_health = RecorderHealthDecision(True, 15.0, ())
    recorder.latest_status = {
        "engine_run_id": "pool-test",
        "streams": {"A": {"fps": 30.0}, "B": {"fps": 30.0}},
        "health": {"recording_evidence": {}},
    }
    try:
        seen_buffers: set[int] = set()
        now = 1000.0
        for i in range(1, 300):
            frame_a = np.full((48, 64, 3), i % 251, dtype=np.uint8)
            frame_b = np.full((48, 64, 3), (i * 3) % 251, dtype=np.uint8)
            meta = {"request_token": i, "dispatch_id": f"d{i}", "engine_run_id": "pool-test"}
            writer_a.publish(frame_a, frame_index=i, captured_at_ns=i * 66_666_666, metadata=meta)
            writer_b.publish(frame_b, frame_index=i, captured_at_ns=i * 66_666_666, metadata=meta)
            recorder._source_request_token = i
            recorder.next_sample_at = now
            recorder._sample_if_due(now)
            for slot in ("A", "B"):
                backing = getattr(recorder.latest_previews[slot].frame, "base", None)
                assert isinstance(backing, bytearray)
                seen_buffers.add(id(backing))
            recorder._flush_pending(now)
            now += 1.0 / 15.0
        # 299 pairs = 598 frames read, but distinct backing buffers must stay bounded
        # near the lookback window + writer queue instead of growing linearly.
        assert len(seen_buffers) <= recorder._buffer_limit * 2 + 24
        assert len(recorder._frame_pool) > 0
    finally:
        recorder._flush_pending(now + 100.0, drain=True)
        recorder._close_session()
        for reader in recorder.readers.values():
            reader.close()
        writer_a.close(unlink=True)
        writer_b.close(unlink=True)


def test_drain_does_not_recycle_buffer_while_latest_previews_still_holds_it(tmp_path) -> None:
    from pipeline.recording.ipc import RecordingStreamWriter

    ipc_dir = tmp_path / "ipc"
    data_dir = tmp_path / "data"
    status_path = tmp_path / "recorder_status.json"
    ipc_dir.mkdir()
    data_dir.mkdir()
    writer_a = RecordingStreamWriter("A", ipc_dir=ipc_dir, max_width=64, max_height=48)
    writer_b = RecordingStreamWriter("B", ipc_dir=ipc_dir, max_width=64, max_height=48)
    policy = AutomaticRecordingPolicy(
        root=data_dir,
        background_fps=2.0,
        event_fps=15.0,
        background_chunk_seconds=60.0,
        event_chunk_seconds=60.0,
    )
    recorder = AutomaticRecorder(policy, ipc_dir=ipc_dir, status_path=status_path)
    recorder._last_health = RecorderHealthDecision(True, 15.0, ())
    recorder.latest_status = {
        "engine_run_id": "drain-owner-test",
        "streams": {"A": {"fps": 30.0}, "B": {"fps": 30.0}},
        "health": {"recording_evidence": {}},
    }
    try:
        frame_a = np.full((48, 64, 3), 77, dtype=np.uint8)
        frame_b = np.full((48, 64, 3), 88, dtype=np.uint8)
        meta = {"request_token": 1, "dispatch_id": "d1", "engine_run_id": "drain-owner-test"}
        writer_a.publish(frame_a, frame_index=1, captured_at_ns=66_666_666, metadata=meta)
        writer_b.publish(frame_b, frame_index=1, captured_at_ns=66_666_666, metadata=meta)
        recorder._source_request_token = 1
        recorder.next_sample_at = 1000.0
        recorder._sample_if_due(1000.0)
        held_a = recorder.latest_previews["A"].frame.base
        held_b = recorder.latest_previews["B"].frame.base
        assert isinstance(held_a, bytearray) and isinstance(held_b, bytearray)

        # Drain immediately while latest_previews still holds the same frames, then wait
        # for the writer thread to finish and fire on_pair_done.
        recorder._flush_pending(1000.0, drain=True)
        recorder._close_session()

        # Neither backing may be in the pool while latest_previews still references them.
        pooled_ids = {id(buf) for buf in recorder._frame_pool}
        assert id(held_a) not in pooled_ids
        assert id(held_b) not in pooled_ids

        # Clearing latest_previews releases both backings into the pool exactly once.
        recorder._clear_latest_previews()
        pooled_list = [id(buf) for buf in recorder._frame_pool]
        assert pooled_list.count(id(held_a)) == 1
        assert pooled_list.count(id(held_b)) == 1
    finally:
        for reader in recorder.readers.values():
            reader.close()
        writer_a.close(unlink=True)
        writer_b.close(unlink=True)
