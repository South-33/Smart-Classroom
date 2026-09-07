from __future__ import annotations

import json
from pathlib import Path
import time

import pytest
import numpy as np

from smartcampus.runtime.automatic_recording import (
    AutomaticRecorder,
    AutomaticRecordingPolicy,
    RecorderHealthDecision,
    RecorderHealthGate,
    RecordingRetention,
    RETENTION_BACKGROUND,
    RETENTION_CONTEXT,
    RETENTION_EVENT,
    _next_periodic_deadline,
    activity_from_status,
    recover_interrupted_sessions,
)
from smartcampus.runtime.recording_ipc import RecordingFrame
from smartcampus.runtime.recording_sessions import iter_recordings


def _policy(tmp_path: Path, **overrides):
    values = {
        "root": tmp_path,
        "background_budget_bytes": 10_000,
        "context_budget_bytes": 10_000,
        "event_budget_bytes": 10_000,
        "minimum_free_bytes": 0,
        "health_suspend_seconds": 5.0,
    }
    values.update(overrides)
    return AutomaticRecordingPolicy(**values)


def _status(*, tracks=False, pending=0, event=None, events=None, memory="healthy", rate=29.0, ring=0):
    return {
        "state": "running",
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
                "tracks": (
                    [{"track_id": 1, "pose_keypoints": [[1.0, 1.0, 0.9]]}]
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


def _session(root: Path, name: str, retention_class: str, started_at: str, size: int, *, state="complete"):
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
                },
            }
        ),
        encoding="utf-8",
    )
    return session


def test_periodic_deadline_stays_phase_aligned_and_skips_missed_slots():
    assert _next_periodic_deadline(0.0, 10.0, 0.1) == 10.1
    assert _next_periodic_deadline(10.1, 10.12, 0.1) == 10.2
    assert _next_periodic_deadline(10.2, 10.56, 0.1) == 10.6


def test_recorder_waits_for_real_deadlines_instead_of_polling_at_50hz(tmp_path, monkeypatch):
    recorder = AutomaticRecorder(
        _policy(tmp_path / "recordings"),
        ipc_dir=tmp_path / "ipc",
        status_path=tmp_path / "status.json",
    )
    monkeypatch.setattr("smartcampus.runtime.automatic_recording.time.monotonic", lambda: 10.0)
    recorder.next_status_poll_at = 10.2
    recorder.next_retention_at = 70.0
    recorder.next_state_publish_at = 11.0

    assert recorder._seconds_until_next_work() == pytest.approx(0.2)

    recorder.recorder = object()  # only presence matters for scheduling
    recorder._effective_fps = 2.0
    recorder.next_sample_at = 10.05
    assert recorder._seconds_until_next_work() == pytest.approx(0.05)

    # An overdue recording slot is waiting for a paired A/B source, so it
    # must retry promptly instead of sleeping until a later status deadline.
    recorder.next_sample_at = 9.99
    assert recorder._seconds_until_next_work() == pytest.approx(0.01)


def test_activity_promotes_doorway_people_pending_and_new_passage_events():
    active, reasons, event_ids = activity_from_status(_status(tracks=True))
    assert active
    assert reasons == ("doorway_person",)
    assert event_ids == ()


def test_activity_consumes_the_recent_event_ring_not_only_last_event():
    first = {"event_id": "passage:run-a:1", "revision": 1, "status": "confirmed"}
    second = {"event_id": "passage:run-a:2", "revision": 1, "status": "expired"}
    status = _status(event=second, events=[first, second])

    active, reasons, event_ids = activity_from_status(status, seen_event_ids=set())

    assert active
    assert reasons == ("passage_confirmed", "passage_expired")
    assert event_ids == ("passage:run-a:1", "passage:run-a:2")


def test_status_poll_updates_a_seen_event_when_revision_advances(tmp_path, monkeypatch):
    recorder = AutomaticRecorder(
        _policy(tmp_path / "recordings"),
        ipc_dir=tmp_path / "ipc",
        status_path=tmp_path / "status.json",
    )
    event_id = "passage:run-a:3"
    recorder.engine_run_id = "run-a"
    recorder.event_ids.add(event_id)
    recorder.seen_event_ids.add(event_id)
    recorder.event_details[event_id] = {
        "event_id": event_id,
        "revision": 1,
        "status": "confirmed",
        "identity_label": None,
    }
    revised = {
        "event_id": event_id,
        "revision": 2,
        "status": "confirmed",
        "identity_label": "Alice",
    }
    status = _status(event=revised, events=[revised])
    status["engine_run_id"] = "run-a"
    monkeypatch.setattr(
        "smartcampus.runtime.automatic_recording.read_status",
        lambda **_kwargs: status,
    )

    recorder._poll_status(10.0)

    assert recorder.event_details[event_id]["revision"] == 2
    assert recorder.event_details[event_id]["identity_label"] == "Alice"

    far = _status()
    far["streams"]["A"]["tracks"] = [{"track_id": 1, "pose_keypoints": None}]
    assert activity_from_status(far) == (False, (), ())

    outside_walk_by = _status()
    outside_walk_by["streams"]["B"]["tracks"] = [
        {"track_id": 2, "pose_keypoints": [[1.0, 1.0, 0.9]]}
    ]
    assert activity_from_status(outside_walk_by) == (False, (), ())

    outside_near_door = _status()
    outside_near_door["streams"]["B"]["tracks"] = [
        {"track_id": 2, "doorway_recording_relevant": True}
    ]
    assert activity_from_status(outside_near_door) == (True, ("doorway_person",), ())

    active, reasons, event_ids = activity_from_status(_status(pending=1))
    assert active
    assert reasons == ("passage_pending",)
    assert event_ids == ()

    confirmed = {"event_id": "passage-6", "status": "confirmed", "identity_label": None}
    active, reasons, event_ids = activity_from_status(_status(event=confirmed), seen_event_ids=set())
    assert active
    assert reasons == ("passage_confirmed",)
    assert event_ids == ("passage-6",)

    event = {"event_id": "passage-7", "status": "expired"}
    active, reasons, event_ids = activity_from_status(_status(event=event), seen_event_ids=set())
    assert active
    assert reasons == ("passage_expired",)
    assert event_ids == ("passage-7",)

    active, reasons, event_ids = activity_from_status(
        _status(event=event), seen_event_ids={"passage-7"}
    )
    assert not active
    assert reasons == ()
    assert event_ids == ()


def test_status_poll_does_not_attach_new_passage_seen_during_health_gap(tmp_path, monkeypatch):
    recorder = AutomaticRecorder(
        _policy(tmp_path / "recordings"),
        ipc_dir=tmp_path / "ipc",
        status_path=tmp_path / "status.json",
    )
    recorder.engine_run_id = "run-a"
    event = {
        "event_id": "passage:run-a:gap",
        "revision": 1,
        "status": "confirmed",
        "direction": "exit",
    }
    unhealthy = _status(event=event, events=[event], memory="critical")
    unhealthy["engine_run_id"] = "run-a"
    monkeypatch.setattr(
        "smartcampus.runtime.automatic_recording.read_status",
        lambda **_kwargs: unhealthy,
    )

    recorder._poll_status(10.0)

    assert "passage:run-a:gap" in recorder.seen_event_ids
    assert recorder.event_ids == set()
    assert recorder.event_details == {}
    assert recorder.event_reasons == set()
    assert recorder.event_until == 0.0

    healthy = _status(event=event, events=[event])
    healthy["engine_run_id"] = "run-a"
    monkeypatch.setattr(
        "smartcampus.runtime.automatic_recording.read_status",
        lambda **_kwargs: healthy,
    )
    recorder._poll_status(20.0)

    assert recorder.event_ids == set()
    assert recorder.event_details == {}
    assert recorder.event_reasons == set()
    assert recorder.event_until == 0.0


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
                "tracks": [{"track_id": 7 if slot == "A" else 8}],
            },
        )
        for slot in ("A", "B")
    }
    # Deliberately stale status frame indices must no longer erase the exact
    # metadata carried atomically with the recording frame.
    status = _status()
    status["streams"]["A"]["frame_index"] = 3
    status["streams"]["B"]["frame_index"] = 4
    status["passage"].update(
        {
            "run_id": "run-a",
            "mode": "v30_personvit",
            "candidate_id": "candidate-v30",
            "event_history_total": 7,
            "events": [
                {"event_id": "passage:run-a:6", "revision": 1, "status": "confirmed"}
            ],
        }
    )

    payload = recorder._track_metadata(status)

    assert payload["A"]["matched"] is True
    assert payload["B"]["matched"] is True
    assert payload["A"]["frame_index"] == 123
    assert payload["A"]["tracks"][0]["track_id"] == 7
    assert payload["B"]["tracks"][0]["track_id"] == 8
    assert payload["passage"] == {
        "pending": 0,
        "run_id": "run-a",
        "mode": "v30_personvit",
        "candidate_id": "candidate-v30",
        "event_history_total": 7,
        "events": [
            {"event_id": "passage:run-a:6", "revision": 1, "status": "confirmed"}
        ],
        "last_event": None,
    }


def test_event_metadata_keeps_final_linked_passage_facts(tmp_path):
    recorder = AutomaticRecorder(
        _policy(tmp_path / "recordings"),
        ipc_dir=tmp_path / "ipc",
        status_path=tmp_path / "status.json",
    )
    recorder.event_ids = {"passage-7"}
    recorder.event_details = {
        "passage-7": {
            "event_id": "passage-7",
            "direction": "entry",
            "status": "confirmed",
            "identity_label": "Alice",
        }
    }

    metadata = recorder._event_link_metadata(RETENTION_EVENT)

    assert metadata["linked_event_ids"] == ["passage-7"]
    assert metadata["linked_events"][0]["identity_label"] == "Alice"


def test_source_sequences_commit_only_after_pair_is_accepted(tmp_path):
    recorder = AutomaticRecorder(
        _policy(tmp_path / "recordings"),
        ipc_dir=tmp_path / "ipc",
        status_path=tmp_path / "status.json",
    )

    def frame(slot: str, sequence: int) -> RecordingFrame:
        return RecordingFrame(
            slot_id=slot,
            sequence=sequence,
            frame_index=sequence,
            captured_at_ns=1_000,
            published_at_ns=time.monotonic_ns(),
            frame=np.zeros((24, 32, 3), dtype=np.uint8),
            metadata={"source_frame_size": [32, 24], "tracks": []},
        )

    class Reader:
        def __init__(self, item: RecordingFrame) -> None:
            self.item = item

        def read(self, *, after_sequence=None):
            return None if after_sequence == self.item.sequence else self.item

    class Writer:
        def __init__(self) -> None:
            self.accept = False
            self.error = None
            self.dropped_pairs = 0
            self.written_pairs = 0

        def submit(self, *_args, **_kwargs):
            if self.accept:
                self.written_pairs += 1
                return True
            return False

    writer = Writer()
    recorder.readers = {"A": Reader(frame("A", 2)), "B": Reader(frame("B", 4))}
    recorder.recorder = writer  # type: ignore[assignment]
    recorder._effective_fps = 15.0

    recorder._sample_if_due(1.0)
    assert recorder.sequences == {"A": None, "B": None}

    writer.accept = True
    recorder._sample_if_due(1.1)
    assert recorder.sequences == {"A": 2, "B": 4}


def test_recorder_waits_until_both_slots_share_one_engine_dispatch(tmp_path):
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

    recorder._sample_if_due(1.0)
    assert writer.written_pairs == 0
    assert recorder.sequences == {"A": None, "B": None}

    reader_b.item = frame("B", 6, "run-a:10")
    recorder._sample_if_due(1.01)
    assert writer.written_pairs == 1
    assert recorder.sequences == {"A": 2, "B": 6}


def test_retention_enforcement_sizes_each_session_once(tmp_path, monkeypatch):
    _session(
        tmp_path,
        "background",
        RETENTION_BACKGROUND,
        "2026-01-01T00:00:00+00:00",
        1_000,
    )
    _session(
        tmp_path,
        "event",
        RETENTION_EVENT,
        "2026-01-02T00:00:00+00:00",
        2_000,
    )
    from smartcampus.runtime import automatic_recording

    original = automatic_recording._directory_size
    calls: list[Path] = []

    def counted(path: Path) -> int:
        calls.append(path)
        return original(path)

    monkeypatch.setattr(automatic_recording, "_directory_size", counted)
    result = RecordingRetention(_policy(tmp_path)).enforce()

    assert len(calls) == 2
    assert result["counts"] == {
        RETENTION_BACKGROUND: 1,
        RETENTION_CONTEXT: 0,
        RETENTION_EVENT: 1,
    }


def test_recording_iteration_loads_manifests_lazily(tmp_path, monkeypatch):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    for session_dir in (first, second):
        (session_dir / "manifest.json").write_text("{}", encoding="utf-8")

    from smartcampus.runtime import recording_sessions

    original = recording_sessions.load_manifest
    calls: list[Path] = []

    def counted(session_dir: Path):
        calls.append(session_dir)
        return original(session_dir)

    monkeypatch.setattr(recording_sessions, "load_manifest", counted)
    recordings = iter_recordings(tmp_path)

    assert calls == []
    next(recordings)
    assert len(calls) == 1
    list(recordings)
    assert len(calls) == 2


def test_retention_deletes_old_background_before_protected_classes(tmp_path):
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
    retention = RecordingRetention(
        _policy(
            tmp_path,
            background_budget_bytes=9_000,
            context_budget_bytes=9_000,
            event_budget_bytes=9_000,
        )
    )
    result = retention.enforce()

    assert not old_background.exists()
    assert new_background.exists()
    assert context.exists()
    assert event.exists()
    assert "old-background" in result["deleted"]


def test_retention_never_deletes_an_active_session_for_budget(tmp_path):
    active = _session(
        tmp_path,
        "active",
        RETENTION_BACKGROUND,
        "2026-01-01T00:00:00+00:00",
        20_000,
        state="recording",
    )
    retention = RecordingRetention(
        _policy(tmp_path, background_budget_bytes=1)
    )
    retention.enforce()
    assert active.exists()


def test_event_promotes_recent_context_without_attaching_later_passages_to_old_footage(tmp_path):
    policy = _policy(tmp_path / "recordings")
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

    recorder.event_reasons.add("doorway_person")
    recorder._enter_event(70.0)
    event = recorder.current_session
    assert first is not None and second is not None and third is not None and event is not None
    assert load_json(first)["metadata"]["retention_class"] == RETENTION_BACKGROUND
    assert load_json(second)["metadata"]["retention_class"] == RETENTION_BACKGROUND
    assert load_json(third)["metadata"]["retention_class"] == RETENTION_CONTEXT

    recorder.event_ids.add("passage-9")
    recorder.event_reasons.add("passage_confirmed")
    recorder._enter_background(85.0)

    context_metadata = load_json(third)["metadata"]
    assert context_metadata["linked_event_ids"] == []
    assert context_metadata["event_group_id"] == load_json(event)["metadata"]["event_group_id"]
    event_metadata = load_json(event)["metadata"]
    assert event_metadata["linked_event_ids"] == ["passage-9"]
    assert "passage_confirmed" in event_metadata["trigger_reasons"]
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

    recorder._service_mode(60.0)

    assert recorder.mode == "event"
    assert recorder.current_session is not None
    assert recorder.current_session != first
    assert recorder._event_group_id == "event-group"
    recorder._close_session()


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
    recorder.event_reasons.add("doorway_person")
    recorder._enter_event(10.0)
    first_event = recorder.current_session
    group_id = recorder._event_group_id

    recorder._rotate_event(70.0)
    second_event = recorder.current_session
    recorder.event_ids.add("passage-9")
    recorder.event_reasons.add("passage_confirmed")
    recorder._enter_background(80.0)

    assert first_event is not None and second_event is not None and group_id is not None
    first_metadata = load_json(first_event)["metadata"]
    second_metadata = load_json(second_event)["metadata"]
    assert first_metadata["event_group_id"] == group_id
    assert second_metadata["event_group_id"] == group_id
    assert first_metadata["linked_event_ids"] == []
    assert second_metadata["linked_event_ids"] == ["passage-9"]
    assert "passage_confirmed" in second_metadata["trigger_reasons"]
    recorder._close_session()


def test_passage_seen_during_health_gap_does_not_relabel_old_event_video(tmp_path):
    recorder = AutomaticRecorder(
        _policy(tmp_path / "recordings"),
        ipc_dir=tmp_path / "ipc",
        status_path=tmp_path / "status.json",
    )
    recorder.latest_status = _status()
    recorder.mode = "event"
    recorder.event_until = 20.0
    recorder._event_group_id = "event-group"
    recorder._start_session(0.0, RETENTION_EVENT, fps=15.0)
    old_video = recorder.current_session
    assert old_video is not None

    recorder._last_health = RecorderHealthDecision(False, 0.0, ("camera_ring_backpressure",))
    recorder._service_mode(2.0)
    assert recorder.current_session is None

    # A passage can arrive while recording is suspended. It belongs in the
    # attendance journal, but there is no video for it and it must not be
    # retroactively attached to the clip that ended before the passage.
    recorder.event_ids.add("passage-gap")
    recorder.event_details["passage-gap"] = {
        "event_id": "passage-gap",
        "direction": "entry",
        "status": "confirmed",
    }
    recorder.event_reasons.add("passage_confirmed")
    recorder._last_health = RecorderHealthDecision(True, 15.0, ())
    recorder.event_until = 0.0
    recorder._service_mode(40.0)

    metadata = load_json(old_video)["metadata"]
    assert metadata["linked_event_ids"] == []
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
    assert recovered["review_summary"]["version"] == 3
