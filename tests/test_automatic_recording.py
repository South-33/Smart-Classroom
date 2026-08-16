from __future__ import annotations

import json
from pathlib import Path

from smartcampus.edge.automatic_recording import (
    AutomaticRecorder,
    AutomaticRecordingPolicy,
    RecorderHealthGate,
    RecordingRetention,
    RETENTION_BACKGROUND,
    RETENTION_CONTEXT,
    RETENTION_EVENT,
    activity_from_status,
    recover_interrupted_sessions,
)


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


def _status(*, tracks=False, pending=0, event=None, memory="healthy", rate=29.0, ring=0):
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
                "processed": {"current_2s": rate},
                "capture_health": {"ring_no_free_slots": ring},
                "tracks": ([{"track_id": 1}] if tracks and slot == "A" else []),
            }
            for slot in ("A", "B")
        },
        "passage": {
            "pending": pending,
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


def test_activity_promotes_people_pending_and_new_passage_events():
    active, reasons, event_ids = activity_from_status(_status(tracks=True))
    assert active
    assert reasons == ("person_present",)
    assert event_ids == ()

    active, reasons, event_ids = activity_from_status(_status(pending=1))
    assert active
    assert reasons == ("passage_pending",)
    assert event_ids == ()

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


def test_health_gate_requires_sustained_low_throughput(tmp_path):
    gate = RecorderHealthGate(_policy(tmp_path))
    assert gate.evaluate(_status(rate=25.0), now=1.0).allowed
    assert gate.evaluate(_status(rate=25.0), now=2.0).allowed
    third = gate.evaluate(_status(rate=25.0), now=3.0)
    assert not third.allowed
    assert third.reasons == ("engine_throughput_low",)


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


def test_event_promotes_recent_context_and_backfills_final_passage_id(tmp_path):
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

    recorder.event_reasons.add("person_present")
    recorder._enter_event(70.0)
    event = recorder.current_session
    assert first is not None and second is not None and third is not None and event is not None
    assert load_json(first)["metadata"]["retention_class"] == RETENTION_BACKGROUND
    assert load_json(second)["metadata"]["retention_class"] == RETENTION_CONTEXT
    assert load_json(third)["metadata"]["retention_class"] == RETENTION_CONTEXT

    recorder.event_ids.add("passage-9")
    recorder.event_reasons.add("passage_confirmed")
    recorder._enter_background(85.0)

    for path in (second, third, event):
        metadata = load_json(path)["metadata"]
        assert metadata["linked_event_ids"] == ["passage-9"]
        assert "passage_confirmed" in metadata["trigger_reasons"]
    recorder._close_session()


def load_json(session_dir: Path):
    return json.loads((session_dir / "manifest.json").read_text(encoding="utf-8"))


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
