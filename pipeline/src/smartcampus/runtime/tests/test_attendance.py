from __future__ import annotations

from dataclasses import replace
import sqlite3
import time

from smartcampus.passage.logic import MotionEvidence, PassageEvent
from smartcampus.runtime.attendance import AttendanceStore, read_attendance_events


def _evidence(
    role: str,
    state: str,
    timestamp_ms: float,
    *,
    track_id: int,
    label: str | None = None,
) -> MotionEvidence:
    return MotionEvidence(
        slot_id="A" if role == "inside" else "B",
        camera_role=role,  # type: ignore[arg-type]
        track_id=track_id,
        timestamp_ms=timestamp_ms,
        state=state,  # type: ignore[arg-type]
        confidence=0.92,
        doorway_position=0.5,
        identity_label=label,
        identity_confident=label is not None,
    )


def test_attendance_presence_is_throttled_but_side_changes_are_kept(tmp_path) -> None:
    path = tmp_path / "attendance.sqlite3"
    store = AttendanceStore(path, run_id="test-run")
    now_ms = time.monotonic() * 1000.0

    assert store.record_presence(
        label="Alice",
        camera_role="inside",
        track_id=7,
        timestamp_ms=now_ms,
        confidence=0.91,
    )
    assert not store.record_presence(
        label="Alice",
        camera_role="inside",
        track_id=7,
        timestamp_ms=now_ms + 500,
        confidence=0.92,
    )
    assert store.record_presence(
        label="Alice",
        camera_role="outside",
        track_id=9,
        timestamp_ms=now_ms + 1_000,
        confidence=0.93,
    )
    assert store.flush() == 2

    payload = read_attendance_events(path=path)
    assert [event["kind"] for event in payload["events"]] == ["seen_inside", "seen_outside"]
    assert {event["subject_id"] for event in payload["events"]} == {"known:Alice"}
    assert [event["track_id"] for event in payload["events"]] == [7, 9]


def test_attendance_rebases_current_run_after_wall_clock_correction(tmp_path, monkeypatch) -> None:
    path = tmp_path / "attendance.sqlite3"
    wall = [100_000.0]
    monotonic = [1_000.0]
    monkeypatch.setattr("smartcampus.runtime.attendance.time.time", lambda: wall[0])
    monkeypatch.setattr("smartcampus.runtime.attendance.time.monotonic", lambda: monotonic[0])
    store = AttendanceStore(path, run_id="test-run")

    assert store.record_presence(
        label="Alice",
        camera_role="inside",
        track_id=7,
        timestamp_ms=1_000_000.0,
        confidence=0.91,
    )
    assert store.flush() == 1
    assert read_attendance_events(path=path)["events"][0]["occurred_at"] == 100_000.0

    # Simulate NTP correcting the Jetson clock by 30 minutes while the engine
    # keeps running. The next flush rebases already-saved rows from monotonic
    # capture time, so old and new attendance stay on the same wall clock.
    wall[0] += 1_800.0
    assert store.flush() == 0
    assert read_attendance_events(path=path)["events"][0]["occurred_at"] == 101_800.0


def test_late_identity_relabels_anonymous_passage_in_place(tmp_path) -> None:
    path = tmp_path / "attendance.sqlite3"
    store = AttendanceStore(path, run_id="test-run")
    now_ms = time.monotonic() * 1000.0
    source = _evidence("outside", "approach_handoff", now_ms, track_id=3)
    arrival = _evidence("inside", "emerge_handoff", now_ms + 600, track_id=4)
    event = PassageEvent(
        event_id="passage-0",
        direction="entry",
        status="confirmed",
        timestamp_ms=now_ms + 600,
        identity_label=None,
        confidence=0.9,
        reason="matched timestamped handoff evidence",
        source=source,
        arrival=arrival,
    )

    assert not store.record_passage(event)
    named_arrival = replace(arrival, identity_label="Alice", identity_confident=True)
    assert store.record_passage(
        replace(event, identity_label="Alice", arrival=named_arrival)
    )
    assert store.flush() == 1

    events = read_attendance_events(path=path)["events"]
    assert len(events) == 1
    assert events[0]["kind"] == "entered"
    assert events[0]["subject_id"] == "known:Alice"
    assert events[0]["identity_label"] == "Alice"


def test_conflicting_face_evidence_removes_provisional_named_passage(tmp_path) -> None:
    path = tmp_path / "attendance.sqlite3"
    store = AttendanceStore(path, run_id="test-run")
    now_ms = time.monotonic() * 1000.0
    source = _evidence(
        "outside",
        "approach_handoff",
        now_ms,
        track_id=3,
        label="Alice",
    )
    arrival = _evidence("inside", "emerge_handoff", now_ms + 600, track_id=4)
    named = PassageEvent(
        event_id="passage-0",
        direction="entry",
        status="confirmed",
        timestamp_ms=now_ms + 600,
        identity_label="Alice",
        confidence=0.9,
        reason="matched timestamped handoff evidence",
        source=source,
        arrival=arrival,
    )

    assert store.record_passage(named)
    assert store.flush() == 1

    conflicting_arrival = replace(
        arrival,
        identity_label="Bob",
        identity_confident=True,
    )
    assert store.record_passage(
        replace(named, identity_label=None, arrival=conflicting_arrival)
    )
    assert store.flush() == 1
    assert read_attendance_events(path=path)["events"] == []


def test_anonymous_passages_never_enter_attendance(tmp_path) -> None:
    path = tmp_path / "attendance.sqlite3"
    store = AttendanceStore(path, run_id="test-run")
    now_ms = time.monotonic() * 1000.0
    entry = PassageEvent(
        event_id="passage-0",
        direction="entry",
        status="confirmed",
        timestamp_ms=now_ms,
        identity_label=None,
        confidence=0.9,
        reason="matched timestamped handoff evidence",
        source=_evidence("outside", "approach_handoff", now_ms - 500, track_id=1),
        arrival=_evidence("inside", "emerge_handoff", now_ms, track_id=2),
    )
    exit_event = PassageEvent(
        event_id="passage-1",
        direction="exit",
        status="confirmed",
        timestamp_ms=now_ms + 5_000,
        identity_label=None,
        confidence=0.88,
        reason="matched timestamped handoff evidence",
        source=_evidence("inside", "approach_handoff", now_ms + 4_500, track_id=8),
        arrival=_evidence("outside", "emerge_handoff", now_ms + 5_000, track_id=9),
    )

    assert not store.record_passage(entry)
    assert not store.record_passage(exit_event)
    assert store.flush() == 0
    assert read_attendance_events(path=path)["events"] == []


def test_legacy_anonymous_attendance_rows_are_removed_on_open(tmp_path) -> None:
    path = tmp_path / "attendance.sqlite3"
    AttendanceStore(path, run_id="first-run")
    with sqlite3.connect(path) as database:
        database.execute(
            """
            INSERT INTO attendance_events (
                event_id, occurred_at, monotonic_ms, kind, subject_id,
                identity_label, camera_role, confidence, certainty,
                passage_event_id, detail
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "legacy-unknown",
                time.time(),
                1000.0,
                "entered",
                "unknown:legacy",
                None,
                "inside",
                0.8,
                "confirmed",
                "passage-old",
                "legacy anonymous attendance",
            ),
        )
        database.commit()

    AttendanceStore(path, run_id="second-run")

    with sqlite3.connect(path) as database:
        remaining = database.execute(
            "SELECT COUNT(*) FROM attendance_events WHERE event_id = ?",
            ("legacy-unknown",),
        ).fetchone()[0]
    assert remaining == 0


def test_attendance_schema_adds_track_id_to_existing_database(tmp_path) -> None:
    path = tmp_path / "attendance.sqlite3"
    with sqlite3.connect(path) as database:
        database.execute(
            """
            CREATE TABLE attendance_events (
                event_id TEXT PRIMARY KEY,
                occurred_at REAL NOT NULL,
                monotonic_ms REAL,
                kind TEXT NOT NULL,
                subject_id TEXT NOT NULL,
                identity_label TEXT,
                camera_role TEXT,
                confidence REAL,
                certainty TEXT NOT NULL,
                passage_event_id TEXT,
                detail TEXT NOT NULL DEFAULT ''
            )
            """
        )
        database.execute("PRAGMA user_version=1")
        database.commit()

    store = AttendanceStore(path, run_id="migration-run")
    now_ms = time.monotonic() * 1000.0
    assert store.record_presence(
        label="Alice",
        camera_role="inside",
        track_id=42,
        timestamp_ms=now_ms,
        confidence=0.95,
    )
    assert store.flush() == 1

    with sqlite3.connect(path) as database:
        columns = {row[1] for row in database.execute("PRAGMA table_info(attendance_events)")}
        version = database.execute("PRAGMA user_version").fetchone()[0]
    assert "track_id" in columns
    assert version == 2
    assert read_attendance_events(path=path)["events"][0]["track_id"] == 42


def test_identity_rename_moves_saved_attendance_timeline(tmp_path) -> None:
    path = tmp_path / "attendance.sqlite3"
    store = AttendanceStore(path, run_id="test-run")
    store.record_presence(
        label="Alice",
        camera_role="inside",
        track_id=7,
        timestamp_ms=time.monotonic() * 1000.0,
        confidence=0.94,
    )
    store.flush()

    assert store.rename_identity("Alice", "Alicia") == 1
    events = read_attendance_events(path=path)["events"]
    assert len(events) == 1
    assert events[0]["subject_id"] == "known:Alicia"
    assert events[0]["identity_label"] == "Alicia"


def test_attendance_reader_can_return_only_recent_updates(tmp_path) -> None:
    path = tmp_path / "attendance.sqlite3"
    store = AttendanceStore(path, run_id="test-run")
    start_ms = time.monotonic() * 1000.0
    assert store.record_presence(
        label="Alice",
        camera_role="inside",
        track_id=7,
        timestamp_ms=start_ms,
        confidence=0.94,
    )
    assert store.record_presence(
        label="Alice",
        camera_role="inside",
        track_id=7,
        timestamp_ms=start_ms + 61_000.0,
        confidence=0.95,
    )
    store.flush()

    full = read_attendance_events(path=path)["events"]
    assert len(full) == 2
    cutoff = (float(full[0]["occurred_at"]) + float(full[1]["occurred_at"])) / 2.0

    recent = read_attendance_events(path=path, since_epoch=cutoff)["events"]
    assert len(recent) == 1
    assert recent[0]["event_id"] == full[1]["event_id"]


def test_attendance_reader_day_range_is_complete_beyond_legacy_limit(tmp_path) -> None:
    path = tmp_path / "attendance.sqlite3"
    AttendanceStore(path, run_id="test-run")
    start = 1_700_000_000.0
    rows = [
        (
            f"bulk:{index}",
            start + index,
            float(index * 1000),
            "seen_inside",
            "known:Alice",
            "Alice",
            "inside",
            index,
            0.9,
            "observed",
            None,
            "bulk",
        )
        for index in range(5001)
    ]
    with sqlite3.connect(path) as database:
        database.executemany(
            """
            INSERT INTO attendance_events (
                event_id, occurred_at, monotonic_ms, kind, subject_id,
                identity_label, camera_role, track_id, confidence, certainty,
                passage_event_id, detail
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        database.commit()

    payload = read_attendance_events(
        path=path,
        start_epoch=start,
        end_epoch=start + 86_400.0,
        limit=20_000,
    )

    assert payload["complete"] is True
    assert len(payload["events"]) == 5001
    assert payload["events"][0]["event_id"] == "bulk:0"
    assert payload["events"][-1]["event_id"] == "bulk:5000"


def test_attendance_reader_revision_changes_for_edit_and_delete(tmp_path) -> None:
    path = tmp_path / "attendance.sqlite3"
    AttendanceStore(path, run_id="test-run")
    start = 1_700_000_000.0
    with sqlite3.connect(path) as database:
        database.execute(
            """
            INSERT INTO attendance_events (
                event_id, occurred_at, monotonic_ms, kind, subject_id,
                identity_label, camera_role, track_id, confidence, certainty,
                passage_event_id, detail
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "edit:1", start + 10, 10_000.0, "entry_unconfirmed", "known:Alice",
                "Alice", "inside", 7, 0.9, "uncertain", None, "before",
            ),
        )
        database.commit()

    first = read_attendance_events(path=path, start_epoch=start, end_epoch=start + 100)
    with sqlite3.connect(path) as database:
        database.execute("UPDATE attendance_events SET detail = 'after' WHERE event_id = 'edit:1'")
        database.commit()
    edited = read_attendance_events(path=path, start_epoch=start, end_epoch=start + 100)
    with sqlite3.connect(path) as database:
        database.execute("DELETE FROM attendance_events WHERE event_id = 'edit:1'")
        database.commit()
    deleted = read_attendance_events(path=path, start_epoch=start, end_epoch=start + 100)

    assert first["revision"] != edited["revision"]
    assert edited["events"][0]["detail"] == "after"
    assert edited["revision"] != deleted["revision"]
    assert deleted["events"] == []


def test_attendance_reader_range_is_start_inclusive_end_exclusive(tmp_path) -> None:
    path = tmp_path / "attendance.sqlite3"
    AttendanceStore(path, run_id="test-run")
    start = 1_700_000_000.0
    with sqlite3.connect(path) as database:
        database.executemany(
            """
            INSERT INTO attendance_events (
                event_id, occurred_at, monotonic_ms, kind, subject_id,
                identity_label, camera_role, track_id, confidence, certainty,
                passage_event_id, detail
            ) VALUES (?, ?, ?, 'seen_inside', 'known:Alice', 'Alice', 'inside', 1, 0.9, 'observed', NULL, '')
            """,
            (
                ("before", start - 0.001, 1.0),
                ("start", start, 2.0),
                ("inside", start + 10.0, 3.0),
                ("end", start + 20.0, 4.0),
            ),
        )
        database.commit()

    payload = read_attendance_events(
        path=path,
        start_epoch=start,
        end_epoch=start + 20.0,
        limit=20_000,
    )

    assert [event["event_id"] for event in payload["events"]] == ["start", "inside"]


def test_attendance_reader_marks_truncated_legacy_query_incomplete(tmp_path) -> None:
    path = tmp_path / "attendance.sqlite3"
    AttendanceStore(path, run_id="test-run")
    with sqlite3.connect(path) as database:
        database.executemany(
            """
            INSERT INTO attendance_events (
                event_id, occurred_at, monotonic_ms, kind, subject_id,
                identity_label, camera_role, track_id, confidence, certainty,
                passage_event_id, detail
            ) VALUES (?, ?, ?, 'seen_inside', 'known:Alice', 'Alice', 'inside', 1, 0.9, 'observed', NULL, '')
            """,
            ((f"limited:{index}", float(index), float(index * 1000)) for index in range(4)),
        )
        database.commit()

    payload = read_attendance_events(path=path, limit=3)

    assert payload["complete"] is False
    assert [event["event_id"] for event in payload["events"]] == [
        "limited:1",
        "limited:2",
        "limited:3",
    ]
