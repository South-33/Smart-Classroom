from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import sqlite3
import time

import pytest

from pipeline.attendance.calendar import AttendanceCalendar, annotate_visits
from pipeline.attendance.store import (
    AttendanceStore,
    merge_attendance_evidence,
    read_attendance_journal_day,
    read_attendance_events,
    read_attendance_day,
    set_manual_passage_correction,
)
from pipeline.recording.library import RecordingLibrary


def _event(kind: str, occurred_at: float, *, event_id: str, passage_id: str | None = None) -> dict:
    return {
        "event_id": event_id,
        "occurred_at": occurred_at,
        "kind": kind,
        "subject_id": "known:Alice",
        "identity_label": "Alice",
        "passage_event_id": passage_id,
    }


def test_attendance_merge_keeps_journal_facts_and_fills_recording_gaps() -> None:
    journal = [
        _event("entered", 100.0, event_id="journal:p1", passage_id="p1"),
        _event("seen_inside", 200.0, event_id="journal:inside"),
    ]
    recording = [
        _event("entered", 101.0, event_id="recording:p1", passage_id="p1"),
        _event("seen_inside", 201.0, event_id="recording:duplicate"),
        _event("exited", 700.0, event_id="recording:p2", passage_id="p2"),
        _event("seen_inside", 1900.0, event_id="recording:inside"),
    ]
    assert merge_attendance_evidence(journal, recording) == journal + recording[2:]
    assert merge_attendance_evidence([], recording) == recording
    stale = {**recording[0], "identity_label": "Stale"}
    assert merge_attendance_evidence(journal, [stale, *recording, *recording]) == journal + recording[2:]


def test_day_query_keeps_journal_without_footage_and_reports_unavailable_sources(tmp_path) -> None:
    path = tmp_path / "attendance.sqlite3"
    store = AttendanceStore(path, run_id="day-query")
    store.record_presence(
        label="Alice", camera_role="inside", track_id=1,
        timestamp_ms=time.monotonic() * 1000, confidence=0.9,
    )
    store.flush()
    recordings = RecordingLibrary(root=tmp_path / "missing-archive")
    day = time.strftime("%Y-%m-%d")
    payload = asyncio.run(read_attendance_day(day, path=path, recordings=recordings))
    assert payload["available"] and payload["journal_complete"]
    assert not payload["recording_available"]
    assert payload["events"][0]["identity_label"] == "Alice"
    assert "recording_session_id" not in payload["events"][0]

    path.write_bytes(b"unreadable journal")
    payload = asyncio.run(read_attendance_day(day, path=path, recordings=recordings))
    assert not payload["available"] and not payload["journal_complete"]
    assert payload["error"] and payload["events"] == []

    (tmp_path / "missing-archive").mkdir()
    payload = asyncio.run(read_attendance_day(day, path=path, recordings=recordings))
    assert payload["available"] and payload["recording_available"]
    assert not payload["journal_available"] and not payload["journal_complete"]
    assert "error" not in payload


def test_empty_complete_journal_still_recovers_recording_history(tmp_path, monkeypatch) -> None:
    path = tmp_path / "attendance.sqlite3"
    AttendanceStore(path, run_id="empty-journal")
    recordings_root = tmp_path / "recordings"
    recordings_root.mkdir()
    recordings = RecordingLibrary(root=recordings_root)
    recovered = {
        "event_id": "recording:old-entry",
        "occurred_at": time.time(),
        "kind": "entered",
        "subject_id": "known:Alice",
        "identity_label": "Alice",
        "passage_event_id": "old-entry",
    }
    monkeypatch.setattr(
        recordings,
        "attendance_evidence",
        lambda _day: {
            "available": True,
            "events": [recovered],
            "presence_events": [],
            "movement_summary": {"entries": 1, "exits": 0, "needs_review": 0},
            "review_events": [],
        },
    )

    payload = asyncio.run(
        read_attendance_day(
            time.strftime("%Y-%m-%d"),
            path=path,
            recordings=recordings,
        )
    )

    assert payload["journal_complete"] is True
    assert payload["events"] == [recovered]


def test_confirmed_manual_correction_survives_footage_deletion(tmp_path) -> None:
    path = tmp_path / "attendance.sqlite3"
    now = time.time()
    set_manual_passage_correction(
        path=path,
        passage_event_id="passage-1",
        identity_label="Bob",
        occurred_at=now,
        direction="entry",
        status="confirmed",
        camera_role="inside_cam",
        confidence=0.91,
    )
    recordings = RecordingLibrary(root=tmp_path / "missing-archive")

    payload = asyncio.run(
        read_attendance_day(
            time.strftime("%Y-%m-%d", time.localtime(now)),
            path=path,
            recordings=recordings,
        )
    )

    assert len(payload["events"]) == 1
    assert payload["events"][0]["passage_event_id"] == "passage-1"
    assert payload["events"][0]["identity_label"] == "Bob"
    assert payload["events"][0]["certainty"] == "manual"
    assert payload["events"][0]["historical_source"] == "recording_manual"


def test_unconfirmed_manual_correction_does_not_invent_attendance(tmp_path) -> None:
    path = tmp_path / "attendance.sqlite3"
    now = time.time()
    set_manual_passage_correction(
        path=path,
        passage_event_id="passage-review",
        identity_label="Bob",
        occurred_at=now,
        direction="entry",
        status="review",
        camera_role="inside_cam",
        confidence=0.61,
    )
    recordings = RecordingLibrary(root=tmp_path / "missing-archive")

    payload = asyncio.run(
        read_attendance_day(
            time.strftime("%Y-%m-%d", time.localtime(now)),
            path=path,
            recordings=recordings,
        )
    )

    assert payload["events"] == []


def test_journal_day_applies_confirmed_corrections_without_recording_owner(tmp_path) -> None:
    path = tmp_path / "attendance.sqlite3"
    AttendanceStore(path, run_id="journal-only")
    occurred_at = datetime(2026, 10, 8, 1, 0, tzinfo=timezone.utc).timestamp()
    set_manual_passage_correction(
        path=path,
        passage_event_id="passage-manual",
        identity_label="Alice",
        occurred_at=occurred_at,
        direction="entry",
        status="confirmed",
        camera_role="inside_cam",
        confidence=0.93,
    )

    payload = read_attendance_journal_day("2026-10-08", path=path)

    assert payload["available"] is True
    assert payload["complete"] is True
    assert [(event["identity_label"], event["kind"]) for event in payload["events"]] == [
        ("Alice", "entered")
    ]
    archive = tmp_path / "archive"
    archive.mkdir()
    calendar = AttendanceCalendar(RecordingLibrary(root=archive), path, tmp_path / "cache")
    assert calendar.month("2026-10")["days"] == [{"date": "2026-10-08", "labels": ["Alice"]}]
    set_manual_passage_correction(
        path=path, passage_event_id="passage-manual", identity_label=None,
        occurred_at=None, direction=None, status=None, camera_role=None, confidence=None,
    )
    assert calendar.month("2026-10")["days"] == []


def test_journal_day_rejects_invalid_date_without_touching_recordings(tmp_path) -> None:
    path = tmp_path / "attendance.sqlite3"
    AttendanceStore(path, run_id="journal-only")

    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        read_attendance_journal_day("2026-10-8", path=path)


def test_site_day_is_phnom_penh_for_python_and_sqlite_calendar(tmp_path) -> None:
    start, end = RecordingLibrary.day_bounds("2026-10-08")
    assert start == datetime(2026, 10, 7, 17, 0, tzinfo=timezone.utc).timestamp()
    assert end == datetime(2026, 10, 8, 17, 0, tzinfo=timezone.utc).timestamp()

    path = tmp_path / "attendance.sqlite3"
    AttendanceStore(path, run_id="site-day")
    before_midnight = datetime(2026, 10, 7, 16, 59, tzinfo=timezone.utc).timestamp()
    after_midnight = datetime(2026, 10, 7, 17, 1, tzinfo=timezone.utc).timestamp()
    with sqlite3.connect(path) as database:
        database.executemany(
            """
            INSERT INTO attendance_events (
                event_id, occurred_at, monotonic_ms, kind, subject_id,
                identity_label, camera_role, track_id, confidence, certainty,
                passage_event_id, detail
            ) VALUES (?, ?, NULL, 'entered', ?, ?, 'inside', 1, 0.9, 'confirmed', NULL, '')
            """,
            (
                ("before-midnight", before_midnight, "known:Alice", "Alice"),
                ("after-midnight", after_midnight, "known:Bob", "Bob"),
            ),
        )
        database.commit()
    recordings_root = tmp_path / "recordings"
    recordings_root.mkdir()
    calendar = AttendanceCalendar(
        RecordingLibrary(root=recordings_root),
        path,
        tmp_path / "calendar-cache",
    )

    payload = calendar.month("2026-10")
    days = {item["date"]: item["labels"] for item in payload["days"]}
    assert days["2026-10-07"] == ["Alice"]
    assert days["2026-10-08"] == ["Bob"]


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


def test_confirmed_named_passage_is_persisted_as_attendance(tmp_path) -> None:
    path = tmp_path / "attendance.sqlite3"
    store = AttendanceStore(path, run_id="test-run")
    now_ms = time.monotonic() * 1000.0
    event = {
        "event_id": "passage:test-run:4",
        "direction": "entry",
        "status": "confirmed",
        "timestamp_ms": now_ms,
        "identity_label": "Visal",
        "identity_confidence": 0.87,
        "confidence": 0.71,
        "source": {
            "slot_id": "B",
            "camera_role": "outside",
            "track_id": 7,
            "timestamp_ms": now_ms - 300,
        },
        "arrival": {
            "slot_id": "A",
            "camera_role": "inside",
            "track_id": 12,
            "timestamp_ms": now_ms + 200,
        },
    }

    assert store.record_passage(event)
    assert not store.record_passage(event)
    assert store.flush() == 1

    [saved] = read_attendance_events(path=path)["events"]
    assert saved["event_id"] == event["event_id"]
    assert saved["passage_event_id"] == event["event_id"]
    assert saved["kind"] == "entered"
    assert saved["identity_label"] == "Visal"
    assert saved["camera_role"] == "inside"
    assert saved["track_id"] == 12
    assert saved["confidence"] == pytest.approx(0.87)


def test_attendance_rebases_current_run_after_wall_clock_correction(tmp_path, monkeypatch) -> None:
    path = tmp_path / "attendance.sqlite3"
    wall = [100_000.0]
    monotonic = [1_000.0]
    monkeypatch.setattr("pipeline.attendance.store.time.time", lambda: wall[0])
    monkeypatch.setattr("pipeline.attendance.store.time.monotonic", lambda: monotonic[0])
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

    wall[0] += 1_800.0
    assert store.flush() == 0
    assert read_attendance_events(path=path)["events"][0]["occurred_at"] == 101_800.0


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
        correction_columns = {
            row[1] for row in database.execute("PRAGMA table_info(attendance_corrections)")
        }
        version = database.execute("PRAGMA user_version").fetchone()[0]
    assert "track_id" in columns
    assert "passage_event_id" in correction_columns
    assert version == 3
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


def test_history_counts_distinct_campus_days_and_only_completed_stays(tmp_path) -> None:
    path = tmp_path / "journal.sqlite"
    AttendanceStore(path)
    start, _ = RecordingLibrary.day_bounds("2026-10-01")
    events = [
        (-60, "entered"), (30, "exited"), (90, "entered"), (120, "entered"),
        (240, "exited"), (270, "seen_inside"), (360, "entered"), (420, "exited"),
        (430, "entered"), (86400, "seen_inside"),
    ]
    with sqlite3.connect(path) as db:
        db.executemany("""
            INSERT INTO attendance_events (
                event_id, occurred_at, monotonic_ms, kind, subject_id, identity_label,
                camera_role, track_id, confidence, certainty, passage_event_id, detail
            ) VALUES (?, ?, NULL, ?, 'known:Alice', 'Alice', 'inside', 1, 0.9, 'confirmed', NULL, '')
        """, [(str(i), start + offset, kind) for i, (offset, kind) in enumerate(events)])
    cal = AttendanceCalendar(RecordingLibrary(root=tmp_path / "missing"), path, tmp_path / "cache")
    result = cal.history("2026-01-01", "2026-12-31", journal_only=True)
    assert result["available"] and "warning" not in result
    assert result["rows"] == [
        dict(date="2026-10-02", label="Alice", first_entry=start + 86400, last_exit=None,
             seconds=None, visits=0, unpaired=1),
        dict(date="2026-10-01", label="Alice", first_entry=start + 90, last_exit=start + 420,
             seconds=180, visits=2, unpaired=4),
        dict(date="2026-09-30", label="Alice", first_entry=start - 60, last_exit=None,
             seconds=None, visits=0, unpaired=1),
    ]
    partial = cal.history("2026-10-01", "2026-10-01")
    assert partial["warning"] and partial["rows"] == [result["rows"][1]]
    daily = read_attendance_journal_day("2026-10-01", path=path)["events"]
    annotate_visits(daily)
    assert sorted(event["visit_seconds"] for event in daily if "visit_seconds" in event) == [60, 120]
    assert all(event["kind"] == "exited" for event in daily if "visit_seconds" in event)
    assert not cal.history("2026-10-03", "2026-10-03")["available"]
    for first, last in [("2026-10-02", "2026-10-01"), ("2026-01-01", "2027-01-02"), ("bad", "2026-01-01")]:
        with pytest.raises(ValueError):
            cal.history(first, last)


def test_history_counts_seen_inside_presence_and_ignores_outside_only_days(tmp_path) -> None:
    path = tmp_path / "journal.sqlite"
    AttendanceStore(path)
    d1, _ = RecordingLibrary.day_bounds("2026-10-06")
    d2, _ = RecordingLibrary.day_bounds("2026-10-07")
    d3, _ = RecordingLibrary.day_bounds("2026-10-08")
    d4, _ = RecordingLibrary.day_bounds("2026-10-09")
    rows = [
        # Day 1: missed entry + missed exit, recognized inside then outside -> complete stay
        ("1", d1 + 10, "seen_outside", "Phanith"),
        ("2", d1 + 20, "seen_inside", "Phanith"),
        ("3", d1 + 25, "seen_outside", "Phanith"),  # doorway overlap (<15s) must not close stay
        ("4", d1 + 600, "seen_inside", "Phanith"),
        ("5", d1 + 3620, "seen_outside", "Phanith"),
        # Day 2: confirmed entry + missed exit (seen_outside closes stay)
        ("6", d2 + 100, "entered", "Phanith"),
        ("7", d2 + 1900, "seen_outside", "Phanith"),
        # Day 3: missed entry (seen_inside) + confirmed exit
        ("8", d3 + 200, "seen_inside", "Phanith"),
        ("9", d3 + 2000, "exited", "Phanith"),
        # Day 4: outside-only hallway passby -> must NOT count as attended
        ("10", d4 + 300, "seen_outside", "Phanith"),
        ("11", d4 + 900, "seen_outside", "Phanith"),
    ]
    with sqlite3.connect(path) as db:
        db.executemany(
            """
            INSERT INTO attendance_events (
                event_id, occurred_at, monotonic_ms, kind, subject_id, identity_label,
                camera_role, track_id, confidence, certainty, passage_event_id, detail
            ) VALUES (?, ?, NULL, ?, 'known:Phanith', ?, 'inside', 1, 0.7, 'observed', NULL, '')
            """,
            [(eid, ts, kind, label) for eid, ts, kind, label in rows],
        )
    cal = AttendanceCalendar(RecordingLibrary(root=tmp_path / "missing"), path, tmp_path / "cache")
    result = cal.history("2026-10-01", "2026-10-31", journal_only=True)
    assert result["rows"] == [
        dict(date="2026-10-08", label="Phanith", first_entry=d3 + 200, last_exit=d3 + 2000,
             visits=1, seconds=1800, unpaired=0),
        dict(date="2026-10-07", label="Phanith", first_entry=d2 + 100, last_exit=d2 + 1900,
             visits=1, seconds=1800, unpaired=0),
        dict(date="2026-10-06", label="Phanith", first_entry=d1 + 20, last_exit=d1 + 3620,
             visits=1, seconds=3600, unpaired=0),
    ]
    month = cal.month("2026-10")
    assert [item["date"] for item in month["days"]] == ["2026-10-06", "2026-10-07", "2026-10-08"]


def test_stay_does_not_double_count_same_timestamp_exit() -> None:
    from pipeline.attendance.calendar import _stay

    result = _stay([(100.0, "entered"), (100.0, "exited")])
    assert result["visits"] == 0
    assert result["seconds"] is None
    assert result["unpaired"] == 1


def test_flush_preserves_wall_clock_rebase_when_commit_fails(tmp_path, monkeypatch) -> None:
    import sqlite3
    from pipeline.attendance import store as store_mod

    path = tmp_path / "attendance.sqlite3"
    wall = {"now": 1_700_000_000.0}
    mono = {"now": 100.0}
    monkeypatch.setattr(store_mod.time, "time", lambda: wall["now"])
    monkeypatch.setattr(store_mod.time, "monotonic", lambda: mono["now"])

    journal = store_mod.AttendanceStore(path, run_id="run-rebase")
    journal.record_presence(
        label="Alice",
        camera_role="inside",
        track_id=1,
        timestamp_ms=100_000.0,
        confidence=0.9,
    )
    assert journal.flush() == 1

    # Simulate NTP jump (+10s) and a transient SQLite failure on the first flush.
    wall["now"] = 1_700_000_010.0
    real_connect = journal._connect
    attempts = {"count": 0}

    def flaky_connect():
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise sqlite3.OperationalError("database is locked")
        return real_connect()

    monkeypatch.setattr(journal, "_connect", flaky_connect)
    try:
        journal.flush()
        assert False, "expected transient sqlite failure"
    except sqlite3.OperationalError:
        pass

    # Retry must still rebase the previously committed row from run-rebase.
    journal.flush()
    with sqlite3.connect(path) as db:
        occurred_at = db.execute("SELECT occurred_at FROM attendance_events").fetchone()[0]
    assert abs(occurred_at - 1_700_000_010.0) < 0.01
