from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from pipeline.recording.library import RecordingLibrary
from pipeline.recording.writer import (
    REVIEW_SUMMARY_VERSION,
    DualPreviewRecorder,
    publish_recording_attendance_index,
)


def _make_recording(root, session_id: str = "20260825_120000_deadbeef"):
    session = root / session_id
    session.mkdir(parents=True)
    video = session / "camera_a.avi"
    writer = cv2.VideoWriter(
        str(video),
        cv2.VideoWriter_fourcc(*"MJPG"),
        4.0,
        (64, 48),
    )
    assert writer.isOpened()
    for index in range(8):
        frame = np.full((48, 64, 3), index * 20, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    stamp = session_id[:8]
    session_day = f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}"
    manifest = {
        "schema_version": 1,
        "session_id": session_id,
        "state": "complete",
        "started_at": f"{session_day}T05:00:00.000+00:00",
        "finished_at": f"{session_day}T05:00:02.000+00:00",
        "duration_seconds": 2.0,
        "target_fps": 4.0,
        "paired_samples": 8,
        "dropped_pairs": 0,
        "payload_bytes": video.stat().st_size,
        "cameras": {
            "A": {"name": "inside camera", "role": "inside_cam"},
            "B": {"name": "outside camera", "role": "outside_cam"},
        },
        "metadata": {
            "retention_class": "event",
            "event_group_id": "group-1",
            "trigger_reasons": ["doorway_activity"],
            "linked_event_ids": ["event-1"],
            "linked_events": [
                {
                    "event_id": "event-1",
                    "direction": "entry",
                    "status": "confirmed",
                    "identity_label": "Alice",
                    "confidence": 0.92,
                    "source": {"slot_id": "B", "camera_role": "outside_cam"},
                    "arrival": {"slot_id": "A", "camera_role": "inside_cam"},
                    "at_seconds": 0.75,
                }
            ],
        },
        "review_summary": {
            "version": 1,
            "known_labels": ["Alice"],
            "known_count": 1,
            "peak_people": 2,
            "has_people": True,
            "first_person_at_seconds": 0.25,
            "last_person_at_seconds": 1.5,
            "cameras": {
                "A": {"unique_tracks": 1, "peak_people": 1, "known_labels": ["Alice"]},
                "B": {"unique_tracks": 1, "peak_people": 1, "known_labels": []},
            },
            "passage_events": [],
        },
        "videos": {"A": video.name},
        "error": None,
    }
    (session / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return session


def _add_source_timing(
    session,
    *,
    offsets_ms: list[float],
    coverage_started_at: str = "2026-08-25T05:00:02.000+00:00",
    fps: float = 4.0,
    recorder_elapsed_seconds: float = 10.0,
) -> None:
    manifest_path = session / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = []
    for index, offset_ms in enumerate(offsets_ms):
        rows.append(
            {
                "sample_index": index,
                "video_index": index,
                "encoded_at_seconds": round(index / fps, 6),
                "pair_source_offset_ms": offset_ms,
                "pair_skew_ms": 8.0,
                "cameras": {
                    "A": {"source_offset_ms": offset_ms - 4.0},
                    "B": {"source_offset_ms": offset_ms},
                },
            }
        )
    (session / "timing.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )
    hold = 1.0 / fps
    local_times = [(offset - offsets_ms[0]) / 1000.0 for offset in offsets_ms]
    intervals: list[dict[str, float]] = []
    gaps: list[dict[str, float | str]] = []
    start = local_times[0]
    end = start + hold
    previous = local_times[0]
    for current in local_times[1:]:
        if current - previous <= hold * 1.5:
            end = current + hold
        else:
            intervals.append({"start_seconds": start, "end_seconds": end})
            gaps.append(
                {
                    "start_seconds": end,
                    "end_seconds": current,
                    "duration_seconds": current - end,
                    "reason": "missing_samples",
                }
            )
            start = current
            end = current + hold
        previous = current
    intervals.append({"start_seconds": start, "end_seconds": end})
    manifest["duration_seconds"] = recorder_elapsed_seconds
    manifest["recorder_elapsed_seconds"] = recorder_elapsed_seconds
    manifest["timing"] = {
        "version": 1,
        "index_file": "timing.jsonl",
        "quality": "source_indexed",
        "coverage_started_at": coverage_started_at,
        "coverage_duration_seconds": intervals[-1]["end_seconds"],
        "coverage_intervals": intervals,
        "coverage_gaps": gaps,
        "sample_count": len(rows),
        "wall_clock_adjusted": False,
        "max_wall_clock_error_ms": 0.0,
        "anchor": {
            "wall_unix_ns": "0",
            "monotonic_ns": "0",
            "boot_id": "test-boot",
        },
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def test_catalog_is_date_scoped_and_metadata_only(tmp_path) -> None:
    session = _make_recording(tmp_path)
    manifest_path = session / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["review_summary"]["known_presence"] = [{
        "identity_label": "Alice",
        "camera": "A",
        "first_at_seconds": 0.75,
        "last_at_seconds": 1.25,
        "first_confidence": 0.94,
        "last_confidence": 0.95,
        "samples": 4,
    }]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    _make_recording(tmp_path, "20260824_235900_cafebabe")
    library = RecordingLibrary(root=tmp_path)
    try:
        payload = library.list_day("2026-08-25")
    finally:
        library.close()

    assert payload["days"] == ["2026-08-25", "2026-08-24"]
    assert [item["date"] for item in payload["day_summaries"]] == payload["days"]
    assert payload["day_summaries"][0]["coverage_seconds"] > 0
    assert len(payload["recordings"]) == 1
    item = payload["recordings"][0]
    assert item["session_id"] == "20260825_120000_deadbeef"
    assert item["retention_class"] == "event"
    assert item["videos"] == {"A": True, "B": False}
    assert item["playable"] is True
    assert item["known_labels"] == ["Alice"]
    assert item["known_presence"] == [{
        "identity_label": "Alice",
        "camera": "A",
        "first_at_seconds": 0.75,
        "last_at_seconds": 1.25,
        "first_confidence": 0.94,
        "last_confidence": 0.95,
        "samples": 4,
    }]
    assert item["entries"] == 1
    assert item["exits"] == 0
    assert item["peak_people"] == 2
    assert item["cameras"]["A"]["unique_tracks"] == 1
    assert item["timing_quality"] == "approximate_legacy"


def test_compact_review_catalog_keeps_playback_and_passage_fields_only(tmp_path) -> None:
    session = _make_recording(tmp_path)
    library = RecordingLibrary(root=tmp_path)
    try:
        full = library.list_day("2026-08-25", include_days=False)
        compact = library.compact_review_catalog(full)
    finally:
        library.close()

    assert "days" not in full
    item = compact["recordings"][0]
    assert item["session_id"] == session.name
    assert item["started_at"]
    assert item["duration_seconds"] > 0
    assert "coverage_intervals" not in item
    assert item["timing_quality"] == "approximate_legacy"
    assert item["passage_events"]
    assert item["videos"] == {"A": True, "B": False}
    assert item["playable"] is True
    assert "known_presence" not in item
    assert "cameras" not in item
    assert "coverage_gaps" not in item
    assert "payload_bytes" not in item
    assert compact["revision"] == full["revision"]
    assert compact["recorder"] == full["recorder"]


def test_footage_links_are_strict_about_source_coverage(tmp_path) -> None:
    session = _make_recording(tmp_path)
    _add_source_timing(
        session,
        offsets_ms=[2_000.0, 2_250.0, 4_000.0, 4_250.0],
        coverage_started_at="2026-08-25T05:00:02.000+00:00",
    )
    base = datetime.fromisoformat("2026-08-25T05:00:02+00:00").timestamp()
    library = RecordingLibrary(root=tmp_path)
    try:
        links = library.footage_links(
            "2026-08-25",
            [base + 0.1, base + 1.0, base + 2.1],
        )
        gap = {}
        assert library.footage_links("2026-08-25", [base + 1.0], gap=gap) == [None]
        assert base < gap["previous_end"] < base + 1.0
        assert gap["next_at"] == pytest.approx(base + 2.0, abs=1e-4)
        assert library.footage_links("2026-08-25", [gap["next_at"]])[0]["session_id"] == session.name
    finally:
        library.close()

    assert links[0] == {
        "session_id": session.name,
        "at_seconds": pytest.approx(0.1),
        "timing_quality": "source_indexed",
    }
    assert links[1] is None
    assert links[2] == {
        "session_id": session.name,
        "at_seconds": pytest.approx(2.1),
        "timing_quality": "source_indexed",
    }


def test_footage_links_do_not_claim_legacy_recorder_time_is_exact(tmp_path) -> None:
    _make_recording(tmp_path)
    base = datetime.fromisoformat("2026-08-25T05:00:00+00:00").timestamp()
    library = RecordingLibrary(root=tmp_path)
    try:
        links = library.footage_links("2026-08-25", [base + 0.75])
    finally:
        library.close()
    assert links == [None]


def test_footage_links_probe_nearby_timestamped_sessions_before_full_day(tmp_path, monkeypatch) -> None:
    sessions = []
    for minute in range(10):
        session = _make_recording(
            tmp_path,
            f"20260825_12{minute:02d}00_fast{minute}",
        )
        started = f"2026-08-25T05:{minute:02d}:00.000+00:00"
        manifest_path = session / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["started_at"] = started
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        _add_source_timing(
            session,
            offsets_ms=[0, 250, 500, 750, 1000, 1250, 1500, 1750],
            coverage_started_at=started,
        )
        sessions.append(session)

    library = RecordingLibrary(root=tmp_path)
    opened: list[str] = []
    original = library._cached_manifest

    def counted(path, **kwargs):
        opened.append(path.parent.name)
        return original(path, **kwargs)

    monkeypatch.setattr(library, "_cached_manifest", counted)
    monkeypatch.setattr(
        library,
        "_day_snapshot",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("normal timestamped links must not scan the full day")
        ),
    )
    try:
        epoch = datetime.fromisoformat("2026-08-25T05:05:00+00:00").timestamp() + 0.5
        link = library.footage_links("2026-08-25", [epoch])[0]
        assert link is not None
        assert link["session_id"] == sessions[5].name
        assert len(opened) <= 5
    finally:
        library.close()


def test_footage_links_complete_attendance_index_keeps_overlapping_import_fallback(tmp_path) -> None:
    imported = _make_recording(tmp_path, "20260825_080000_imported")
    imported_manifest_path = imported / "manifest.json"
    imported_manifest = json.loads(imported_manifest_path.read_text(encoding="utf-8"))
    imported_started = "2026-08-25T05:05:00.000+00:00"
    imported_manifest["started_at"] = imported_started
    imported_manifest["metadata"]["linked_event_ids"] = []
    imported_manifest["metadata"]["linked_events"] = []
    imported_manifest["review_summary"]["known_labels"] = []
    imported_manifest["review_summary"]["known_count"] = 0
    imported_manifest["review_summary"]["known_presence"] = []
    imported_manifest["review_summary"]["passage_events"] = []
    imported_manifest_path.write_text(json.dumps(imported_manifest), encoding="utf-8")
    _add_source_timing(
        imported,
        offsets_ms=list(range(0, 60_001, 250)),
        coverage_started_at=imported_started,
        recorder_elapsed_seconds=60.0,
    )

    for minute in range(1, 11):
        ordinary = _make_recording(
            tmp_path,
            f"20260825_12{minute:02d}00_background{minute}",
        )
        started = f"2026-08-25T05:{minute:02d}:00.000+00:00"
        manifest_path = ordinary / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["started_at"] = started
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        _add_source_timing(
            ordinary,
            offsets_ms=[0, 250, 500, 750, 1000],
            coverage_started_at=started,
            recorder_elapsed_seconds=1.0,
        )

    assert publish_recording_attendance_index(tmp_path, set())
    library = RecordingLibrary(root=tmp_path)
    try:
        event = datetime.fromisoformat("2026-08-25T05:05:30+00:00").timestamp()
        assert library.footage_links("2026-08-25", [event]) == [{
            "session_id": imported.name,
            "at_seconds": 30.0,
            "timing_quality": "source_indexed",
        }]
    finally:
        library.close()


def test_footage_links_with_no_timestamps_does_not_touch_archive(tmp_path, monkeypatch) -> None:
    library = RecordingLibrary(root=tmp_path)
    monkeypatch.setattr(
        library,
        "root",
        lambda: (_ for _ in ()).throw(AssertionError("empty links must not inspect recordings")),
    )
    try:
        assert library.footage_links("2026-08-25", []) == []
        assert library.footage_links("2026-08-25", [None, float("nan")]) == [None, None]
    finally:
        library.close()


def test_source_indexed_catalog_uses_actual_footage_start_duration_and_gaps(tmp_path) -> None:
    session = _make_recording(tmp_path)
    _add_source_timing(
        session,
        offsets_ms=[2000.0, 2250.0, 5000.0, 5250.0],
    )
    library = RecordingLibrary(root=tmp_path)
    try:
        item = library.list_day("2026-08-25")["recordings"][0]
    finally:
        library.close()

    assert item["session_started_at"] == "2026-08-25T05:00:00.000+00:00"
    assert item["started_at"] == "2026-08-25T05:00:02.000+00:00"
    assert item["duration_seconds"] == pytest.approx(3.5)
    assert item["recorder_elapsed_seconds"] == pytest.approx(10.0)
    assert item["timing_quality"] == "source_indexed"
    assert item["coverage_intervals"] == [
        {"start_seconds": 0.0, "end_seconds": 0.5},
        {"start_seconds": 3.0, "end_seconds": 3.5},
    ]
    assert item["coverage_gaps"] == [
        {
            "start_seconds": 0.5,
            "end_seconds": 3.0,
            "duration_seconds": 2.5,
            "reason": "missing_samples",
        }
    ]


@pytest.mark.parametrize("indexed", [False, True])
def test_attendance_uses_signed_source_time_across_month_boundary(tmp_path, indexed):
    from pipeline.attendance.calendar import AttendanceCalendar

    root = tmp_path / "recordings"
    prior = _make_recording(root, "20260831_235959_prior")
    following = _make_recording(root, "20260901_000000_next")
    for session, stamp, offset, label in (
        (prior, "2026-08-31T23:59:59.500+07:00", .75, "Early"),
        (following, "2026-09-01T00:00:00.100+07:00", -.35, "Late"),
    ):
        path = session / "manifest.json"
        m = json.loads(path.read_text())
        m.update(started_at=stamp, metadata={})
        m["review_summary"].update(version=REVIEW_SUMMARY_VERSION, passage_events=[
            dict(event_id=label + suffix, status="confirmed", direction="entry",
                 identity_label=name, at_seconds=offset)
            for suffix, name in (("-named", label), ("-unknown", None))
        ])
        path.write_text(json.dumps(m))
    if indexed:
        assert publish_recording_attendance_index(root, {prior.name, following.name})
    lib = RecordingLibrary(root=root)
    cal = AttendanceCalendar(lib, tmp_path / "journal", tmp_path / "calendar")
    try:
        for day, expected in (("2026-08-31", "Late"), ("2026-09-01", "Early")):
            assert cal.month(day[:7])["days"] == [{"date": day, "labels": [expected]}]
            named = lib.attendance_evidence(day)
            assert named["movement_summary"]["entries"] == 2
            assert [e["identity_label"] for e in named["events"]] == [expected]
            row, = lib.unnamed_passages(day)["events"]
            assert row["event_id"] == expected + "-unknown"
            assert row["occurred_at"] == named["events"][0]["occurred_at"]
            assert row["recording_at_seconds"] >= 0
    finally:
        lib.close()


def test_source_indexed_recording_crossing_local_midnight_appears_on_both_days(tmp_path) -> None:
    session = _make_recording(tmp_path, "20260825_235959_crossing")
    local_start = datetime.strptime(
        "2026-08-25 23:59:59.500",
        "%Y-%m-%d %H:%M:%S.%f",
    ).astimezone()
    _add_source_timing(
        session,
        offsets_ms=[0.0, 250.0, 500.0, 750.0, 1000.0],
        coverage_started_at=local_start.isoformat(),
        recorder_elapsed_seconds=2.0,
    )

    library = RecordingLibrary(root=tmp_path)
    try:
        previous = library.list_day("2026-08-25")
        following = library.list_day("2026-08-26")
        attendance = library.attendance_evidence("2026-08-26")
    finally:
        library.close()

    assert [item["session_id"] for item in previous["recordings"]] == [session.name]
    assert [item["session_id"] for item in following["recordings"]] == [session.name]
    assert "2026-08-26" in following["days"]
    assert len(attendance["events"]) == 1
    occurred = datetime.fromtimestamp(attendance["events"][0]["occurred_at"]).astimezone()
    assert occurred.date().isoformat() == "2026-08-26"


@pytest.mark.parametrize("explicit_path", [True, False])
def test_catalog_exposes_fresh_recorder_state_without_internal_paths(tmp_path, monkeypatch, explicit_path) -> None:
    _make_recording(tmp_path)
    status_path = tmp_path / "recorder-status.json"
    status_path.write_text(json.dumps({
        "mode": "background",
        "session": "20260825_120000_deadbeef",
        "session_age_seconds": 42.5,
        "effective_fps": 2.0,
        "health_allowed": True,
        "health_reasons": [],
        "writer_pairs": 85,
        "writer_drops": 1,
        "source_age_seconds": 0.03,
        "last_error": None,
        "root": "C:/private/recordings",
    }), encoding="utf-8")

    monkeypatch.setattr(
        "pipeline.recording.status.default_recorder_status_path",
        lambda: status_path,
    )
    options = {"recorder_status_path": status_path} if explicit_path else {}
    library = RecordingLibrary(root=tmp_path, **options)
    try:
        recorder = library.list_day("2026-08-25")["recorder"]
    finally:
        library.close()

    assert recorder["recording"] is True
    assert recorder["mode"] == "background"
    assert recorder["effective_fps"] == pytest.approx(2.0)
    assert recorder["writer_pairs"] == 85
    assert "root" not in recorder


def test_catalog_keeps_review_timing_when_finalized_passage_has_richer_metadata(tmp_path) -> None:
    session = _make_recording(tmp_path)
    manifest_path = session / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["review_summary"]["passage_events"] = [{
        "event_id": "event-1",
        "direction": "entry",
        "status": "confirmed",
        "identity_label": None,
        "source_camera": "B",
        "arrival_camera": "A",
        "sample_index": 2,
        "at_seconds": 0.5,
    }]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    library = RecordingLibrary(root=tmp_path)
    try:
        item = library.list_day("2026-08-25")["recordings"][0]
    finally:
        library.close()

    passage = item["passage_events"][0]
    assert passage["identity_label"] == "Alice"
    assert passage["sample_index"] == 2
    assert passage["at_seconds"] == pytest.approx(0.5)


@pytest.mark.parametrize("ring", [False, True])
def test_attendance_evidence_uses_confirmed_named_recording_passages(tmp_path, ring) -> None:
    session = _make_recording(tmp_path)
    manifest_path = session / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    event = {
        "event_id": "event-1",
        "direction": "entry",
        "status": "confirmed",
        "identity_label": "Alice",
        "confidence": 0.92,
        "source_camera": "B",
        "source_role": "outside",
        "arrival_camera": "A",
        "arrival_role": "inside",
        "sample_index": 7,
        "at_seconds": 1.75,
    }
    manifest["review_summary"]["passage_events"] = [event]
    manifest["samples_file"] = "samples.jsonl"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    samples = []
    for index in range(8):
        tracks = {"passage": {"last_event": None}}
        if index >= 3:
            event = {"event_id": "event-1"}
            if ring:
                tracks["passage"]["events"] = [{"event_id": "unrelated"}, event]
            else:
                tracks["passage"]["last_event"] = event
        samples.append(json.dumps({"sample_index": index, "tracks": tracks}))
    (session / "samples.jsonl").write_text("\n".join(samples) + "\n", encoding="utf-8")

    library = RecordingLibrary(root=tmp_path)
    try:
        payload = library.attendance_evidence("2026-08-25")
    finally:
        library.close()

    assert len(payload["events"]) == 1
    recovered = payload["events"][0]
    assert recovered["kind"] == "entered"
    assert recovered["identity_label"] == "Alice"
    assert recovered["subject_id"] == "known:Alice"
    assert recovered["historical_source"] == "recording"
    assert payload["movement_summary"] == {"entries": 1, "exits": 0, "needs_review": 0}
    assert payload["review_events"] == []
    expected = datetime.fromisoformat("2026-08-25T05:00:00+00:00").timestamp() + 0.75
    assert recovered["occurred_at"] == pytest.approx(expected, abs=1e-6)


def test_current_review_summary_does_not_reopen_samples_for_attendance(
    tmp_path,
    monkeypatch,
) -> None:
    from pipeline.recording import library as recording_library

    session = _make_recording(tmp_path)
    manifest_path = session / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["samples_file"] = "samples.jsonl"
    manifest["metadata"]["linked_event_ids"] = []
    manifest["metadata"]["linked_events"] = []
    manifest["review_summary"]["version"] = REVIEW_SUMMARY_VERSION
    manifest["review_summary"]["known_presence"] = []
    manifest["review_summary"]["passage_events"] = [{
        "event_id": "event-current",
        "direction": "entry",
        "status": "confirmed",
        "identity_label": "Alice",
        "confidence": 0.92,
        "arrival_role": "inside",
        "at_seconds": 0.75,
    }]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    (session / "samples.jsonl").write_text("{}\n", encoding="utf-8")

    monkeypatch.setattr(
        recording_library,
        "open_jsonl_text",
        lambda _path: (_ for _ in ()).throw(
            AssertionError("current compact attendance must not reopen samples")
        ),
    )
    library = RecordingLibrary(root=tmp_path)
    try:
        payload = library.attendance_evidence("2026-08-25")
    finally:
        library.close()

    started = datetime.fromisoformat("2026-08-25T05:00:00+00:00").timestamp()
    assert len(payload["events"]) == 1
    assert payload["events"][0]["occurred_at"] == pytest.approx(started + 0.75)
    assert payload["events"][0]["recording_at_seconds"] == pytest.approx(0.75)
    assert payload["presence_events"] == []


def test_attendance_evidence_uses_sparse_complete_session_index(tmp_path, monkeypatch) -> None:
    evidence = _make_recording(tmp_path, "20260825_120000_evidence")
    ordinary = _make_recording(tmp_path, "20260825_120100_ordinary")
    ordinary_manifest_path = ordinary / "manifest.json"
    ordinary_manifest = json.loads(ordinary_manifest_path.read_text(encoding="utf-8"))
    ordinary_manifest["metadata"]["linked_event_ids"] = []
    ordinary_manifest["metadata"]["linked_events"] = []
    ordinary_manifest["review_summary"]["known_labels"] = []
    ordinary_manifest["review_summary"]["known_count"] = 0
    ordinary_manifest["review_summary"]["passage_events"] = []
    ordinary_manifest_path.write_text(json.dumps(ordinary_manifest), encoding="utf-8")
    assert publish_recording_attendance_index(tmp_path, {evidence.name})

    library = RecordingLibrary(root=tmp_path)
    opened: list[str] = []
    original = library._cached_manifest

    def counted(path, **kwargs):
        opened.append(path.parent.name)
        return original(path, **kwargs)

    monkeypatch.setattr(library, "_cached_manifest", counted)
    monkeypatch.setattr(
        library,
        "_day_snapshot",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("complete attendance index must not scan ordinary sessions")
        ),
    )
    try:
        payload = library.attendance_evidence("2026-08-25")
        assert [event["identity_label"] for event in payload["events"]] == ["Alice"]
        assert library.unnamed_passages("2026-08-25")["events"] == []
        assert set(opened) == {evidence.name}
    finally:
        library.close()


def test_attendance_evidence_reports_anonymous_crossings_and_review_queue(tmp_path) -> None:
    session = _make_recording(tmp_path)
    manifest_path = session / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    confirmed = {
        "event_id": "event-entry",
        "direction": "entry",
        "status": "confirmed",
        "identity_label": None,
        "confidence": 0.91,
        "at_seconds": 0.5,
    }
    review = {
        "event_id": "event-review",
        "direction": "exit",
        "status": "ambiguous",
        "identity_label": None,
        "confidence": 0.54,
        "reason": "pair_margin",
        "at_seconds": 1.25,
    }
    manifest["metadata"]["trigger_reasons"] = ["passage_confirmed"]
    manifest["metadata"]["linked_event_ids"] = ["event-entry", "event-review"]
    manifest["metadata"]["linked_events"] = [confirmed, review]
    manifest["review_summary"]["passage_events"] = [confirmed, review]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    library = RecordingLibrary(root=tmp_path)
    try:
        payload = library.attendance_evidence("2026-08-25")
    finally:
        library.close()

    assert payload["events"] == []
    assert payload["movement_summary"] == {"entries": 1, "exits": 0, "needs_review": 1}
    assert len(payload["review_events"]) == 1
    pending = payload["review_events"][0]
    assert pending["event_id"] == "event-review"
    assert pending["direction"] == "exit"
    assert pending["reason"] == "pair_margin"
    started = datetime.fromisoformat("2026-08-25T05:00:00+00:00").timestamp()
    assert pending["occurred_at"] == pytest.approx(started + 1.25)


def test_dual_passage_blank_status_events_recover_as_confirmed_not_review(tmp_path) -> None:
    session = _make_recording(tmp_path)
    manifest_path = session / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = {
        "event_id": "dual:1",
        "direction": "entry",
        "status": "",
        "identity_label": None,
        "confidence": None,
        "reason": "",
        "at_seconds": 0.25,
    }
    exit_event = {
        "event_id": "dual:2",
        "direction": "exit",
        "status": "",
        "identity_label": None,
        "confidence": None,
        "reason": "",
        "at_seconds": 0.5,
    }
    explicit_review = {
        "event_id": "dual:3",
        "direction": "exit",
        "status": "ambiguous",
        "identity_label": None,
        "confidence": 0.51,
        "reason": "pair_margin",
        "at_seconds": 0.75,
    }
    manifest["metadata"]["passage"] = {"enabled": True, "mode": "dual_passage"}
    manifest["metadata"]["trigger_reasons"] = ["passage_confirmed"]
    manifest["metadata"]["linked_event_ids"] = []
    manifest["metadata"]["linked_events"] = [{"event_id": "dual:3", "direction": "exit"}]
    manifest["review_summary"]["version"] = 9
    manifest["review_summary"]["passage_events"] = [entry, exit_event, explicit_review]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    library = RecordingLibrary(root=tmp_path)
    try:
        attendance = library.attendance_evidence("2026-08-25")
        unnamed = library.unnamed_passages("2026-08-25")
    finally:
        library.close()

    assert attendance["movement_summary"] == {"entries": 1, "exits": 1, "needs_review": 1}
    assert [event["event_id"] for event in attendance["review_events"]] == ["dual:3"]
    assert [event["event_id"] for event in unnamed["events"]] == ["dual:1", "dual:2"]


def test_unnamed_passages_uses_confirmed_anonymous_passages_only(tmp_path) -> None:
    session = _make_recording(tmp_path, "20260825_120000_current")
    manifest_path = session / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    anonymous = {
        "event_id": "passage-anonymous",
        "direction": "entry",
        "status": "confirmed",
        "identity_label": None,
        "confidence": 0.91,
        "at_seconds": 0.5,
    }
    named = {
        "event_id": "passage-named",
        "direction": "exit",
        "status": "confirmed",
        "identity_label": "Alice",
        "confidence": 0.88,
        "at_seconds": 1.0,
    }
    review = {
        "event_id": "passage-review",
        "direction": "entry",
        "status": "ambiguous",
        "identity_label": None,
        "confidence": 0.52,
        "at_seconds": 1.5,
    }
    manifest["review_summary"]["version"] = REVIEW_SUMMARY_VERSION
    manifest["review_summary"]["passage_events"] = [anonymous, named, review]
    manifest["metadata"]["linked_event_ids"] = [
        "passage-anonymous",
        "passage-named",
        "passage-review",
    ]
    manifest["metadata"]["linked_events"] = [anonymous, named, review]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    library = RecordingLibrary(root=tmp_path)
    try:
        payload = library.unnamed_passages("2026-08-25")
    finally:
        library.close()

    assert payload["available"] is True
    assert len(payload["events"]) == 1
    event = payload["events"][0]
    assert event["event_id"] == "passage-anonymous"
    assert event["session_id"] == session.name
    assert event["direction"] == "entry"
    assert event["recording_at_seconds"] == pytest.approx(0.5)
    assert event["confidence"] == pytest.approx(0.91)
    started = datetime.fromisoformat(manifest["started_at"]).timestamp()
    assert event["occurred_at"] == pytest.approx(started + 0.5)


def test_journal_match_removes_only_that_unnamed_crossing_and_changes_revision(tmp_path):
    from pipeline.attendance.store import AttendanceStore

    session = _make_recording(tmp_path)
    path = session / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["metadata"].update(linked_events=[], linked_event_ids=[])
    manifest["review_summary"].update(version=REVIEW_SUMMARY_VERSION, passage_events=[
        dict(event_id=key, status="confirmed", direction="exit", at_seconds=.5)
        for key in ("known", "unrelated")
    ])
    path.write_text(json.dumps(manifest), encoding="utf-8")
    store = AttendanceStore(tmp_path / "attendance.sqlite")
    library = RecordingLibrary(root=tmp_path, attendance_path=store.path)
    try:
        first = library.unnamed_passages("2026-08-25")
        assert len(first["events"]) == 2
        assert store.record_passage({
            "event_id": "known", "status": "confirmed", "direction": "exit",
            "identity_label": "Sample",
            "timestamp_ms": (first["events"][0]["occurred_at"] - store._wall_clock_offset) * 1000,
        })
        store.flush()
        latest = library.unnamed_passages("2026-08-25")
        assert latest["revision"] != first["revision"]
        assert [e["event_id"] for e in latest["events"]] == ["unrelated"]
    finally:
        library.close()


def test_unnamed_passages_dedupes_recording_copies_and_prefers_best_footage(tmp_path) -> None:
    def make_copy(
        session_id: str,
        *,
        retention_class: str,
        fps: float,
    ) -> Path:
        session = _make_recording(tmp_path, session_id)
        manifest_path = session / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        event = {
            "event_id": "shared-passage",
            "direction": "exit",
            "status": "confirmed",
            "identity_label": None,
            "confidence": 0.8,
            "at_seconds": 0.75,
        }
        manifest["target_fps"] = fps
        manifest["metadata"]["retention_class"] = retention_class
        manifest["metadata"]["linked_event_ids"] = [event["event_id"]]
        manifest["metadata"]["linked_events"] = [event]
        manifest["review_summary"]["version"] = REVIEW_SUMMARY_VERSION
        manifest["review_summary"]["passage_events"] = [event]
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        return session

    background = make_copy(
        "20260825_120000_background",
        retention_class="background",
        fps=2.0,
    )
    event_copy = make_copy(
        "20260825_120000_event",
        retention_class="event",
        fps=15.0,
    )

    library = RecordingLibrary(root=tmp_path)
    try:
        payload = library.unnamed_passages("2026-08-25")
    finally:
        library.close()

    assert len(payload["events"]) == 1
    assert payload["events"][0]["event_id"] == "shared-passage"
    assert payload["events"][0]["session_id"] == event_copy.name
    assert payload["events"][0]["session_id"] != background.name


def test_unnamed_passages_preserves_unclamped_occurred_at_for_negative_boundary_offsets(tmp_path) -> None:
    session = _make_recording(tmp_path)
    path = session / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["metadata"] = {"retention_class": "event", "trigger_reasons": ["paired_bottom_contact"]}
    manifest["review_summary"]["version"] = REVIEW_SUMMARY_VERSION
    manifest["review_summary"]["passage_events"] = [
        {"event_id": "boundary-entry", "direction": "entry", "status": "confirmed", "at_seconds": -0.35},
        {"event_id": "boundary-exit", "direction": "exit", "status": "confirmed", "at_seconds": -0.10},
    ]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    library = RecordingLibrary(root=tmp_path)
    try:
        payload = library.unnamed_passages("2026-08-25")
    finally:
        library.close()

    events = payload["events"]
    assert [e["event_id"] for e in events] == ["boundary-entry", "boundary-exit"]
    # occurred_at keeps true distinct sub-second crossing times while seek offset clamps to 0.0
    assert events[1]["occurred_at"] - events[0]["occurred_at"] == pytest.approx(0.25, abs=1e-3)
    assert events[0]["recording_at_seconds"] == pytest.approx(0.0)
    assert events[1]["recording_at_seconds"] == pytest.approx(0.0)


@pytest.mark.parametrize("summary_version", [3, 8])
def test_source_timed_passages_survive_without_retired_group_flags(tmp_path, summary_version) -> None:
    session = _make_recording(tmp_path)
    path = session / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["metadata"] = {"retention_class": "event", "trigger_reasons": ["doorway_person"]}
    manifest["review_summary"]["version"] = summary_version
    manifest["review_summary"]["passage_events"] = [
        {"event_id": "current-entry", "direction": "entry", "status": "confirmed", "at_seconds": 0.75},
        {"event_id": "stale-exit", "direction": "exit", "status": "confirmed", "at_seconds": -20.0},
    ]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    library = RecordingLibrary(root=tmp_path)
    try:
        catalog = library.list_day("2026-08-25")
        attendance = library.attendance_evidence("2026-08-25")
    finally:
        library.close()

    assert [event["event_id"] for event in catalog["recordings"][0]["passage_events"]] == ["current-entry"]
    assert attendance["movement_summary"] == {"entries": 1, "exits": 0, "needs_review": 0}
    assert attendance["events"] == []  # Anonymous movement does not invent named attendance.


def test_retired_shadow_predictions_do_not_become_attendance_facts(tmp_path) -> None:
    session = _make_recording(tmp_path)
    path = session / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["metadata"]["passage"] = {"shadow": True}
    manifest["review_summary"]["version"] = 8
    manifest["review_summary"]["passage_events"] = [{
        "event_id": "event-1", "direction": "entry", "status": "confirmed",
        "identity_label": "Alice", "at_seconds": 0.75,
    }]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    library = RecordingLibrary(root=tmp_path)
    try:
        catalog = library.list_day("2026-08-25")
        attendance = library.attendance_evidence("2026-08-25")
    finally:
        library.close()

    assert catalog["recordings"][0]["passage_events"] == []
    assert attendance["movement_summary"] == {"entries": 0, "exits": 0, "needs_review": 0}
    assert attendance["events"] == []


def test_stale_last_passage_does_not_become_a_new_group_event_or_attendance(tmp_path) -> None:
    session = _make_recording(tmp_path)
    manifest_path = session / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["metadata"]["event_group_id"] = "person-only-group"
    manifest["metadata"]["trigger_reasons"] = ["doorway_person"]
    manifest["metadata"]["linked_event_ids"] = []
    manifest["metadata"]["linked_events"] = []
    manifest["review_summary"]["passage_events"] = [{
        "event_id": "old-passage",
        "direction": "entry",
        "status": "confirmed",
        "identity_label": "Alice",
        "confidence": 0.9,
        "source_camera": "B",
        "arrival_camera": "A",
        "sample_index": 7,
        "at_seconds": 1.75,
    }]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    library = RecordingLibrary(root=tmp_path)
    try:
        catalog = library.list_day("2026-08-25")
        attendance = library.attendance_evidence("2026-08-25")
    finally:
        library.close()

    assert catalog["recordings"][0]["entries"] == 0
    assert catalog["recordings"][0]["passage_events"] == []
    assert attendance["events"] == []


def test_linked_passage_without_footage_timing_is_not_a_recording_event(tmp_path) -> None:
    session = _make_recording(tmp_path)
    manifest_path = session / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["metadata"]["trigger_reasons"] = ["doorway_person", "passage_confirmed"]
    manifest["metadata"]["linked_event_ids"] = ["later-passage"]
    manifest["metadata"]["linked_events"] = [{
        "event_id": "later-passage",
        "direction": "entry",
        "status": "confirmed",
        "identity_label": "Alice",
        "confidence": 0.9,
        "source": {"slot_id": "B", "camera_role": "outside_cam"},
        "arrival": {"slot_id": "A", "camera_role": "inside_cam"},
        "at_seconds": None,
    }]
    manifest["review_summary"]["passage_events"] = []
    manifest["review_summary"]["known_labels"] = []
    manifest["review_summary"]["cameras"]["A"]["known_labels"] = []
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    library = RecordingLibrary(root=tmp_path)
    try:
        catalog = library.list_day("2026-08-25")
        attendance = library.attendance_evidence("2026-08-25")
    finally:
        library.close()

    item = catalog["recordings"][0]
    assert item["passage_events"] == []
    assert item["entries"] == 0
    assert item["exits"] == 0
    assert attendance["events"] == []


def test_stale_linked_passage_outside_clip_time_is_not_a_recording_event(tmp_path) -> None:
    session = _make_recording(tmp_path)
    manifest_path = session / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["metadata"]["trigger_reasons"] = ["passage_confirmed"]
    manifest["metadata"]["linked_event_ids"] = ["stale-passage"]
    manifest["metadata"]["linked_events"] = [{
        "event_id": "stale-passage",
        "direction": "entry",
        "status": "confirmed",
        "identity_label": "Alice",
        "at_seconds": -20.0,
    }]
    manifest["review_summary"]["passage_events"] = [{
        "event_id": "stale-passage",
        "direction": "entry",
        "status": "confirmed",
        "identity_label": "Alice",
        "sample_index": 0,
        "at_seconds": -20.0,
    }]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    library = RecordingLibrary(root=tmp_path)
    try:
        item = library.list_day("2026-08-25")["recordings"][0]
    finally:
        library.close()

    assert item["passage_events"] == []
    assert item["entries"] == 0


def test_attendance_evidence_recovers_crossing_time_before_recording_sample(tmp_path) -> None:
    session = _make_recording(tmp_path)
    manifest_path = session / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["samples_file"] = "samples.jsonl"
    manifest["review_summary"]["passage_events"] = [{
        "event_id": "event-1",
        "direction": "entry",
        "status": "confirmed",
        "identity_label": "Alice",
        "at_seconds": 0.0,
    }]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    (session / "samples.jsonl").write_text(
        json.dumps({
            "sample_index": 0,
            "recorded_at_monotonic_ns": 100_000_000_000,
            "tracks": {
                "passage": {
                    "last_event": {
                        "event_id": "event-1",
                        "timestamp_ms": 99_500.0,
                    }
                }
            },
        }) + "\n",
        encoding="utf-8",
    )

    library = RecordingLibrary(root=tmp_path)
    try:
        payload = library.attendance_evidence("2026-08-25")
    finally:
        library.close()

    started = datetime.fromisoformat("2026-08-25T05:00:00+00:00").timestamp()
    assert payload["events"][0]["occurred_at"] == pytest.approx(started - 0.5)


def test_attendance_evidence_recovers_sparse_known_camera_presence(tmp_path) -> None:
    session = _make_recording(tmp_path)
    manifest_path = session / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["samples_file"] = "samples.jsonl"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    samples = []
    for index in range(8):
        track = {
            "track_id": 7,
            "is_known": True,
            "label": "Alice",
            "decision_status": "accepted",
            "decision_label": "Alice",
            "decision_score": 0.88,
        }
        tracks = [] if index in {0, 7} else [track]
        samples.append(json.dumps({
            "sample_index": index * 40,
            "tracks": {
                "A": {"tracks": tracks},
                "B": {"tracks": []},
                "passage": {"last_event": None},
            },
        }))
    (session / "samples.jsonl").write_text("\n".join(samples) + "\n", encoding="utf-8")

    library = RecordingLibrary(root=tmp_path)
    try:
        payload = library.attendance_evidence("2026-08-25")
    finally:
        library.close()

    assert len(payload["presence_events"]) == 2
    first, last = payload["presence_events"]
    started = datetime.fromisoformat("2026-08-25T05:00:00+00:00").timestamp()
    assert first["kind"] == "seen_inside"
    assert first["identity_label"] == "Alice"
    assert first["historical_source"] == "recording_presence"
    assert first["occurred_at"] == pytest.approx(started + 10.0)
    assert last["occurred_at"] == pytest.approx(started + 60.0)


def test_attendance_evidence_uses_compact_known_presence_without_samples(tmp_path) -> None:
    session = _make_recording(tmp_path)
    manifest_path = session / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["review_summary"]["version"] = 3
    manifest["review_summary"]["known_presence"] = [{
        "identity_label": "Alice",
        "camera": "A",
        "first_at_seconds": 12.5,
        "last_at_seconds": 42.5,
        "first_confidence": 0.86,
        "last_confidence": 0.91,
        "samples": 8,
    }]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    (session / "samples.jsonl").unlink(missing_ok=True)

    library = RecordingLibrary(root=tmp_path)
    try:
        payload = library.attendance_evidence("2026-08-25")
    finally:
        library.close()

    started = datetime.fromisoformat("2026-08-25T05:00:00+00:00").timestamp()
    assert [event["occurred_at"] for event in payload["presence_events"]] == pytest.approx([
        started + 12.5,
        started + 42.5,
    ])
    assert payload["presence_events"][0]["detail"].startswith("Accepted identity recovered from compact")


def test_historical_attendance_evidence_is_cached(tmp_path) -> None:
    library = RecordingLibrary(root=tmp_path)
    try:
        first = library.attendance_evidence("2026-08-25")
        assert first["events"] == []

        assert library.attendance_evidence("2026-08-25") is first
        _make_recording(tmp_path)
        second = library.attendance_evidence("2026-08-25")
    finally:
        library.close()

    assert second is not first
    assert len(second["events"]) == 1


def test_attendance_evidence_distinguishes_missing_root_from_empty_day(tmp_path) -> None:
    missing_root = tmp_path / "missing-recordings"
    missing = RecordingLibrary(root=missing_root)
    try:
        unavailable = missing.attendance_evidence("2026-08-25")
    finally:
        missing.close()

    assert unavailable["available"] is False
    assert unavailable["events"] == []
    assert unavailable["presence_events"] == []
    assert "root" in unavailable["error"]

    empty_root = tmp_path / "empty-recordings"
    empty_root.mkdir()
    empty = RecordingLibrary(root=empty_root)
    try:
        no_footage = empty.attendance_evidence("2026-08-25")
    finally:
        empty.close()

    assert no_footage["available"] is True
    assert no_footage["events"] == []
    assert no_footage["presence_events"] == []
    assert "error" not in no_footage


def test_selected_recording_decodes_one_bounded_preview(tmp_path) -> None:
    _make_recording(tmp_path)
    library = RecordingLibrary(root=tmp_path)
    try:
        item = library.frame(
            "20260825_120000_deadbeef",
            "A",
            at_seconds=0.75,
        )
    finally:
        library.close()

    decoded = cv2.imdecode(np.frombuffer(item.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape == (48, 64, 3)
    assert item.source_fps == pytest.approx(4.0, rel=0.05)
    assert item.duration_seconds >= 2.0
    assert item.at_seconds == pytest.approx(0.75, abs=0.26)


def test_missing_sample_metadata_does_not_borrow_previous_tracks(tmp_path) -> None:
    session = _make_recording(tmp_path)
    manifest_path = session / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["samples_file"] = "samples.jsonl"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    (session / "samples.jsonl").write_text(
        json.dumps({
            "tracks": {
                "A": {
                    "frame_size": [64, 48],
                    "tracks": [{"track_id": 7, "identity_label": "Alice"}],
                },
            },
        }) + "\n",
        encoding="utf-8",
    )

    library = RecordingLibrary(root=tmp_path)
    try:
        tracks, _ = library._sample_tracks(session, manifest, "A", 1)
    finally:
        library.close()

    assert tracks == []


def test_source_indexed_frame_uses_observation_time_and_truncated_video_tail(tmp_path) -> None:
    session = _make_recording(tmp_path)
    _add_source_timing(
        session,
        offsets_ms=[
            2000.0,
            2250.0,
            5000.0,
            5250.0,
            5500.0,
            5750.0,
            6000.0,
            6250.0,
            6500.0,
            6750.0,
        ],
    )
    library = RecordingLibrary(root=tmp_path)
    try:
        item = library.frame(session.name, "A", at_seconds=20.0)
    finally:
        library.close()

    assert item.at_seconds == pytest.approx(4.25)
    assert item.duration_seconds == pytest.approx(4.5)
    assert item.sample_index == 7
    assert item.encoded_at_seconds == pytest.approx(1.75)
    assert item.camera_at_seconds == pytest.approx(4.246)
    assert item.pair_skew_ms == pytest.approx(8.0)
    assert item.timing_quality == "source_indexed"


def test_source_indexed_compact_attendance_anchors_to_first_saved_observation(tmp_path) -> None:
    session = _make_recording(tmp_path)
    _add_source_timing(session, offsets_ms=[2000.0, 2250.0, 2500.0])
    manifest_path = session / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["review_summary"]["version"] = 3
    manifest["review_summary"]["known_presence"] = [{
        "identity_label": "Alice",
        "camera": "A",
        "first_at_seconds": 0.25,
        "last_at_seconds": 0.5,
        "first_confidence": 0.86,
        "last_confidence": 0.91,
        "samples": 2,
    }]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    library = RecordingLibrary(root=tmp_path)
    try:
        payload = library.attendance_evidence("2026-08-25")
    finally:
        library.close()

    started = datetime.fromisoformat("2026-08-25T05:00:02+00:00").timestamp()
    assert [event["occurred_at"] for event in payload["presence_events"]] == pytest.approx([
        started + 0.25,
    ])


def test_recording_review_reopens_decoder_after_one_failed_read(tmp_path) -> None:
    session = _make_recording(tmp_path)
    library = RecordingLibrary(root=tmp_path)
    try:
        library.frame(session.name, "A", at_seconds=0.75)
        state = library._captures["A"]
        capture = state.capture

        class FailedCapture:
            def set(self, *args):
                return capture.set(*args)

            def read(self):
                return False, None

            def release(self):
                capture.release()

        state.capture = FailedCapture()
        recovered = library.frame(session.name, "A", at_seconds=0.75)
    finally:
        library.close()

    decoded = cv2.imdecode(np.frombuffer(recovered.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert recovered.at_seconds == pytest.approx(0.75, abs=0.26)


def test_recording_review_keeps_two_saved_camera_decoders_without_parallel_work(tmp_path) -> None:
    session = _make_recording(tmp_path)
    video_b = session / "camera_b.avi"
    writer = cv2.VideoWriter(
        str(video_b),
        cv2.VideoWriter_fourcc(*"MJPG"),
        4.0,
        (64, 48),
    )
    assert writer.isOpened()
    for index in range(8):
        frame = np.full((48, 64, 3), 255 - index * 20, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    manifest = json.loads((session / "manifest.json").read_text(encoding="utf-8"))
    manifest["videos"]["B"] = video_b.name
    (session / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    library = RecordingLibrary(root=tmp_path)
    try:
        a = library.frame(session.name, "A", at_seconds=0.5)
        b = library.frame(session.name, "B", at_seconds=0.5)
        a_next = library.frame(session.name, "A", at_seconds=0.75)
        assert len(library._captures) == 2
    finally:
        library.close()

    assert a.at_seconds == pytest.approx(0.5, abs=0.26)
    assert b.at_seconds == pytest.approx(0.5, abs=0.26)
    assert a_next.at_seconds == pytest.approx(0.75, abs=0.26)


def test_recording_review_reuses_saved_tracks_for_overlays(tmp_path) -> None:
    session = _make_recording(tmp_path)
    manifest = json.loads((session / "manifest.json").read_text(encoding="utf-8"))
    manifest["samples_file"] = "samples.jsonl"
    (session / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    samples = []
    for index in range(8):
        samples.append(
            json.dumps(
                {
                    "sample_index": index,
                    "tracks": {
                        "A": {
                            "frame_size": [64, 48],
                            "tracks": [
                                {
                                    "bbox": [16, 12, 48, 36],
                                    "is_known": True,
                                    "decision_label": "Alice",
                                    "decision_status": "accepted",
                                    "pad_status": "untested",
                                    "pose_keypoints": None,
                                }
                            ],
                        }
                    },
                }
            )
        )
    (session / "samples.jsonl").write_text("\n".join(samples) + "\n", encoding="utf-8")

    library = RecordingLibrary(root=tmp_path)
    try:
        plain = library.frame(session.name, "A", at_seconds=0.75)
        boxed = library.frame(
            session.name,
            "A",
            at_seconds=0.75,
            show_boxes=True,
        )
    finally:
        library.close()

    plain_image = cv2.imdecode(np.frombuffer(plain.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    boxed_image = cv2.imdecode(np.frombuffer(boxed.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert plain_image is not None
    assert boxed_image is not None
    assert plain.track_count == 0
    assert boxed.track_count == 1
    assert np.mean(np.abs(boxed_image.astype(np.int16) - plain_image.astype(np.int16))) > 1.0


def test_recording_labels_use_saved_identity_decision_and_track_id(monkeypatch) -> None:
    labels: list[str] = []
    original = cv2.putText

    def capture_label(image, text, *args, **kwargs):
        labels.append(str(text))
        return original(image, text, *args, **kwargs)

    monkeypatch.setattr(cv2, "putText", capture_label)
    frame = np.zeros((100, 160, 3), dtype=np.uint8)
    RecordingLibrary._annotate_tracks(
        frame,
        [
            {
                "track_id": 7,
                "bbox": [10, 20, 50, 80],
                "is_known": True,
                "label": "old-label",
                "decision_status": "accepted",
                "decision_label": "Alice",
            },
            {
                "track_id": 9,
                "bbox": [80, 20, 120, 80],
                "is_known": False,
                "label": "Unknown-9",
                "decision_status": "unknown",
            },
            {
                "track_id": 11,
                "bbox": [125, 20, 155, 80],
                "is_known": False,
                "label": "Unknown-11",
                "decision_status": "unknown",
                "passage_identity": {
                    "event_id": "passage-3",
                    "label": "Bob",
                    "status": "provisional",
                    "confidence": 0.91,
                },
            },
            {
                "track_id": 12,
                "bbox": [55, 20, 75, 80],
                "is_known": False,
                "label": "Unknown-12",
                "decision_status": "unknown",
                "appearance_identity": {
                    "label": "Carol",
                    "status": "provisional",
                    "confidence": 0.93,
                    "source_track_id": 4,
                },
            },
        ],
        source_size=(160, 100),
        show_boxes=True,
        show_pose=False,
        show_labels=True,
    )

    assert labels == ["Alice", "Bob ?", "Carol ?"]


def test_recording_review_boxes_use_chroma_safe_stroke(monkeypatch) -> None:
    strokes: list[tuple[int, int | None]] = []
    original = cv2.rectangle

    def capture_rectangle(image, pt1, pt2, color, thickness=1, *args, **kwargs):
        line_type = int(args[0]) if args else kwargs.get("lineType")
        strokes.append((int(thickness), None if line_type is None else int(line_type)))
        return original(image, pt1, pt2, color, thickness, *args, **kwargs)

    monkeypatch.setattr(cv2, "rectangle", capture_rectangle)
    frame = np.zeros((100, 160, 3), dtype=np.uint8)
    RecordingLibrary._annotate_tracks(
        frame,
        [{
            "track_id": 7,
            "bbox": [10, 20, 50, 80],
            "is_known": True,
            "decision_status": "accepted",
            "decision_label": "Alice",
        }],
        source_size=(160, 100),
        show_boxes=True,
        show_pose=False,
        show_labels=False,
    )

    assert strokes == [(2, cv2.LINE_8)]


def test_recording_overlays_draw_unknown_track_geometry_without_a_name(monkeypatch) -> None:
    labels: list[str] = []
    original = cv2.putText

    def capture_label(image, text, *args, **kwargs):
        labels.append(str(text))
        return original(image, text, *args, **kwargs)

    monkeypatch.setattr(cv2, "putText", capture_label)
    frame = np.zeros((100, 160, 3), dtype=np.uint8)
    RecordingLibrary._annotate_tracks(
        frame,
        [
            {
                "track_id": 9,
                "bbox": [10, 20, 50, 80],
                "is_known": False,
                "label": "Unknown-9",
                "decision_status": "unknown",
                "pose_keypoints": [[20, 30, 0.9], [30, 40, 0.9]],
            }
        ],
        source_size=(160, 100),
        show_boxes=True,
        show_pose=True,
        show_labels=True,
    )

    assert np.count_nonzero(frame) > 0
    assert labels == []


def test_recording_paths_cannot_escape_library(tmp_path) -> None:
    _make_recording(tmp_path)
    library = RecordingLibrary(root=tmp_path)
    try:
        with pytest.raises(ValueError, match="invalid recording session"):
            library.frame("../outside", "A", at_seconds=0)
        with pytest.raises(ValueError, match="YYYY-MM-DD"):
            library.list_day("2026/08/25")
    finally:
        library.close()


def test_recording_day_page_is_stable_and_only_catalogs_visible_items(tmp_path, monkeypatch) -> None:
    sessions = [
        _make_recording(tmp_path, f"20260825_12000{index}_page{index}")
        for index in range(4)
    ]
    library = RecordingLibrary(root=tmp_path)
    original = library._catalog_item
    cataloged: list[str] = []

    def counted(session_dir, manifest, **kwargs):
        cataloged.append(session_dir.name)
        return original(session_dir, manifest, **kwargs)

    monkeypatch.setattr(library, "_catalog_item", counted)
    monkeypatch.setattr(
        library,
        "_day_snapshot",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("paged recording browse must not retain a whole-day snapshot")
        ),
    )
    try:
        first = library.list_day_page("2026-08-25", limit=2)
        assert [item["session_id"] for item in first["recordings"]] == [
            sessions[3].name,
            sessions[2].name,
        ]
        assert first["next_before"] == sessions[2].name
        assert cataloged == [sessions[3].name, sessions[2].name]

        cataloged.clear()
        second = library.list_day_page(
            "2026-08-25",
            before=first["next_before"],
            limit=2,
        )
        assert [item["session_id"] for item in second["recordings"]] == [
            sessions[1].name,
            sessions[0].name,
        ]
        assert second["next_before"] is None
        assert cataloged == [sessions[1].name, sessions[0].name]

    finally:
        library.close()


def test_recording_day_page_does_not_probe_following_day_and_can_focus_older_session(
    tmp_path,
    monkeypatch,
) -> None:
    selected = [
        _make_recording(tmp_path, f"20260825_12000{index}_selected{index}")
        for index in range(4)
    ]
    for index in range(6):
        _make_recording(tmp_path, f"20260826_12000{index}_following{index}")

    library = RecordingLibrary(root=tmp_path)
    original = library._cached_manifest
    opened: list[str] = []

    def selected_day_only(path):
        opened.append(path.parent.name)
        if path.parent.name.startswith("20260826_"):
            raise AssertionError("paged browse must not inspect following-day manifests")
        return original(path)

    monkeypatch.setattr(library, "_cached_manifest", selected_day_only)
    try:
        payload = library.list_day_page(
            "2026-08-25",
            limit=2,
            focus_session=selected[0].name,
        )
        assert [item["session_id"] for item in payload["recordings"]] == [
            selected[3].name,
            selected[2].name,
            selected[0].name,
        ]
        assert payload["next_before"] == selected[2].name
        assert all(not name.startswith("20260826_") for name in opened)
    finally:
        library.close()


def test_manual_passage_identity_is_group_wide_and_feeds_attendance(tmp_path) -> None:
    first = _make_recording(tmp_path, "20260825_120000_first")
    second = _make_recording(tmp_path, "20260825_120100_second")
    attendance_path = tmp_path / "attendance.sqlite3"

    for session in (first, second):
        manifest_path = session / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["metadata"]["event_group_id"] = "shared-door-event"
        manifest["metadata"]["linked_events"][0]["identity_label"] = None
        manifest["review_summary"]["known_labels"] = []
        manifest["review_summary"]["cameras"]["A"]["known_labels"] = []
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    library = RecordingLibrary(root=tmp_path, attendance_path=attendance_path)
    try:
        with pytest.raises(ValueError, match="not enrolled"):
            library.set_manual_passage_identity(
                first.name,
                "event-1",
                "Mallory",
                allowed_labels={"Bob"},
            )

        saved = library.set_manual_passage_identity(
            first.name,
            "event-1",
            "Bob",
            allowed_labels={"Bob"},
        )
        assert saved["identity_label"] == "Bob"
        assert saved["identity_source"] == "manual"
        assert set(saved["updated_sessions"]) == {first.name, second.name}

        for session in (first, second):
            manifest = json.loads((session / "manifest.json").read_text(encoding="utf-8"))
            assert "manual_identity_labels" not in manifest["metadata"]

        day = library.list_day("2026-08-25")
        passages = [
            event
            for recording in day["recordings"]
            for event in recording["passage_events"]
            if event["event_id"] == "event-1"
        ]
        assert passages
        assert {event["identity_label"] for event in passages} == {"Bob"}
        assert {event["identity_source"] for event in passages} == {"manual"}

        attendance = library.attendance_evidence("2026-08-25")
        assert len(attendance["events"]) == 1
        assert attendance["events"][0]["identity_label"] == "Bob"
        assert attendance["events"][0]["certainty"] == "manual"
        assert attendance["events"][0]["historical_source"] == "recording_manual"

        manifest = json.loads((second / "manifest.json").read_text(encoding="utf-8"))
        corrections, _revision = library._manual_identity_state()
        crossings = library.named_crossings_by_day(
            second, manifest,
            manual_corrections=corrections,
        )
        assert crossings["2026-08-25"]["event-1"][0] == "Bob"

        removed = library.set_manual_passage_identity(
            second.name,
            "event-1",
            None,
            allowed_labels={"Bob"},
        )
        assert removed["identity_source"] is None
        assert removed["identity_label"] is None
        assert {
            event.get("identity_label")
            for recording in library.list_day("2026-08-25")["recordings"]
            for event in recording["passage_events"]
            if event["event_id"] == "event-1"
        } == {None}
    finally:
        library.close()


def test_manual_passage_identity_survives_active_recording_finalization(tmp_path) -> None:
    attendance_path = tmp_path / "attendance.sqlite3"
    recorder = DualPreviewRecorder(tmp_path, fps=4.0)
    session = recorder.start(
        metadata={
            "retention_class": "event",
            "event_group_id": "active-door-event",
            "linked_event_ids": ["event-1"],
            "linked_events": [
                {
                    "event_id": "event-1",
                    "direction": "entry",
                    "status": "confirmed",
                    "identity_label": "Alice",
                    "confidence": 0.92,
                    "source": {"slot_id": "B", "camera_role": "outside_cam"},
                    "arrival": {"slot_id": "A", "camera_role": "inside_cam"},
                    "at_seconds": 0.0,
                }
            ],
        }
    )
    library = RecordingLibrary(root=tmp_path, attendance_path=attendance_path)
    try:
        saved = library.set_manual_passage_identity(
            session.name,
            "event-1",
            "Bob",
            allowed_labels={"Bob"},
        )
        assert saved["identity_label"] == "Bob"
        assert saved["identity_source"] == "manual"
    finally:
        library.close()
        recorder.stop()

    finalized = json.loads((session / "manifest.json").read_text(encoding="utf-8"))
    assert "manual_identity_labels" not in finalized["metadata"]
    library = RecordingLibrary(root=tmp_path, attendance_path=attendance_path)
    try:
        corrections, _revision = library._manual_identity_state()
        passages = library._recording_passage_events(
            finalized,
            manual_corrections=corrections,
        )
        assert passages[0]["identity_label"] == "Bob"
        assert passages[0]["identity_source"] == "manual"
    finally:
        library.close()


def test_compact_calendar_uses_inside_projection_and_survives_restart(tmp_path, monkeypatch):
    from pipeline.attendance.calendar import AttendanceCalendar
    root = tmp_path / "recordings"
    session = _make_recording(root)
    manifest_path = session / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["review_summary"]["known_labels"].append("Outside")
    manifest["review_summary"]["cameras"]["B"]["known_labels"] = ["Outside"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    library = RecordingLibrary(root=root)
    calendar = AttendanceCalendar(library, tmp_path / "journal.sqlite", tmp_path / "cache")
    try:
        first = calendar.month("2026-08")
        assert first == {
            "available": True,
            "month": "2026-08",
            "days": [{"date": "2026-08-25", "labels": ["Alice"]}],
        }

        def no_parse(*args, **kwargs):
            raise AssertionError("Unchanged calendar must not reopen any manifest")

        monkeypatch.setattr("pipeline.attendance.calendar.load_manifest", no_parse)
        restarted = AttendanceCalendar(library, tmp_path / "journal.sqlite", tmp_path / "cache")
        assert restarted.month("2026-08") == first
    finally:
        library.close()


def test_calendar_does_not_count_stale_name_for_journal_crossing(tmp_path):
    from pipeline.attendance.calendar import AttendanceCalendar
    from pipeline.attendance.store import AttendanceStore

    root = tmp_path / "recordings"
    path = _make_recording(root) / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["metadata"].update(linked_events=[], linked_event_ids=[])
    manifest["review_summary"].update(version=REVIEW_SUMMARY_VERSION, passage_events=[
        dict(event_id=key, status="confirmed", direction="entry", identity_label=label, at_seconds=.5)
        for key, label in (("known", "Stale"), ("other", "Other"))
    ])
    path.write_text(json.dumps(manifest), encoding="utf-8")
    store = AttendanceStore(tmp_path / "journal.sqlite")
    library = RecordingLibrary(root=root, attendance_path=store.path)
    try:
        cache = tmp_path / "cache"
        assert AttendanceCalendar(library, store.path, cache).month("2026-08")["days"][0]["labels"] == ["Other", "Stale"]
        occurred_at = datetime.fromisoformat(manifest["started_at"]).timestamp() + .5
        assert store.record_passage({
            "event_id": "known", "status": "confirmed", "direction": "entry",
            "identity_label": "Accepted", "timestamp_ms": (occurred_at - store._wall_clock_offset) * 1000,
        })
        store.flush()
        for location in (cache, tmp_path / "cold"):
            calendar = AttendanceCalendar(library, store.path, location)
            result = calendar.month("2026-08")
            history = calendar.history("2026-08-01", "2026-08-31")
            assert [(row["label"], row["unpaired"]) for row in history["rows"]] == [("Accepted", 1), ("Other", 1)]
            assert result["days"] == [{"date": "2026-08-25", "labels": ["Accepted", "Other"]}]
    finally:
        library.close()


def test_compact_calendar_refreshes_when_recording_store_changes(tmp_path):
    from pipeline.attendance.calendar import AttendanceCalendar
    root = tmp_path / "recordings"
    _make_recording(root, "20260825_120000_first")
    library = RecordingLibrary(root=root)
    calendar = AttendanceCalendar(library, tmp_path / "journal.sqlite", tmp_path / "cache")
    try:
        assert len(calendar.month("2026-08")["days"]) == 1
        second = _make_recording(root, "20260826_120000_second")
        assert len(calendar.month("2026-08")["days"]) == 2
        shutil.rmtree(second)
        assert len(calendar.month("2026-08")["days"]) == 1
    finally:
        library.close()


def test_catalog_and_calendar_refresh_manifest_rewritten_without_new_session(tmp_path, monkeypatch):
    from pipeline.attendance.calendar import AttendanceCalendar
    from pipeline.recording import library as recording_library

    clock = [120.0]
    monkeypatch.setattr(recording_library, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    root = tmp_path / "recordings"
    session = _make_recording(root)
    library = RecordingLibrary(root=root)
    calendar = AttendanceCalendar(library, tmp_path / "attendance.sqlite", tmp_path / "cache")
    try:
        assert library.list_day("2026-08-25", include_days=False)["recordings"][0]["known_labels"] == ["Alice"]
        assert calendar.month("2026-08")["days"][0]["labels"] == ["Alice"]

        root_mtime_ns = root.stat().st_mtime_ns
        manifest_path = session / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["review_summary"]["known_labels"].append("Charlie")
        manifest["review_summary"]["cameras"]["A"]["known_labels"].append("Charlie")
        manifest["metadata"]["linked_events"][0]["identity_label"] = "Charlie"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        assert root.stat().st_mtime_ns == root_mtime_ns

        assert library.list_day("2026-08-25", include_days=False)["recordings"][0]["known_labels"] == ["Alice"]
        assert calendar.month("2026-08")["days"][0]["labels"] == ["Alice"]

        clock[0] += 60.0
        assert library.list_day("2026-08-25", include_days=False)["recordings"][0]["known_labels"] == ["Alice", "Charlie"]
        assert calendar.month("2026-08")["days"][0]["labels"] == ["Charlie"]
    finally:
        library.close()


def test_day_refresh_reuses_unchanged_parsed_manifests(tmp_path, monkeypatch):
    from pipeline.recording import library as recording_library

    root = tmp_path / "recordings"
    first = _make_recording(root, "20260825_120000_first")
    library = RecordingLibrary(root=root)
    try:
        initial = library.list_day("2026-08-25", include_days=False)
        assert [item["session_id"] for item in initial["recordings"]] == [first.name]

        second = _make_recording(root, "20260825_130000_second")
        with library._session_lock:
            library._session_cache.clear()
        original_load_manifest = recording_library.load_manifest
        opened: list[str] = []

        def load_only_changed(session_dir):
            session_path = Path(session_dir)
            if session_path == first:
                raise AssertionError("unchanged manifest was reparsed")
            opened.append(session_path.name)
            return original_load_manifest(session_path)

        monkeypatch.setattr(recording_library, "load_manifest", load_only_changed)
        refreshed = library.list_day("2026-08-25", include_days=False)

        assert {item["session_id"] for item in refreshed["recordings"]} == {
            first.name,
            second.name,
        }
        assert opened == [second.name]
    finally:
        library.close()


def test_recording_calendar_refresh_reuses_unchanged_parsed_manifests(tmp_path, monkeypatch):
    from pipeline.recording import library as recording_library

    root = tmp_path / "recordings"
    _make_recording(root, "20260825_120000_first")
    clock = [120.0]
    monkeypatch.setattr(recording_library, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    library = RecordingLibrary(root=root)
    try:
        first = library.list_day_summaries()
        original_load_manifest = recording_library.load_manifest

        def fail_reparse(_session_dir):
            raise AssertionError("unchanged calendar manifest was reparsed")

        monkeypatch.setattr(recording_library, "load_manifest", fail_reparse)
        clock[0] += 60.0
        assert library.list_day_summaries() == first
        monkeypatch.setattr(recording_library, "load_manifest", original_load_manifest)
    finally:
        library.close()


def test_recording_calendar_prefers_recorder_retention_summary_without_manifest_scan(
    tmp_path, monkeypatch,
):
    root = tmp_path / "recordings"
    root.mkdir()
    status_path = tmp_path / "recorder-status.json"
    status_path.write_text(
        json.dumps({
            "root": str(root.resolve()),
            "retention": {
                "day_summaries": [
                    {"date": "2026-10-28", "coverage_seconds": 123.5},
                    {"date": "2026-10-27", "coverage_seconds": 456.0},
                ]
            },
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "pipeline.recording.library.load_manifest",
        lambda _session: (_ for _ in ()).throw(
            AssertionError("recorder-owned calendar must not scan manifests")
        ),
    )
    library = RecordingLibrary(root=root, recorder_status_path=status_path)
    try:
        payload = library.day_summaries_payload()
        assert payload["days"] == [
            {"date": "2026-10-28", "coverage_seconds": 123.5},
            {"date": "2026-10-27", "coverage_seconds": 456.0},
        ]
        unchanged = library.day_summaries_payload(
            requested_revision=payload["revision"]
        )
        assert unchanged == {
            "available": True,
            "revision": payload["revision"],
            "unchanged": True,
        }
    finally:
        library.close()


def test_compact_calendar_joins_journal_without_event_details_and_recovers_corrupt_cache(tmp_path):
    import sqlite3
    from pipeline.attendance.store import AttendanceStore
    from pipeline.attendance.calendar import AttendanceCalendar
    root = tmp_path / "recordings"
    _make_recording(root)
    journal = tmp_path / "journal.sqlite"
    AttendanceStore(journal)
    with sqlite3.connect(journal) as db:
        db.execute("INSERT INTO attendance_events (event_id, occurred_at, kind, subject_id, identity_label, certainty) VALUES (?,?,?,?,?,?)",
                   ("one", datetime(2026, 8, 25, 14).timestamp(), "entered", "known:Bob", "Bob", "confirmed"))
        db.execute("INSERT INTO attendance_events (event_id, occurred_at, kind, subject_id, identity_label, certainty) VALUES (?,?,?,?,?,?)",
                   ("two", datetime(2026, 8, 25, 14).timestamp(), "seen_outside", "known:Outside", "Outside", "observed"))
    library = RecordingLibrary(root=root)
    calendar = AttendanceCalendar(library, journal, tmp_path / "cache")
    try:
        first = calendar.month("2026-08")
        assert first["days"][0]["labels"] == ["Alice", "Bob"]
        next((tmp_path / "cache").glob("*.json")).write_text("broken")
        assert calendar.month("2026-08") == first
        with sqlite3.connect(journal) as db:
            db.execute("DELETE FROM attendance_events WHERE event_id='one'")
        assert calendar.month("2026-08")["days"][0]["labels"] == ["Alice"]
    finally:
        library.close()


def test_compact_calendar_reports_unavailable_archive_and_retries_partial_manifest(tmp_path):
    from pipeline.attendance.calendar import AttendanceCalendar
    root = tmp_path / "recordings"
    library = RecordingLibrary(root=root)
    calendar = AttendanceCalendar(library, tmp_path / "journal.sqlite", tmp_path / "cache")
    try:
        assert calendar.month("2026-08")["available"] is False
        session = _make_recording(root)
        manifest_path = session / "manifest.json"
        original = manifest_path.read_text()
        manifest_path.write_text("{")
        assert calendar.month("2026-08")["available"] is False
        manifest_path.write_text(original)
        recovered = calendar.month("2026-08")
        assert recovered["available"]
        assert recovered["days"][0]["labels"] == ["Alice"]
        with pytest.raises(ValueError):
            calendar.month("2026-13")
    finally:
        library.close()


def test_recording_library_prunes_inference_and_excludes_non_overlapping_previous_day(tmp_path):
    root = tmp_path / "recordings"
    prev_daytime = _make_recording(root, session_id="20260824_100000_prev")
    prev_midnight = _make_recording(root, session_id="20260824_235959_midnight")
    today = _make_recording(root, session_id="20260825_080000_today")
    for session, started_at in (
        (prev_daytime, "2026-08-24T10:00:00+07:00"),
        (prev_midnight, "2026-08-24T23:59:59+07:00"),
        (today, "2026-08-25T08:00:00+07:00"),
    ):
        manifest_path = session / "manifest.json"
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        payload["started_at"] = started_at
        payload.setdefault("metadata", {})["inference"] = {"blob": "x" * 4096}
        manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    library = RecordingLibrary(root=root)
    try:
        day = library.list_day("2026-08-25", include_days=False)
        assert {item["session_id"] for item in day["recordings"]} == {
            prev_midnight.name,
            today.name,
        }
        snapshot = library._day_cache["2026-08-25"]
        assert {session_dir.name for session_dir, _ in snapshot.manifests} == {
            prev_midnight.name,
            today.name,
        }
        assert prev_daytime.name not in library._session_cache
        for _session_dir, manifest in snapshot.manifests:
            assert "inference" not in (manifest.get("metadata") or {})
        prev = library.list_day("2026-08-24", include_days=False)
        assert {item["session_id"] for item in prev["recordings"]} == {
            prev_daytime.name,
            prev_midnight.name,
        }
        assert list(library._day_cache) == ["2026-08-24"]
    finally:
        library.close()
