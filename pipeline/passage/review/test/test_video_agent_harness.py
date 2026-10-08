import base64
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np
import pytest

from pipeline.passage.review.recordings import (
    adaptive_sample_times,
    apply_review_decisions,
    audit_review_state,
    benchmark_label_audit_packet,
    batch_first_look,
    catalog,
    day_plan,
    defer_review,
    exhaustive_review,
    init_review_state,
    label_review_batch,
    label_review,
    metadata_inspect,
    packet,
    plan_from_pixels,
    plan_from_samples,
    plan_from_safe_samples,
    promote_passage_review,
    wire_passage_benchmark_truth,
    save_sessions,
    wire_review_bundle,
    finish_sessions,
    freeze_recording_observations,
    refine_review_batch,
    release_review_claims_by_owner,
    resolve_deferred_by_reason,
    resolve_defer_review,
    retract_review,
    review_queue,
    triage_review_queue,
    storyboard,
    timeline_strip,
    trail,
    zoom,
    _motion_sample_times,
    _localized_motion,
    _build_dense_overviews,
    _compact_cli_result,
)
from pipeline.production.recording.writer import REVIEW_LEASE_MARKER


def test_batch_save_preserves_durable_truth_until_wiring_and_keeps_group_details(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    review_root = tmp_path / "reviews"
    decisions = []
    for number in (1, 2):
        session = root / f"20261002_01020{number}_abcd1234"
        session.mkdir(parents=True)
        _write_video(session / "camera_a.mp4", frames=20)
        _write_video(session / "camera_b.mp4", frames=20, offset=20)
        rows = []
        for index in range(20):
            row = {"sample_index": index, "tracks": {}}
            for slot in ("A", "B"):
                row[slot] = {"frame_index": 100 + index, "captured_at_ns": 1_000_000_000 + index * 100_000_000,
                             "engine_run_id": "run", "tracker_lifecycle": {}}
                row["tracks"][slot] = {"frame_size": [96, 54], "tracks": []}
            rows.append(row)
        (session / "samples.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        (session / "manifest.json").write_text(json.dumps({"samples_file": "samples.jsonl", "paired_samples": 20}))
        source = {role: hashlib.sha256((session / name).read_bytes()).hexdigest() for role, name in (("inside", "camera_a.mp4"), ("outside", "camera_b.mp4"))}
        decisions.append({"session_id": session.name, "source_videos": source,
            "decisions": [{"case_id": "group", "truth": "entry", "count": 2, "start_seconds": .5, "end_seconds": 1.5,
                           "details": {"scenario": "back to back", "track_fragments": [{"camera": "outside", "track_id": 3}, {"camera": "inside", "track_id": 9}]}},
                          {"action": "defer", "start_seconds": 1.6, "end_seconds": 1.9, "reason": "camera missed the trailing person"}]})
    staged = save_sessions(root, review_root, {"sessions": decisions})
    for row in staged["sessions"]:
        directory = review_root / row["session_id"]
        truth = json.loads((directory / "frozen_truth.json").read_text())
        assert [event["event_id"] for event in truth["events"]] == ["group:p01", "group:p02"]
        assert truth["events"][0]["details"]["track_fragments"][1]["track_id"] == 9
        state = json.loads((directory / "review.json").read_text())
        assert state.get("sweep", {}).get("status") != "complete"
        assert state["deferred_intervals"][0]["reason"] == "other"
        assert "trailing person" in state["deferred_intervals"][0]["notes"]
    archive = Path(staged["archive"])
    manifest = tmp_path / "benchmark.json"
    manifest.write_text(json.dumps({"sessions": []}))
    with pytest.raises(FileNotFoundError):
        wire_review_bundle(archive, tmp_path / "mirror", tmp_path / "missing.json")
    assert all((review_root / row["session_id"] / "frozen_truth.json").is_file() for row in staged["sessions"])
    wired = wire_review_bundle(archive, tmp_path / "mirror", manifest)
    # The same staged bytes are safe to retry after a transfer/completion failure.
    assert wire_review_bundle(archive, tmp_path / "mirror", manifest) == wired
    finished = finish_sessions(review_root, {"sessions": wired["sessions"], "archive": staged["archive"]})
    assert all(row["state"]["sweep"]["status"] == "complete" for row in finished["sessions"])
    assert not archive.exists()

    # Re-review replaces prior events/coverage, updates the same benchmark row,
    # and remains retryable without duplicating either events or retractions.
    revisions = [{**row, "replace": True, "decisions": [{"case_id": "group", "truth": "exit", "start_seconds": .6, "end_seconds": 1.2}]}
                 for row in decisions]
    # Existing pixel-replay entries retain their canonical filename and diagnostic
    # selection when migrated to the validated recorded-observation evidence.
    inventory = json.loads(manifest.read_text())
    legacy = inventory["sessions"][0]
    old_path = Path(legacy["ground_truth"])
    legacy_path = old_path.with_name("legacy-posthoc.json")
    old_truth = json.loads(old_path.read_text())
    old_truth["timebase"]["note"] = "earlier pixel review"
    legacy_path.write_text(json.dumps(old_truth))
    old_path.unlink()
    legacy.update({"ground_truth": str(legacy_path), "aggregate_metrics": False,
                   "source_dir": "old-pixels", "trace_dir": "old-perception-replay"})
    legacy.pop("evidence_origin", None)
    manifest.write_text(json.dumps(inventory))
    revised = save_sessions(root, review_root, {"sessions": revisions})
    corrected = wire_review_bundle(Path(revised["archive"]), tmp_path / "mirror", manifest)
    for row in json.loads(manifest.read_text())["sessions"]:
        truth = json.loads(Path(row["ground_truth"]).read_text())
        assert len(truth["events"]) == 1
        assert truth["events"][0]["direction"] == "exit"
        assert "exit" in row["source_tags"] and "entry" not in row["source_tags"]
    assert len(json.loads(manifest.read_text())["sessions"]) == 2
    refreshed = json.loads(manifest.read_text())["sessions"][0]
    assert refreshed["ground_truth"] == str(legacy_path)
    assert refreshed["aggregate_metrics"] is False
    assert refreshed["evidence_origin"] == "recorded_person_metadata"
    assert "source_dir" not in refreshed
    states = [(review_root / row["session_id"] / "review.json").read_text() for row in revisions]
    retried = save_sessions(root, review_root, {"sessions": revisions})
    assert [(review_root / row["session_id"] / "review.json").read_text() for row in revisions] == states
    finish_sessions(review_root, {"sessions": corrected["sessions"], "archive": revised["archive"]})
    Path(retried["archive"]).unlink()

    invalid = {**revisions[0], "decisions": [{"truth": "invalid", "start_seconds": .5, "end_seconds": 1}]}
    before = (review_root / invalid["session_id"] / "review.json").read_text()
    with pytest.raises(ValueError, match="invalid truth"):
        save_sessions(root, review_root, {"sessions": [invalid]})
    assert (review_root / invalid["session_id"] / "review.json").read_text() == before

    # Withdrawing all labels into a defer also removes their active benchmark truth.
    deferred = {**revisions[0], "decisions": [{"action": "defer", "start_seconds": .5, "end_seconds": 1.5, "reason": "insufficient visual evidence"}]}
    staged_defer = save_sessions(root, review_root, {"sessions": [deferred]})
    remaining = json.loads(manifest.read_text())["sessions"]
    withdrawn_path = Path(next(row["ground_truth"] for row in remaining if row["session_id"] == deferred["session_id"]))
    wired_defer = wire_review_bundle(Path(staged_defer["archive"]), tmp_path / "mirror", manifest)
    assert wired_defer["sessions"][0]["benchmark_wired"] is False
    assert not withdrawn_path.exists()
    assert len(json.loads(manifest.read_text())["sessions"]) == 1
    finish_sessions(review_root, {"sessions": wired_defer["sessions"], "archive": staged_defer["archive"]})


def test_dense_overviews_chunk_long_native_sequences(tmp_path: Path) -> None:
    sheet_dir = tmp_path / "sheet"
    sheet_dir.mkdir()
    pages = []
    for index in range(5):
        page = sheet_dir / f"page_{index + 1:03d}.jpg"
        assert cv2.imwrite(str(page), np.full((100, 160, 3), index * 20, dtype=np.uint8))
        pages.append(page)

    overviews = _build_dense_overviews(pages, tmp_path, "session", pages_per_overview=4)

    assert [path.name for path in overviews] == [
        "dense_overview_session_001.jpg",
        "dense_overview_session_002.jpg",
    ]
    first = cv2.imread(str(overviews[0]))
    second = cv2.imread(str(overviews[1]))
    assert first is not None and first.shape[0] < 500
    assert second is not None and second.shape[0] < 250


def test_benchmark_label_audit_packet_renders_frozen_intervals(tmp_path: Path) -> None:
    session = tmp_path / "20261002_010203_abcd1234"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=10.0, frames=40)
    _write_video(session / "camera_b.mp4", fps=10.0, frames=40, offset=20)
    truth = tmp_path / "truth.json"
    truth.write_text(json.dumps({
        "session_id": session.name,
        "review": {
            "kind": "video_agent_review",
            "reviewer_kind": "agent_visual_review",
            "candidate_output_opened_before_truth": False,
            "selection_integrity": "candidate_blind_navigation",
        },
        "source_videos": {
            "inside": {"sha256": "a" * 64, "fps": 10.0, "frames": 40},
            "outside": {"sha256": "b" * 64, "fps": 10.0, "frames": 40},
        },
        "events": [{
            "event_id": "entry-1",
            "direction": "entry",
            "start_seconds": 0.8,
            "end_seconds": 1.4,
        }],
        "hard_negative_intervals": [{
            "start_seconds": 2.0,
            "end_seconds": 2.8,
        }],
    }), encoding="utf-8")
    manifest = tmp_path / "benchmark.json"
    manifest.write_text(json.dumps({
        "sessions": [{
            "session_id": session.name,
            "split": "diagnostic",
            "aggregate_metrics": True,
            "source_dir": str(session),
            "ground_truth": str(truth),
        }],
    }), encoding="utf-8")
    output_dir = tmp_path / "audit"

    result = benchmark_label_audit_packet(
        manifest,
        output_dir,
        frames_per_interval=4,
        camera_width=160,
        intervals_per_page=2,
        workers=1,
    )

    assert result["summary"] == {
        "session_count": 1,
        "source_ready_session_count": 1,
        "source_unavailable_session_count": 0,
        "interval_count": 2,
        "page_count": 1,
    }
    row = result["sessions"][0]
    assert row["status"] == "ready"
    assert row["candidate_output_opened_before_truth"] is False
    assert row["selection_integrity"] == "candidate_blind_navigation"
    assert row["minimum_source_fps"] == 10.0
    assert [interval["kind"] for interval in row["intervals"]] == ["crossing", "hard_negative"]
    page = Path(row["pages"][0]["path"])
    assert page.is_file()
    assert cv2.imread(str(page)) is not None
    assert (output_dir / "index.json").is_file()


def test_benchmark_label_audit_packet_rejects_unknown_session_filter(tmp_path: Path) -> None:
    manifest = tmp_path / "benchmark.json"
    manifest.write_text(json.dumps({
        "sessions": [{
            "session_id": "known",
            "ground_truth": str(tmp_path / "missing.json"),
        }],
    }), encoding="utf-8")

    with pytest.raises(ValueError, match="benchmark session ids not found"):
        benchmark_label_audit_packet(
            manifest,
            tmp_path / "audit",
            session_ids=["unknown"],
        )


def test_benchmark_label_audit_packet_keeps_labels_when_source_is_unavailable(tmp_path: Path) -> None:
    truth = tmp_path / "truth.json"
    truth.write_text(json.dumps({
        "session_id": "legacy",
        "review": {"kind": "legacy_manual_review"},
        "source_videos": {
            "inside": {"sha256": "a" * 64, "fps": 30.0, "frames": 90},
            "outside": {"sha256": "b" * 64, "fps": 30.0, "frames": 90},
        },
        "events": [{
            "event_id": "exit-1",
            "direction": "exit",
            "start_seconds": 1.0,
            "end_seconds": 1.5,
        }],
        "hard_negative_intervals": [{
            "start_seconds": 0.0,
            "end_seconds": 0.8,
        }],
    }), encoding="utf-8")
    manifest = tmp_path / "benchmark.json"
    manifest.write_text(json.dumps({
        "sessions": [{
            "session_id": "legacy",
            "split": "diagnostic",
            "aggregate_metrics": False,
            "ground_truth": str(truth),
        }],
    }), encoding="utf-8")

    result = benchmark_label_audit_packet(manifest, tmp_path / "audit", workers=1)

    assert result["summary"]["interval_count"] == 2
    assert result["summary"]["source_unavailable_session_count"] == 1
    row = result["sessions"][0]
    assert row["status"] == "source_unavailable"
    assert [interval["status"] for interval in row["intervals"]] == [
        "source_unavailable",
        "source_unavailable",
    ]
    assert row["pages"] == []


def _write_video(path: Path, *, fps: float = 10.0, frames: int = 20, offset: int = 0) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 90))
    assert writer.isOpened()
    try:
        for index in range(frames):
            image = np.zeros((90, 160, 3), dtype=np.uint8)
            image[:, :, :] = (index * 7 + offset) % 255
            cv2.putText(image, str(index), (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            writer.write(image)
    finally:
        writer.release()


def test_resolve_deferred_by_reason_filters_exact_reason_and_prefix(tmp_path: Path) -> None:
    review_root = tmp_path / "reviews"
    rows = (
        ("20260922_a", "camera_occluded", "defer-a"),
        ("20260922_b", "needs_native", "defer-b"),
        ("20260923_c", "camera_occluded", "defer-c"),
    )
    for session_id, reason, defer_id in rows:
        review_dir = review_root / session_id
        review_dir.mkdir(parents=True)
        (review_dir / "review.json").write_text(json.dumps({
            "deferred_intervals": [{
                "defer_id": defer_id,
                "status": "deferred",
                "start_seconds": 1.0,
                "end_seconds": 2.0,
                "reason": reason,
            }],
            "findings": [],
            "reviewed_intervals": [],
        }), encoding="utf-8")

    dry = resolve_deferred_by_reason(
        review_root,
        reason="camera_occluded",
        resolution_reason="terminal unknown",
        session_prefix="20260922_",
        dry_run=True,
    )
    assert dry["matched_count"] == 1
    assert dry["resolved_count"] == 0
    assert json.loads((review_root / "20260922_a" / "review.json").read_text(encoding="utf-8"))[
        "deferred_intervals"
    ][0]["status"] == "deferred"

    applied = resolve_deferred_by_reason(
        review_root,
        reason="camera_occluded",
        resolution_reason="terminal unknown",
        session_prefix="20260922_",
    )
    assert applied["matched_count"] == 1
    assert applied["resolved_count"] == 1
    assert applied["matched_session_count"] == 1
    assert json.loads((review_root / "20260922_a" / "review.json").read_text(encoding="utf-8"))[
        "deferred_intervals"
    ][0]["status"] == "resolved"
    assert json.loads((review_root / "20260922_b" / "review.json").read_text(encoding="utf-8"))[
        "deferred_intervals"
    ][0]["status"] == "deferred"
    assert json.loads((review_root / "20260923_c" / "review.json").read_text(encoding="utf-8"))[
        "deferred_intervals"
    ][0]["status"] == "deferred"


def test_audit_review_state_ignores_scratch_and_reports_incomplete_state(tmp_path: Path) -> None:
    review_root = tmp_path / "reviews"
    reviewed = review_root / "20260922_010203_abcd1234"
    terminal = review_root / "20260922_020304_1234abcd"
    zero = review_root / "20260922_030405_deadbeef"
    active_defer = review_root / "20260922_040506_cafebabe"
    legacy_certified = review_root / "20260922_045607_facefeed"
    scratch = review_root / "20260922_050607_abcdef12_scratch"
    for path in (reviewed, terminal, zero, active_defer, legacy_certified, scratch):
        path.mkdir(parents=True)

    reviewed.joinpath("review.json").write_text(json.dumps({
        "review": {"selection_integrity": "candidate_blind_navigation"},
        "findings": [{"status": "reviewed"}],
        "reviewed_intervals": [{"start_seconds": 1.0, "end_seconds": 2.0}],
        "deferred_intervals": [],
    }), encoding="utf-8")
    terminal.joinpath("review.json").write_text(json.dumps({
        "review": {"selection_integrity": "passage_output_selected_audit"},
        "findings": [],
        "reviewed_intervals": [],
        "deferred_intervals": [{
            "status": "resolved",
            "reason": "source_unavailable",
            "resolution_reason": "terminal UNKNOWN: source expired",
        }],
    }), encoding="utf-8")
    zero.joinpath("review.json").write_text(json.dumps({
        "review": {"selection_integrity": "candidate_blind_navigation"},
        "findings": [],
        "reviewed_intervals": [],
        "deferred_intervals": [],
    }), encoding="utf-8")
    active_defer.joinpath("review.json").write_text(json.dumps({
        "review": {"selection_integrity": "candidate_blind_navigation"},
        "findings": [],
        "reviewed_intervals": [],
        "deferred_intervals": [{"status": "deferred", "reason": "needs_native"}],
    }), encoding="utf-8")
    legacy_certified.joinpath("review.json").write_text(json.dumps({
        "findings": [{"status": "reviewed"}],
        "reviewed_intervals": [{"start_seconds": 2.0, "end_seconds": 3.0}],
        "deferred_intervals": [],
    }), encoding="utf-8")
    scratch.joinpath("review.json").write_text("{}", encoding="utf-8")

    benchmark_manifest = tmp_path / "benchmark.json"
    benchmark_manifest.write_text(json.dumps({
        "sessions": [{"session_id": legacy_certified.name}],
    }), encoding="utf-8")

    claim_dir = review_root / ".claims" / reviewed.name
    claim_dir.mkdir(parents=True)
    claim_dir.joinpath("claim.json").write_text(json.dumps({
        "session_id": reviewed.name,
        "owner": "audit-test",
        "expires_at_unix": time.time() + 60.0,
    }), encoding="utf-8")

    result = audit_review_state(
        review_root,
        date="2026-09-22",
        benchmark_manifest=benchmark_manifest,
    )

    assert result["canonical_session_count"] == 5
    assert result["complete"] is False
    assert result["zero_state_session_ids"] == [zero.name]
    assert result["active_deferrals"] == [{"session_id": active_defer.name, "count": 1}]
    assert [row["session_id"] for row in result["active_claims"]] == [reviewed.name]
    assert result["certified_legacy_provenance_session_ids"] == [legacy_certified.name]
    assert result["missing_provenance_session_ids"] == []
    terminal_row = next(row for row in result["rows"] if row["session_id"] == terminal.name)
    assert terminal_row["state"] == "terminalized"
    assert terminal_row["terminal_source_unavailable_count"] == 1
    assert scratch.name not in {row["session_id"] for row in result["rows"]}


def _write_moving_video(path: Path, *, fps: float = 10.0, frames: int = 30, reverse: bool = False) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 90))
    assert writer.isOpened()
    try:
        for index in range(frames):
            image = np.zeros((90, 160, 3), dtype=np.uint8)
            x = 10 + int(120 * index / max(1, frames - 1))
            if reverse:
                x = 150 - x
            cv2.rectangle(image, (x, 50), (min(159, x + 18), 89), (255, 255, 255), -1)
            writer.write(image)
    finally:
        writer.release()


def _write_flat_video(
    path: Path,
    *,
    fps: float = 10.0,
    frames: int = 30,
    value: tuple[int, int, int] = (18, 35, 48),
) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 90))
    assert writer.isOpened()
    try:
        image = np.zeros((90, 160, 3), dtype=np.uint8)
        image[:, :, :] = value
        for _ in range(frames):
            writer.write(image)
    finally:
        writer.release()


def test_timeline_flags_sustained_low_texture_camera_for_triage_only(tmp_path: Path) -> None:
    session = tmp_path / "session"
    session.mkdir()
    _write_flat_video(session / "camera_a.mp4", fps=10.0, frames=30)
    _write_moving_video(session / "camera_b.mp4", fps=10.0, frames=30)

    result = timeline_strip(
        session,
        tmp_path / "timeline",
        start_seconds=0.0,
        end_seconds=2.0,
        frame_budget=8,
        camera_width=220,
    )

    summary = result["summary"]
    assert "possible_low_texture_occlusion:inside" in summary["quality_flags"]
    assert "possible_low_texture_occlusion:outside" not in summary["quality_flags"]
    assert summary["camera_quality"]["inside"]["possible_low_texture_occlusion"] is True
    assert summary["camera_quality"]["outside"]["possible_low_texture_occlusion"] is False
    assert "triage-only" in summary["quality_note"]


def test_exhaustive_review_chunks_full_clip_without_sidecars(tmp_path: Path) -> None:
    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=10.0, frames=100, offset=0)
    _write_video(session / "camera_b.mp4", fps=10.0, frames=100, offset=50)
    out = tmp_path / "review"

    result = exhaustive_review(
        session,
        out,
        sample_fps=5.0,
        max_frames_per_chunk=16,
        camera_width=160,
        columns=2,
        tiles_per_page=8,
    )

    assert result["mode"] == "blind"
    assert result["summary"]["full_span_rendered"] is True
    assert result["summary"]["every_saved_frame_rendered"] is False
    assert result["summary"]["unique_saved_frames_rendered"]["A"] < 100
    assert result["summary"]["source_frame_counts"]["A"] == 100
    assert result["summary"]["source_fps"] == 10.0
    assert result["summary"]["sampling_step_seconds"] == 0.2
    assert result["summary"]["chunk_count"] >= 3
    assert (out / "review.json").is_file()
    review = json.loads((out / "review.json").read_text(encoding="utf-8"))
    assert review["review"]["candidate_output_opened_before_truth"] is False
    assert review["review"]["selection_integrity"] == "candidate_blind_review_packet"
    assert (out / "index.json").is_file()
    assert all(Path(page["path"]).is_file() for chunk in result["chunks"] for page in chunk["pages"])


def test_catalog_uses_compact_review_summary_without_video_decode(tmp_path: Path) -> None:
    quiet = tmp_path / "quiet"
    active = tmp_path / "active"
    quiet.mkdir(); active.mkdir()
    (quiet / "manifest.json").write_text(json.dumps({"duration_seconds": 30, "review_summary": {"has_people": False, "peak_people": 0, "passage_events": []}}), encoding="utf-8")
    (active / "manifest.json").write_text(json.dumps({"duration_seconds": 30, "review_summary": {"has_people": True, "peak_people": 2, "known_labels": ["Ada"], "known_count": 1, "passage_events": [
        {"event_id": "old", "at_seconds": -50},
        {"event_id": "new", "at_seconds": 12.5},
    ]}}), encoding="utf-8")

    result = catalog(tmp_path)

    assert result["sessions"][0]["session_id"] == "active"
    assert result["sessions"][0]["passage_event_count"] == 1
    assert result["summary"]["sessions_with_people"] == 1



def test_blind_catalog_exposes_person_activity_but_hides_candidate_outputs(tmp_path: Path) -> None:
    active = tmp_path / "20260929_090000_active"
    active.mkdir()
    (active / "manifest.json").write_text(json.dumps({
        "duration_seconds": 120,
        "target_fps": 15,
        "metadata": {"retention_class": "event", "validation_audit": True},
        "review_summary": {
            "has_people": True,
            "peak_people": 4,
            "first_person_at_seconds": 3.5,
            "last_person_at_seconds": 99.0,
            "known_labels": ["Sensitive Name"],
            "known_count": 1,
            "passage_events": [{"event_id": "candidate", "at_seconds": 10.0}],
        },
    }), encoding="utf-8")

    result = catalog(tmp_path, mode="blind", interesting_only=True)

    assert result["metadata_policy"] == "person_activity_metadata_only_candidate_passage_output_hidden"
    assert result["summary"]["sessions_with_people"] == 1
    assert "sessions_with_in_clip_passage_events" not in result["summary"]
    row = result["sessions"][0]
    assert row["has_people"] is True
    assert row["peak_people"] == 4
    assert row["duration_seconds"] == 120.0
    assert row["target_fps"] == 15.0
    assert row["retention_class"] == "event"
    assert row["validation_audit"] is True
    assert "known_labels" not in row
    assert "known_count" not in row
    assert "passage_event_count" not in row


def test_catalog_prefers_source_indexed_coverage_duration(tmp_path: Path) -> None:
    session = tmp_path / "20260929_090000_active"
    session.mkdir()
    (session / "manifest.json").write_text(json.dumps({
        "duration_seconds": 120.0,
        "paired_samples": 180,
        "timing": {
            "quality": "source_indexed",
            "sample_count": 180,
            "coverage_duration_seconds": 12.0,
        },
        "review_summary": {
            "has_people": True,
            "peak_people": 1,
            "passage_events": [],
        },
    }), encoding="utf-8")

    result = catalog(tmp_path, mode="blind", interesting_only=True)

    assert result["sessions"][0]["duration_seconds"] == 12.0
    assert result["summary"]["total_duration_seconds"] == 12.0


def test_catalog_can_filter_one_day_and_skip_quiet_sessions(tmp_path: Path) -> None:
    rows = {
        "20260929_090000_active": {"has_people": True, "peak_people": 2},
        "20260929_100000_quiet": {"has_people": False, "peak_people": 0},
        "20260928_090000_other": {"has_people": True, "peak_people": 1},
    }
    for name, summary in rows.items():
        session = tmp_path / name
        session.mkdir()
        (session / "manifest.json").write_text(json.dumps({
            "duration_seconds": 60,
            "review_summary": summary | {"passage_events": []},
        }), encoding="utf-8")

    result = catalog(tmp_path, date="2026-09-29", interesting_only=True)

    assert [row["session_id"] for row in result["sessions"]] == ["20260929_090000_active"]
    assert result["summary"]["total_session_count"] == 2
    assert result["summary"]["people_session_duration_seconds"] == 60.0


def test_day_plan_prioritizes_passage_events_but_keeps_no_event_activity(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    root.mkdir()
    event = root / "20260924_090000_event"
    active = root / "20260924_100000_active"
    quiet = root / "20260924_110000_quiet"
    other = root / "20260925_090000_other"
    for session in (event, active, quiet, other):
        session.mkdir()
    (event / "manifest.json").write_text(json.dumps({
        "duration_seconds": 20,
        "review_summary": {
            "has_people": True,
            "peak_people": 2,
            "first_person_at_seconds": 2,
            "last_person_at_seconds": 15,
            "passage_events": [
                {"event_id": "p1", "at_seconds": 9, "direction": "entry", "confidence": 0.9},
                {"event_id": "p2", "at_seconds": 11, "direction": "entry", "confidence": 0.8},
            ],
        },
    }), encoding="utf-8")
    (active / "manifest.json").write_text(json.dumps({
        "duration_seconds": 30,
        "review_summary": {
            "has_people": True,
            "peak_people": 3,
            "first_person_at_seconds": 4,
            "last_person_at_seconds": 21,
            "passage_events": [],
        },
    }), encoding="utf-8")
    (active / "camera_a.mp4").write_bytes(b"inside")
    (active / "camera_b.mp4").write_bytes(b"outside-data")
    (quiet / "manifest.json").write_text(json.dumps({
        "duration_seconds": 40,
        "review_summary": {"has_people": False, "peak_people": 0, "passage_events": []},
    }), encoding="utf-8")
    (other / "manifest.json").write_text(json.dumps({
        "duration_seconds": 50,
        "review_summary": {"has_people": True, "peak_people": 1, "passage_events": []},
    }), encoding="utf-8")
    benchmark = tmp_path / "benchmark.json"
    benchmark.write_text(json.dumps({"sessions": [{"session_id": event.name}]}), encoding="utf-8")

    result = day_plan(root, date="2026-09-24", benchmark_manifest=benchmark, review_root=tmp_path / "reviews")

    assert result["summary"]["total_session_count"] == 3
    assert result["summary"]["quiet_session_count"] == 1
    assert result["summary"]["passage_event_count"] == 2
    assert result["summary"]["passage_event_window_count"] == 1
    assert result["summary"]["certified_session_count"] == 1
    assert [row["kind"] for row in result["candidates"]] == ["person_activity_without_passage"]
    assert result["summary"]["actionable_candidate_count"] == 1
    assert result["next_action"]["source_bytes"] == len(b"inside") + len(b"outside-data")
    certified = next(row for row in result["sessions"] if row["session_id"] == event.name)
    assert certified["passage_event_window_count"] == 1


def test_day_plan_does_not_repeat_already_reviewed_passage_events(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    session = root / "20260924_090000_event"
    session.mkdir(parents=True)
    (session / "manifest.json").write_text(json.dumps({
        "duration_seconds": 20,
        "review_summary": {
            "has_people": True,
            "peak_people": 2,
            "first_person_at_seconds": 2,
            "last_person_at_seconds": 15,
            "passage_events": [
                {"event_id": "p1", "at_seconds": 5, "direction": "entry"},
                {"event_id": "p2", "at_seconds": 14, "direction": "exit"},
            ],
        },
    }), encoding="utf-8")
    reviews = tmp_path / "reviews" / f"{session.name}-audit"
    reviews.mkdir(parents=True)
    (reviews / "review.json").write_text(json.dumps({
        "reviewed_intervals": [{"start_seconds": 3, "end_seconds": 7}],
        "findings": [{
            "case_id": "p1-review",
            "status": "reviewed",
            "truth": "crossing",
            "start_seconds": 4,
            "end_seconds": 6,
        }],
    }), encoding="utf-8")

    result = day_plan(root, date="2026-09-24", benchmark_manifest=None, review_root=tmp_path / "reviews")

    assert result["summary"]["reviewed_passage_event_count"] == 1
    event_candidates = [row for row in result["candidates"] if row["kind"] == "passage_event"]
    assert len(event_candidates) == 1
    assert [event["event_id"] for event in event_candidates[0]["events"]] == ["p2"]


def test_day_plan_treats_frozen_review_as_complete_without_manifest_membership(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    session = root / "20260924_090000_frozen"
    session.mkdir(parents=True)
    (session / "manifest.json").write_text(json.dumps({
        "duration_seconds": 20,
        "review_summary": {
            "has_people": True,
            "peak_people": 1,
            "first_person_at_seconds": 2,
            "last_person_at_seconds": 12,
            "passage_events": [],
        },
    }), encoding="utf-8")
    review_dir = tmp_path / "reviews" / session.name
    review_dir.mkdir(parents=True)
    (review_dir / "review.json").write_text(json.dumps({
        "review": {"selection_integrity": "candidate_blind_navigation"},
        "reviewed_intervals": [{"start_seconds": 1.0, "end_seconds": 3.0}],
        "findings": [{
            "case_id": "negative-1",
            "status": "reviewed",
            "truth": "no_crossing",
            "start_seconds": 1.0,
            "end_seconds": 3.0,
        }],
    }), encoding="utf-8")
    (review_dir / "frozen_truth.json").write_text("{}", encoding="utf-8")

    result = day_plan(
        root,
        date="2026-09-24",
        benchmark_manifest=None,
        review_root=tmp_path / "reviews",
        selection_integrity="candidate_blind_navigation",
    )

    assert result["summary"]["certified_session_count"] == 1
    assert result["candidates"] == []


def test_init_review_state_creates_only_authoritative_review_json(tmp_path: Path) -> None:
    session = tmp_path / "20260924_090000_init"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=10.0, frames=20)
    _write_video(session / "camera_b.mp4", fps=10.0, frames=20, offset=20)
    review_root = tmp_path / "reviews"

    result = init_review_state(session, review_root=review_root)

    review_dir = review_root / session.name
    assert Path(result["review_path"]) == review_dir / "review.json"
    assert result["resumed"] is False
    assert sorted(path.name for path in review_dir.iterdir()) == ["review.json"]
    saved = json.loads((review_dir / "review.json").read_text(encoding="utf-8"))
    assert saved["review"]["selection_integrity"] == "candidate_blind_navigation"
    assert saved["findings"] == []
    claimed = init_review_state(session, review_root=review_root, claim_owner="source-review")
    assert claimed["claim"]["owner"] == "source-review"
    assert (session / REVIEW_LEASE_MARKER).is_file()
    with pytest.raises(ValueError, match="already claimed"):
        init_review_state(session, review_root=review_root, claim_owner="other-reviewer")
    release_review_claims_by_owner(review_root, owner="source-review")
    assert not (session / REVIEW_LEASE_MARKER).exists()

    label_review(Path(result["review_path"]), truth="entry", start_seconds=0.2, end_seconds=0.4)
    before = json.loads(Path(result["review_path"]).read_text(encoding="utf-8"))
    moved = tmp_path / "new owner" / session.name
    moved.parent.mkdir()
    session.rename(moved)
    resumed = init_review_state(moved, review_root=review_root)
    after = json.loads(Path(resumed["review_path"]).read_text(encoding="utf-8"))
    assert resumed["resumed"] is True
    assert after["session"] == str(moved.resolve())
    assert after["source_fingerprints"][0]["path"] == str((moved / "camera_a.mp4").resolve())
    assert after["findings"] == before["findings"]
    assert after["review"] == before["review"]

    _write_video(moved / "camera_a.mp4", fps=10.0, frames=20, offset=80)
    with pytest.raises(ValueError, match="different source bytes"):
        init_review_state(moved, review_root=review_root, claim_owner="failed-review")
    assert json.loads(Path(resumed["review_path"]).read_text(encoding="utf-8")) == after
    assert not (moved / REVIEW_LEASE_MARKER).exists()
    assert not (review_root / ".claims" / moved.name).exists()


def test_wire_passage_benchmark_truth_derives_aggregate_eligibility(tmp_path: Path) -> None:
    session = tmp_path / "20261001_120000_abcdef12"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=15.0, frames=30)
    _write_video(session / "camera_b.mp4", fps=15.0, frames=30, offset=20)
    review_root = tmp_path / "reviews"
    state = init_review_state(session, review_root=review_root)
    review = Path(state["review_path"])
    label_review(
        review,
        truth="entry",
        start_seconds=0.5,
        end_seconds=1.0,
        camera_role="both",
    )
    truth = tmp_path / "frozen_truth.json"
    promote_passage_review(review, truth, require_provenance=True)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"sessions": []}), encoding="utf-8")

    result = wire_passage_benchmark_truth(
        truth,
        source_dir=session,
        manifest_path=manifest,
        ground_truth_dir=tmp_path / "ground_truth",
    )

    assert result["aggregate_metrics"] is True
    saved = json.loads(manifest.read_text(encoding="utf-8"))
    row = saved["sessions"][0]
    assert row["session_id"] == session.name
    assert row["aggregate_metrics"] is True
    assert "entry" in row["source_tags"]
    assert "candidate_output_hidden" in row["source_tags"]


def test_wire_passage_benchmark_truth_keeps_low_rate_review_diagnostic(tmp_path: Path) -> None:
    session = tmp_path / "20261001_120100_abcdef34"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=2.0, frames=12)
    _write_video(session / "camera_b.mp4", fps=2.0, frames=12, offset=20)
    state = init_review_state(session, review_root=tmp_path / "reviews")
    review = Path(state["review_path"])
    label_review(
        review,
        truth="no_crossing",
        start_seconds=0.5,
        end_seconds=1.5,
        camera_role="both",
    )
    truth = tmp_path / "frozen_truth.json"
    promote_passage_review(review, truth, require_provenance=True)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"sessions": []}), encoding="utf-8")

    result = wire_passage_benchmark_truth(
        truth,
        source_dir=session,
        manifest_path=manifest,
        ground_truth_dir=tmp_path / "ground_truth",
    )

    assert result["aggregate_metrics"] is False
    row = json.loads(manifest.read_text(encoding="utf-8"))["sessions"][0]
    assert row["aggregate_metrics"] is False
    assert "below the 10 FPS aggregate floor" in row["aggregation_note"]


def test_saved_recorded_observations_benchmark_after_pixels_are_deleted(tmp_path: Path) -> None:
    from pipeline.passage.training.installed_benchmark import audit_installed_suite
    from pipeline.passage.training.installed_evaluation import evaluate_installed_scene_crossing
    session = tmp_path / "20261001_120000_observations"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=10, frames=20)
    _write_video(session / "camera_b.mp4", fps=10, frames=20, offset=20)
    rows = []
    for index in range(20):
        timestamp = 1_000_000_000_000 + index * 125_000_000 + (2_000_000_000 if index >= 10 else 0)
        row = {"sample_index": index, "tracks": {}}
        for slot, skew in (("A", 0), ("B", 5_000_000)):
            row[slot] = {"frame_index": 100 + index, "captured_at_ns": timestamp + skew,
                         "detections": [[10, 12, 25, 38, .9, 0]],
                         "recording_available": True,
                         "engine_run_id": "test-run", "tracker_lifecycle": {
                             "active_track_ids": [1], "lost_track_ids": []}}
            row["tracks"][slot] = {"frame_size": [96, 54], "tracks": [{
                "track_id": 1, "bbox": [10, 12, 25, 38], "confidence": .9,
                "track_association": {"stage": "high", "cost": .1},
                "label": "private-identity", "person_id": "private-person",
            }]}
        rows.append(row)
    (session / "samples.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (session / "manifest.json").write_text(json.dumps({"samples_file": "samples.jsonl", "paired_samples": 20}))
    state = init_review_state(session, review_root=tmp_path / "reviews")
    label_review(Path(state["review_path"]), truth="no_crossing", start_seconds=.5,
                 end_seconds=1.5, camera_role="both")
    truth_path = tmp_path / "frozen_truth.json"
    promote_passage_review(Path(state["review_path"]), truth_path, require_provenance=True)
    observations = tmp_path / "observations"
    freeze_recording_observations(session, truth_path, observations)
    for video in session.glob("*.mp4"):
        video.unlink()
    manifest = tmp_path / "benchmark.json"
    manifest.write_text(json.dumps({"sessions": []}))
    wire_passage_benchmark_truth(truth_path, trace_dir=observations, manifest_path=manifest,
                                ground_truth_dir=tmp_path / "truth")
    row = json.loads(manifest.read_text())["sessions"][0]
    assert "source_dir" not in row
    with gzip.open(observations / "camera_A.samples.jsonl.gz", "rt") as handle:
        frozen = [json.loads(line) for line in handle]
    assert "private-" not in json.dumps(frozen)
    assert frozen[11]["A"]["captured_at_ns"] == 3_375_000_000
    assert frozen[11]["A"]["frame_index"] == 11
    assert frozen[11]["A"]["source_frame_index"] == 111
    assert frozen[11]["A"]["detections"] == [[10, 12, 25, 38, .9, 0]]
    assert frozen[11]["A"]["recording_available"] is True
    assert frozen[11]["tracks"]["A"]["tracks"][0]["track_association"]["cost"] == .1
    audit = audit_installed_suite(manifest_path=manifest)
    assert audit["errors"] == []
    from pipeline.production.config import load_production_config, PRODUCTION_CONFIG_PATH
    model_path = Path(load_production_config(PRODUCTION_CONFIG_PATH).passage.model_path)
    result = evaluate_installed_scene_crossing(
        trace_dir=observations, ground_truth_path=Path(row["ground_truth"]),
        model_path=model_path)
    assert "original capture cadence" in result["evidence_scope"]
    assert json.loads(truth_path.read_text())["hard_negative_intervals"][0]["end_seconds"] == 1.5
    (observations / "camera_A.samples.jsonl.gz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="observation bytes"):
        evaluate_installed_scene_crossing(
            trace_dir=observations, ground_truth_path=truth_path,
            model_path=model_path)


def test_completed_deferred_review_is_not_requeued(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    session = root / "20260924_090000_unknown"
    session.mkdir(parents=True)
    _write_video(session / "camera_a.mp4", fps=10.0, frames=20)
    _write_video(session / "camera_b.mp4", fps=10.0, frames=20, offset=20)
    (session / "manifest.json").write_text(json.dumps({
        "duration_seconds": 2.0,
        "review_summary": {
            "has_people": True,
            "peak_people": 1,
            "first_person_at_seconds": 0.2,
            "last_person_at_seconds": 1.8,
            "passage_events": [],
        },
    }), encoding="utf-8")
    reviews = tmp_path / "reviews"
    state = init_review_state(session, review_root=reviews)
    apply_review_decisions(
        Path(state["review_path"]),
        decisions=[{
            "action": "defer",
            "start_seconds": 0.2,
            "end_seconds": 1.8,
            "reason": "ambiguous",
        }],
        complete=True,
    )

    result = day_plan(
        root,
        date="2026-09-24",
        benchmark_manifest=None,
        review_root=reviews,
        selection_integrity="candidate_blind_navigation",
    )

    assert result["summary"]["completed_review_session_count"] == 1
    assert result["candidates"] == []


def test_day_plan_can_filter_to_candidate_blind_navigation(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    event = root / "20260924_090000_event"
    active = root / "20260924_100000_active"
    for session in (event, active):
        session.mkdir(parents=True)
    (event / "manifest.json").write_text(json.dumps({
        "duration_seconds": 20,
        "review_summary": {
            "has_people": True,
            "peak_people": 1,
            "passage_events": [
                {"event_id": "p1", "at_seconds": 9, "direction": "entry", "confidence": 0.9},
            ],
        },
    }), encoding="utf-8")
    (active / "manifest.json").write_text(json.dumps({
        "duration_seconds": 20,
        "review_summary": {
            "has_people": True,
            "peak_people": 1,
            "first_person_at_seconds": 2,
            "last_person_at_seconds": 12,
            "passage_events": [],
        },
    }), encoding="utf-8")

    result = day_plan(
        root,
        date="2026-09-24",
        benchmark_manifest=None,
        review_root=tmp_path / "reviews",
        selection_integrity="candidate_blind_navigation",
    )

    assert result["summary"]["actionable_candidate_count"] == 2
    assert result["summary"]["selection_integrity_filter"] == "candidate_blind_navigation"
    assert result["summary"]["matching_selection_candidate_count"] == 2
    assert [row["kind"] for row in result["candidates"]] == [
        "person_activity_without_passage",
        "person_activity_without_passage"
    ]
    assert result["next_action"]["selection_integrity"] == "candidate_blind_navigation"
    assert "passage_event_count" not in result["summary"]
    assert all("passage_events" not in row for row in result["sessions"])
    assert "p1" not in json.dumps(result, sort_keys=True)


def test_day_plan_filters_modern_one_sided_camera_activity_from_blind_queue(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    paired = root / "20260924_090000_paired"
    one_sided = root / "20260924_100000_one_sided"
    for session in (paired, one_sided):
        session.mkdir(parents=True)

    def manifest(*, outside_samples: int) -> dict:
        return {
            "duration_seconds": 20,
            "cameras": {
                "A": {"role": "inside_cam"},
                "B": {"role": "outside_cam"},
            },
            "review_summary": {
                "has_people": True,
                "peak_people": 1,
                "first_person_at_seconds": 2,
                "last_person_at_seconds": 12,
                "passage_events": [],
                "cameras": {
                    "A": {
                        "peak_people": 1,
                        "samples_with_people": 8,
                        "first_person_at_seconds": 2,
                        "last_person_at_seconds": 10,
                    },
                    "B": {
                        "peak_people": int(outside_samples > 0),
                        "samples_with_people": outside_samples,
                        "first_person_at_seconds": 8 if outside_samples else None,
                        "last_person_at_seconds": 12 if outside_samples else None,
                    },
                },
            },
        }

    (paired / "manifest.json").write_text(json.dumps(manifest(outside_samples=5)), encoding="utf-8")
    (one_sided / "manifest.json").write_text(json.dumps(manifest(outside_samples=0)), encoding="utf-8")

    result = day_plan(
        root,
        date="2026-09-24",
        benchmark_manifest=None,
        review_root=tmp_path / "reviews",
        selection_integrity="candidate_blind_navigation",
    )

    assert [row["session_id"] for row in result["candidates"]] == [paired.name]
    assert result["summary"]["sessions_with_paired_camera_activity"] == 1
    assert result["summary"]["sessions_with_one_sided_camera_activity"] == 1
    assert result["summary"]["metadata_filtered_unpaired_session_count"] == 1
    one_sided_row = next(row for row in result["sessions"] if row["session_id"] == one_sided.name)
    assert one_sided_row["paired_camera_activity"] is False
    assert one_sided_row["candidate_blind_skip_reason"] == (
        "person activity was not observed on both cameras"
    )
    assert not (tmp_path / "reviews" / one_sided.name).exists()


def test_review_coverage_updates_from_saved_state_and_keeps_claims_pending(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    review_root = tmp_path / "reviews"
    for name in ("20260923_090000_first", "20260924_090000_second"):
        session = root / name
        session.mkdir(parents=True)
        (session / "manifest.json").write_text(json.dumps({
            "duration_seconds": 10,
            "review_summary": {"has_people": True, "peak_people": 1, "passage_events": []},
        }), encoding="utf-8")

    options = dict(date=None, benchmark_manifest=None, review_root=review_root,
                   selection_integrity="candidate_blind_navigation")
    day_plan(root, **options, claim_next=True, claim_owner="review-agent")
    result = day_plan(root, **options)
    assert result["coverage"]["2026-09-23"]["pending_sessions"] == 1
    assert result["coverage"]["2026-09-23"]["claimed_sessions"] == 1
    assert result["coverage"]["2026-09-24"]["pending_sessions"] == 1

    saved_review = review_root / "20260923_090000_first" / "review.json"
    saved_review.parent.mkdir(parents=True, exist_ok=True)
    saved_review.write_text(json.dumps({"sweep": {"status": "complete"}}), encoding="utf-8")
    refreshed = day_plan(root, **options)
    assert refreshed["coverage"]["2026-09-23"]["completed_reviews"] == 1
    assert refreshed["coverage"]["2026-09-23"]["pending_sessions"] == 0
    assert refreshed["coverage"]["2026-09-24"]["completed_reviews"] == 0

def test_day_plan_filters_missing_bottom_contact_when_geometry_is_available(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    good = root / "20260924_110000_good"
    bad = root / "20260924_120000_bad"
    for session in (good, bad):
        session.mkdir(parents=True)

    def manifest(*, outside_bottom: bool) -> dict:
        cameras = {}
        for slot, role, bottom in (
            ("A", "inside_cam", True),
            ("B", "outside_cam", outside_bottom),
        ):
            cameras[slot] = {
                "role": role,
                "summary": {
                    "samples_with_people": 8,
                    "peak_people": 1,
                    "has_bottom_contact": bottom,
                    "samples_with_bottom_contact": 4 if bottom else 0,
                    "max_bottom_ratio": 0.92 if bottom else 0.71,
                },
            }
        return {
            "duration_seconds": 20,
            "cameras": {slot: {"role": row["role"]} for slot, row in cameras.items()},
            "review_summary": {
                "has_people": True,
                "peak_people": 1,
                "passage_events": [],
                "cameras": {slot: row["summary"] for slot, row in cameras.items()},
            },
        }

    (good / "manifest.json").write_text(json.dumps(manifest(outside_bottom=True)), encoding="utf-8")
    (bad / "manifest.json").write_text(json.dumps(manifest(outside_bottom=False)), encoding="utf-8")

    result = day_plan(
        root,
        date="2026-09-24",
        benchmark_manifest=None,
        review_root=tmp_path / "reviews",
        selection_integrity="candidate_blind_navigation",
    )

    assert [row["session_id"] for row in result["candidates"]] == [good.name]
    assert result["summary"]["metadata_filtered_missing_bottom_contact_count"] == 1
    bad_row = next(row for row in result["sessions"] if row["session_id"] == bad.name)
    assert bad_row["paired_camera_activity"] is True
    assert bad_row["paired_bottom_contact"] is False
    assert bad_row["candidate_blind_skip_reason"] == (
        "bottom-contact person evidence was not observed on both cameras"
    )


def test_navigation_resolves_file_edges_from_metadata_before_pixels(tmp_path: Path, monkeypatch) -> None:
    def no_pixels(*args, **kwargs):
        raise AssertionError("inventory must not decode pixels")
    monkeypatch.setattr(cv2, "VideoCapture", no_pixels)
    root = tmp_path / "recordings"

    def recording(name, started_at, inside, outside, windows, *, indexed=True):
        session = root / name
        session.mkdir(parents=True)
        stats = {}
        for slot, times in (("A", inside), ("B", outside)):
            stats[slot] = {"samples_with_people": 10, "has_bottom_contact": bool(times)}
            if indexed:
                stats[slot]["bottom_contact_intervals"] = [
                    {"start_seconds": at, "end_seconds": at,
                     "first_sample_index": round(at * 10), "last_sample_index": round(at * 10)}
                    for at in times]
        (session / "manifest.json").write_text(json.dumps({
            "target_fps": 10, "paired_samples": 100, "duration_seconds": 10,
            "cameras": {"A": {"role": "inside_cam"}, "B": {"role": "outside_cam"}},
            "timing": {"coverage_started_at": started_at, "coverage_duration_seconds": 10},
            "review_summary": {"has_people": True, "peak_people": 1,
                "cameras": stats, "boundary_context_required": True,
                "passage_neighborhoods": [{"first_sample_index": first, "last_sample_index": last}
                                          for first, last in windows]},
        }))

    # A genuine crossing straddles midnight and two files, one second apart.
    recording("20260923_235950_previous", "2026-09-23T23:59:50+07:00", [], [9.5], [(75, 99)])
    recording("20260924_000000_crossing", "2026-09-24T00:00:00+07:00", [.5], [], [(0, 25)])
    # A file-edge passby has seated inside detections, but no inside bottom contact.
    recording("20260924_140000_passby", "2026-09-24T14:00:00+07:00", [], [0], [(0, 29)])
    # Old wider navigation windows cannot qualify contact five source seconds apart.
    recording("20260924_150000_unrelated", "2026-09-24T15:00:00+07:00", [5], [0], [(0, 79)])
    recording("20260924_160000_unknown", "2026-09-24T16:00:00+07:00", [0], [0], [(0, 29)], indexed=False)
    # A stationary inside contact lasting the file cannot pair a late edge
    # window with an outside contact that happened only at the beginning.
    stationary = "20260924_170000_stationary"
    recording("20260924_165950_previous", "2026-09-24T16:59:50+07:00", [], [9.5], [(75, 99)])
    recording(stationary, "2026-09-24T17:00:00+07:00", [0], [0], [(0, 29), (70, 99)])
    path = root / stationary / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["review_summary"]["cameras"]["A"]["bottom_contact_intervals"][0].update(
        end_seconds=9.9, last_sample_index=99)
    path.write_text(json.dumps(manifest))
    inventory = catalog(root, mode="blind", date="2026-09-24")
    rows = {row["session_id"]: row for row in inventory["sessions"]}
    assert len(rows) == 6
    assert rows[stationary]["review_windows"] == [{"start_seconds": 0, "end_seconds": 3}]
    assert rows["20260924_000000_crossing"]["review_windows"] == [{"start_seconds": 0, "end_seconds": 2.6}]
    assert rows["20260924_000000_crossing"]["boundary_context_required"] is True
    for name in ("20260924_140000_passby", "20260924_150000_unrelated"):
        assert rows[name]["review_windows"] == []
        assert rows[name]["boundary_context_required"] is False
    assert rows["20260924_160000_unknown"]["review_windows"] is None


def test_claim_refreshes_neighbor_metadata_before_downloading_one_sided_passby(tmp_path: Path) -> None:
    from pipeline.production.recording.writer import REVIEW_SUMMARY_VERSION
    root = tmp_path / "recordings"
    previous = "20260923_075959_previous"
    target = "20260923_080000_passby"
    for name, started, current in ((previous, "2026-09-23T07:59:59+07:00", False),
                                   (target, "2026-09-23T08:00:00+07:00", True)):
        session = root / name
        session.mkdir(parents=True)
        stats = {"A": {"samples_with_people": 10, "has_bottom_contact": False},
                 "B": {"samples_with_people": 10, "has_bottom_contact": current}}
        if current:
            stats["A"]["bottom_contact_intervals"] = []
            stats["B"]["bottom_contact_intervals"] = [{
                "first_sample_index": 0, "last_sample_index": 9, "start_seconds": 0, "end_seconds": .9,
            }]
        (session / "manifest.json").write_text(json.dumps({
            "target_fps": 10, "paired_samples": 10, "duration_seconds": 1,
            "cameras": {"A": {"role": "inside_cam"}, "B": {"role": "outside_cam"}},
            "timing": {"coverage_started_at": started, "coverage_duration_seconds": 1},
            "review_summary": {"version": REVIEW_SUMMARY_VERSION if current else 0,
                "has_people": True, "peak_people": 2, "cameras": stats,
                **({"boundary_context_required": True,
                    "passage_neighborhoods": [{"first_sample_index": 0, "last_sample_index": 9}]} if current else {})},
        }))
        (session / "samples.jsonl").write_text("".join(json.dumps({
            "sample_index": index,
            "tracks": {slot: {"frame_size": [100, 100], "tracks": [
                {"track_id": 1, "bbox": [10, 20, 40, 100 if current and slot == "B" else 80]}
            ]} for slot in ("A", "B")},
        }) + "\n" for index in range(10)))
    manifest = tmp_path / "benchmark.json"
    manifest.write_text(json.dumps({"sessions": [{"session_id": previous}]}))
    options = dict(date="2026-09-23", benchmark_manifest=manifest,
                   review_root=tmp_path / "reviews", selection_integrity="candidate_blind_navigation")
    assert day_plan(root, **options)["next_action"]["session"].endswith(target)
    plan = day_plan(root, **options, claim_next=True, claim_owner="reviewer")
    assert plan["next_action"]["action"] == "none"
    assert plan["coverage"]["2026-09-23"]["completed_reviews"] == 1
    assert plan["coverage"]["2026-09-23"]["filtered_sessions"] == 1
    assert plan["coverage"]["2026-09-23"]["pending_sessions"] == 0
    assert not (tmp_path / "reviews" / ".claims" / target).exists()


def test_day_plan_filters_known_timing_integrity_mismatch(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    session = root / "20260924_130000_bad_timing"
    session.mkdir(parents=True)
    manifest = {
        "duration_seconds": 20,
        "paired_samples": 20,
        "cameras": {"A": {"role": "inside_cam"}, "B": {"role": "outside_cam"}},
        "timing": {
            "quality": "source_indexed",
            "sample_count": 19,
            "wall_clock_adjusted": False,
        },
        "review_summary": {
            "has_people": True,
            "peak_people": 1,
            "passage_events": [],
            "cameras": {
                "A": {"samples_with_people": 5, "has_bottom_contact": True, "samples_with_bottom_contact": 3},
                "B": {"samples_with_people": 5, "has_bottom_contact": True, "samples_with_bottom_contact": 3},
            },
        },
    }
    (session / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    result = day_plan(
        root,
        date="2026-09-24",
        benchmark_manifest=None,
        review_root=tmp_path / "reviews",
        selection_integrity="candidate_blind_navigation",
    )

    assert result["candidates"] == []
    row = result["sessions"][0]
    assert row["timing_integrity"] is False
    assert row["candidate_blind_skip_reason"] == (
        "recording timing rows do not match the saved paired-media stream"
    )
    assert result["summary"]["metadata_filtered_timing_integrity_count"] == 1


def test_day_plan_candidate_blind_deep_metadata_ignores_passage_output(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    session = root / "20260924_090000_event"
    session.mkdir(parents=True)
    (session / "manifest.json").write_text(json.dumps({
        "duration_seconds": 1.0,
        "target_fps": 10.0,
        "review_summary": {
            "has_people": True,
            "peak_people": 1,
            "passage_events": [
                {"event_id": "MUST_NOT_LEAK", "at_seconds": 0.5, "direction": "entry", "confidence": 0.99},
            ],
        },
    }), encoding="utf-8")
    rows = []
    first_ns = 10_000_000_000
    for index in range(8):
        a_tracks = [] if index >= 3 else [{
            "track_id": 11,
            "bbox": [10, 10, 30, 100],
            "confidence": 0.8,
            "pose_keypoints": [[1, 2, 0.9], [2, 3, 0.8], [3, 4, 0.7]],
        }]
        b_tracks = [{
            "track_id": 22,
            "bbox": [20, 10, 40, 100],
            "confidence": 0.8,
            "pose_keypoints": [[1, 2, 0.9], [2, 3, 0.8], [3, 4, 0.7]],
        }] if index >= 5 else []
        rows.append({
            "sample_index": index,
            "recorded_at_monotonic_ns": first_ns + index * 100_000_000,
            "capture_skew_ms": 5.0,
            "A": {"detector_signal": {"usable": True}},
            "B": {"detector_signal": {"usable": True}},
            "tracks": {
                "A": {"frame_size": [100, 100], "tracks": a_tracks},
                "B": {"frame_size": [100, 100], "tracks": b_tracks},
                "passage": {"events": [{"event_id": "SIDECAR_MUST_NOT_LEAK"}]},
            },
        })
    (session / "samples.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )

    result = day_plan(
        root,
        date="2026-09-24",
        benchmark_manifest=None,
        review_root=tmp_path / "reviews",
        deep_metadata=True,
        selection_integrity="candidate_blind_navigation",
    )
    rendered = json.dumps(result, sort_keys=True)

    assert any(
        reason.startswith("safe_transfer_like:")
        for candidate in result["candidates"]
        for reason in candidate.get("reasons", [])
    )
    assert "MUST_NOT_LEAK" not in rendered
    assert "SIDECAR_MUST_NOT_LEAK" not in rendered


def test_day_plan_crossing_review_tolerance_prevents_nearby_event_requeue(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    session = root / "20260924_091500_event"
    session.mkdir(parents=True)
    (session / "manifest.json").write_text(json.dumps({
        "duration_seconds": 10.0,
        "review_summary": {
            "has_people": True,
            "peak_people": 1,
            "passage_events": [
                {"event_id": "resolved", "at_seconds": 2.82, "direction": "entry", "confidence": 0.99},
                {"event_id": "later", "at_seconds": 2.82, "direction": "exit", "confidence": 0.80},
            ],
        },
    }), encoding="utf-8")
    review_dir = tmp_path / "reviews" / session.name
    review_dir.mkdir(parents=True)
    (review_dir / "review.json").write_text(json.dumps({
        "findings": [{
            "case_id": "tight-crossing",
            "status": "reviewed",
            "truth": "crossing",
            "direction": "entry",
            "start_seconds": 1.75,
            "end_seconds": 2.25,
        }],
        "reviewed_intervals": [{"start_seconds": 1.75, "end_seconds": 2.25}],
    }), encoding="utf-8")

    result = day_plan(root, date="2026-09-24", benchmark_manifest=None, review_root=tmp_path / "reviews")

    assert result["summary"]["reviewed_passage_event_count"] == 1
    candidates = [row for row in result["candidates"] if row["kind"] == "passage_event"]
    assert len(candidates) == 1
    assert [event["event_id"] for event in candidates[0]["events"]] == ["later"]


def test_day_plan_no_crossing_review_does_not_expand_event_coverage(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    session = root / "20260924_091600_event"
    session.mkdir(parents=True)
    (session / "manifest.json").write_text(json.dumps({
        "duration_seconds": 10.0,
        "review_summary": {
            "has_people": True,
            "peak_people": 1,
            "passage_events": [
                {"event_id": "just-outside", "at_seconds": 2.287, "direction": "entry", "confidence": 0.99},
            ],
        },
    }), encoding="utf-8")
    review_dir = tmp_path / "reviews" / session.name
    review_dir.mkdir(parents=True)
    (review_dir / "review.json").write_text(json.dumps({
        "findings": [{
            "case_id": "negative-window",
            "status": "reviewed",
            "truth": "no_crossing",
            "start_seconds": 1.75,
            "end_seconds": 2.25,
        }],
        "reviewed_intervals": [{"start_seconds": 1.75, "end_seconds": 2.25}],
    }), encoding="utf-8")

    result = day_plan(root, date="2026-09-24", benchmark_manifest=None, review_root=tmp_path / "reviews")

    assert result["summary"]["reviewed_passage_event_count"] == 0
    candidates = [row for row in result["candidates"] if row["kind"] == "passage_event"]
    assert len(candidates) == 1
    assert [event["event_id"] for event in candidates[0]["events"]] == ["just-outside"]


def test_day_plan_skips_deferred_event_without_counting_truth_and_can_revisit(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    session = root / "20260924_091700_event"
    session.mkdir(parents=True)
    (session / "manifest.json").write_text(json.dumps({
        "duration_seconds": 10.0,
        "review_summary": {
            "has_people": True,
            "peak_people": 1,
            "passage_events": [{
                "event_id": "ambiguous-event",
                "at_seconds": 5.0,
                "direction": "entry",
                "confidence": 0.99,
            }],
        },
    }), encoding="utf-8")
    review_dir = tmp_path / "reviews" / session.name
    review_dir.mkdir(parents=True)
    (review_dir / "review.json").write_text(json.dumps({
        "findings": [],
        "reviewed_intervals": [],
        "deferred_intervals": [{
            "defer_id": "ambiguous-1",
            "status": "deferred",
            "start_seconds": 2.0,
            "end_seconds": 8.0,
            "camera_role": "both",
            "reason": "ambiguous",
        }],
    }), encoding="utf-8")

    normal = day_plan(root, date="2026-09-24", benchmark_manifest=None, review_root=tmp_path / "reviews")
    revisit = day_plan(
        root,
        date="2026-09-24",
        benchmark_manifest=None,
        review_root=tmp_path / "reviews",
        include_deferred=True,
    )

    assert normal["summary"]["reviewed_passage_event_count"] == 0
    assert normal["summary"]["deferred_interval_count"] == 1
    assert normal["summary"]["deferred_passage_event_count"] == 1
    assert not [row for row in normal["candidates"] if row["kind"] == "passage_event"]
    revisit_candidates = [row for row in revisit["candidates"] if row["kind"] == "passage_event"]
    assert len(revisit_candidates) == 1
    assert [event["event_id"] for event in revisit_candidates[0]["events"]] == ["ambiguous-event"]
    assert revisit["summary"]["deferred_passage_event_count"] == 1


def test_day_plan_prefers_fresh_session_over_started_session_at_same_priority(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    review_root = tmp_path / "reviews"
    root.mkdir()
    for session_id in ("20260924_080000_started", "20260924_081000_fresh"):
        session = root / session_id
        session.mkdir()
        (session / "manifest.json").write_text(json.dumps({
            "duration_seconds": 12.0,
            "review_summary": {
                "has_people": True,
                "peak_people": 1,
                "passage_events": [{
                    "event_id": session_id,
                    "at_seconds": 5.0,
                    "confidence": 0.99,
                    "direction": "entry",
                    "status": "confirmed",
                }],
            },
        }), encoding="utf-8")

    started_review = review_root / "20260924_080000_started" / "review.json"
    started_review.parent.mkdir(parents=True)
    started_review.write_text(json.dumps({
        "schema_version": 1,
        "session": str((root / "20260924_080000_started").resolve()),
        "source_fingerprints": [],
        "review": {
            "reviewer_kind": "agent_visual_review",
            "candidate_output_opened_before_truth": True,
            "selection_integrity": "passage_output_selected_audit",
        },
        "findings": [],
        "reviewed_intervals": [],
    }), encoding="utf-8")

    plan = day_plan(root, date="2026-09-24", review_root=review_root)
    passage = [row for row in plan["candidates"] if row["kind"] == "passage_event"]

    assert passage[0]["session_id"] == "20260924_081000_fresh"
    assert passage[0]["review_status"] == "unreviewed"
    assert passage[1]["session_id"] == "20260924_080000_started"
    assert passage[1]["review_status"] == "review_started"


def test_day_plan_session_leases_keep_fresh_agents_off_same_work(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    review_root = tmp_path / "reviews"
    root.mkdir()
    for index, confidence in enumerate((0.95, 0.85), 1):
        session = root / f"20260924_0{index}0000_session{index}"
        session.mkdir()
        (session / "manifest.json").write_text(json.dumps({
            "duration_seconds": 20.0,
            "review_summary": {
                "has_people": True,
                "peak_people": 1,
                "passage_events": [{
                    "event_id": f"event-{index}",
                    "at_seconds": 5.0,
                    "confidence": confidence,
                    "direction": "entry",
                    "status": "confirmed",
                }],
            },
        }), encoding="utf-8")

    first = day_plan(
        root,
        date="2026-09-24",
        review_root=review_root,
        claim_next=True,
        claim_owner="agent-a",
        claim_ttl_seconds=1200.0,
    )
    second = day_plan(
        root,
        date="2026-09-24",
        review_root=review_root,
        claim_next=True,
        claim_owner="agent-b",
        claim_ttl_seconds=1200.0,
    )

    first_session = Path(first["next_action"]["session"]).name
    second_session = Path(second["next_action"]["session"]).name
    assert first_session != second_session
    assert first["next_action"]["claim"]["owner"] == "agent-a"
    assert second["next_action"]["claim"]["owner"] == "agent-b"
    assert (review_root / ".claims" / first_session / "claim.json").is_file()
    assert (review_root / ".claims" / second_session / "claim.json").is_file()
    first_marker = root / first_session / REVIEW_LEASE_MARKER
    second_marker = root / second_session / REVIEW_LEASE_MARKER
    assert first_marker.is_file()
    assert second_marker.is_file()
    assert json.loads(first_marker.read_text(encoding="utf-8"))["owner"] == "agent-a"
    assert json.loads(second_marker.read_text(encoding="utf-8"))["owner"] == "agent-b"

    peek = day_plan(root, date="2026-09-24", review_root=review_root)
    assert peek["summary"]["active_claimed_session_count"] == 2
    assert peek["summary"]["actionable_candidate_count"] == 2
    assert peek["summary"]["available_actionable_candidate_count"] == 0

    released = release_review_claims_by_owner(review_root, owner="agent-a")
    assert released["released_sessions"] == [first_session]
    assert not first_marker.exists()
    assert second_marker.is_file()


def test_batch_first_look_claims_distinct_sessions_and_stages_transport(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    review_root = tmp_path / "reviews"
    batch_root = tmp_path / "batches"
    root.mkdir()
    for index, confidence in enumerate((0.99, 0.98, 0.97), 1):
        session = root / f"20260922_0{index}0000_session{index}"
        session.mkdir()
        _write_video(session / "camera_a.mp4", fps=10.0, frames=20)
        _write_video(session / "camera_b.mp4", fps=10.0, frames=20, offset=30)
        (session / "manifest.json").write_text(json.dumps({
            "duration_seconds": 2.0,
            "review_summary": {
                "has_people": True,
                "peak_people": 1,
                "passage_events": [{
                    "event_id": f"event-{index}",
                    "at_seconds": 0.8,
                    "confidence": confidence,
                    "direction": "entry",
                    "status": "confirmed",
                }],
            },
        }), encoding="utf-8")

    result = batch_first_look(
        root,
        date="2026-09-22",
        batch_id="batch-test",
        claim_owner="agent-batch",
        count=2,
        review_root=review_root,
        batch_root=batch_root,
        frame_budget=8,
    )

    assert result["rendered_count"] == 2
    assert result["error_count"] == 0
    assert result["elapsed_seconds"] >= 0.0
    assert result["staged_bytes"] > 0
    assert result["mosaic_pages"] == ["mosaics/page_001.jpg"]
    assert (batch_root / "batch-test" / "mosaics" / "page_001.jpg").is_file()
    assert len({row["session_id"] for row in result["entries"]}) == 2
    assert (batch_root / "batch-test" / "batch.json").is_file()
    for row in result["entries"]:
        sid = row["session_id"]
        assert (review_root / ".claims" / sid / "claim.json").is_file()
        claim = json.loads((review_root / ".claims" / sid / "claim.json").read_text(encoding="utf-8"))
        assert Path(claim["session_path"]) == (root / sid).resolve()
        marker = root / sid / REVIEW_LEASE_MARKER
        assert marker.is_file()
        marker_payload = json.loads(marker.read_text(encoding="utf-8"))
        assert marker_payload["owner"] == "agent-batch"
        assert marker_payload["expires_at_unix"] == pytest.approx(claim["expires_at_unix"])
        assert (review_root / sid / "review.json").is_file()
        assert (batch_root / "batch-test" / sid / "review.json").is_file()
        assert row["selection_integrity"] == "passage_output_selected_audit"
        assert row["render_seconds"] >= 0.0
        assert row["staged_bytes"] > 0
        assert row["images"]
        assert any(path.endswith("timeline.jpg") for path in row["images"])

    selected = result["entries"][0]["session_id"]
    claim_path = review_root / ".claims" / selected / "claim.json"
    claim = json.loads(claim_path.read_text(encoding="utf-8"))
    claim["expires_at_unix"] = time.time() + 1.0
    claim_path.write_text(json.dumps(claim), encoding="utf-8")
    refined = refine_review_batch(
        batch_root / "batch-test" / "batch.json",
        output_batch_id="batch-test-refine",
        batch_root=batch_root,
        sample_fps=8.0,
        frame_budget=16,
        session_ids=[selected],
    )
    assert refined["rendered_count"] == 1
    assert refined["error_count"] == 0
    assert refined["elapsed_seconds"] >= 0.0
    assert refined["staged_bytes"] > 0
    assert refined["workers"] == 4
    assert refined["entries"][0]["session_id"] == selected
    assert refined["entries"][0]["view"] == "sheet"
    assert refined["entries"][0]["images"]
    assert refined["entries"][0]["sheet_page_count"] >= 1
    assert refined["entries"][0]["render_seconds"] >= 0.0
    assert refined["entries"][0]["staged_bytes"] > 0
    assert refined["entries"][0]["overview_images"]
    assert refined["entries"][0]["overview_image"].endswith(f"/dense_overview_{selected}.jpg")
    assert (batch_root / "batch-test-refine" / selected / f"dense_overview_{selected}.jpg").is_file()
    assert refined["entries"][0]["overview_image"] in refined["entries"][0]["images"]
    assert (batch_root / "batch-test-refine" / "batch.json").is_file()
    assert any(
        path.endswith(".jpg")
        for path in refined["entries"][0]["images"]
    )
    assert not any(
        path.endswith("timeline.jpg")
        for path in refined["entries"][0]["images"]
    )
    assert not list((batch_root / "batch-test-refine").rglob("evidence.json"))
    renewed = json.loads(claim_path.read_text(encoding="utf-8"))
    assert renewed["expires_at_unix"] > time.time() + 1000.0
    renewed_marker = json.loads((root / selected / REVIEW_LEASE_MARKER).read_text(encoding="utf-8"))
    assert renewed_marker["expires_at_unix"] == pytest.approx(renewed["expires_at_unix"])

    whole_session_source = json.loads(
        (batch_root / "batch-test" / "batch.json").read_text(encoding="utf-8")
    )
    for row in whole_session_source["entries"]:
        if row["session_id"] == selected:
            row["start_seconds"] = None
            row["end_seconds"] = None
    whole_session_batch = batch_root / "batch-test-whole-session"
    whole_session_batch.mkdir()
    (whole_session_batch / "batch.json").write_text(
        json.dumps(whole_session_source),
        encoding="utf-8",
    )
    whole_session_refined = refine_review_batch(
        whole_session_batch / "batch.json",
        output_batch_id="batch-test-whole-session-refine",
        batch_root=batch_root,
        sample_fps=8.0,
        frame_budget=16,
        session_ids=[selected],
    )
    assert whole_session_refined["rendered_count"] == 1
    assert whole_session_refined["error_count"] == 0
    assert whole_session_refined["entries"][0]["start_seconds"] == 0.0
    assert whole_session_refined["entries"][0]["end_seconds"] > 0.0

    native_refined = refine_review_batch(
        batch_root / "batch-test" / "batch.json",
        output_batch_id="batch-test-native-refine",
        batch_root=batch_root,
        sample_fps=-1.0,
        frame_budget=64,
        session_ids=[selected],
    )
    assert native_refined["rendered_count"] == 1
    assert native_refined["error_count"] == 0
    assert native_refined["sample_fps"] == -1.0
    native_focus = list(
        (review_root / selected / "focus").glob("*_native_both/sheet/index.json")
    )
    assert native_focus
    native_evidence = json.loads(native_focus[-1].read_text(encoding="utf-8"))
    assert native_evidence["adaptive_sampling"]["method"] == "native_saved_frames"

    labeled = label_review_batch(
        batch_root / "batch-test" / "batch.json",
        decisions=[
            {
                "session_id": selected,
                "truth": "no_crossing",
                "start_seconds": 0.25,
                "end_seconds": 0.75,
                "case_id": "batch-neg-1",
                "notes": "test reviewed no crossing",
            },
            {
                "session_id": result["entries"][1]["session_id"],
                "action": "defer",
                "start_seconds": 0.1,
                "end_seconds": 1.2,
                "reason": "camera_occluded",
                "defer_id": "batch-defer-1",
                "notes": "inside camera covered",
            },
        ],
        output_batch_id="batch-test-label",
        batch_root=batch_root,
    )
    assert labeled["completed_session_count"] == 2
    assert labeled["error_count"] == 0
    assert all(row["claim_released"] is True for row in labeled["entries"])
    assert all(row["claim_status"] == "released" for row in labeled["entries"])
    assert sorted((row["label_count"], row["defer_count"]) for row in labeled["entries"]) == [(0, 1), (1, 0)]
    assert (batch_root / "batch-test-label" / selected / "review.json").is_file()
    authoritative = json.loads((review_root / selected / "review.json").read_text(encoding="utf-8"))
    assert any(row.get("case_id") == "batch-neg-1" for row in authoritative["findings"])
    assert not (review_root / ".claims" / selected).exists()
    assert not (root / selected / REVIEW_LEASE_MARKER).exists()

    corrected = label_review_batch(
        batch_root / "batch-test" / "batch.json",
        decisions=[{
            "session_id": selected,
            "action": "retract",
            "case_id": "batch-neg-1",
            "reason": "denser review no longer supports the negative",
        }],
        output_batch_id="batch-test-retract",
        batch_root=batch_root,
    )
    assert corrected["completed_session_count"] == 1
    assert corrected["error_count"] == 0
    assert corrected["entries"][0]["label_count"] == 0
    assert corrected["entries"][0]["defer_count"] == 0
    assert corrected["entries"][0]["retract_count"] == 1
    authoritative = json.loads((review_root / selected / "review.json").read_text(encoding="utf-8"))
    assert not any(row.get("case_id") == "batch-neg-1" for row in authoritative["findings"])
    assert authoritative["reviewed_intervals"] == []
    assert authoritative["retractions"][0]["case_id"] == "batch-neg-1"

    deferred_session = result["entries"][1]["session_id"]
    deferred_review = json.loads((review_root / deferred_session / "review.json").read_text(encoding="utf-8"))
    assert deferred_review["findings"] == []
    assert deferred_review["reviewed_intervals"] == []
    assert deferred_review["deferred_intervals"][0]["defer_id"] == "batch-defer-1"
    assert deferred_review["deferred_intervals"][0]["reason"] == "camera_occluded"
    assert not (review_root / ".claims" / deferred_session).exists()
    assert not (root / deferred_session / REVIEW_LEASE_MARKER).exists()

    resolved = label_review_batch(
        batch_root / "batch-test" / "batch.json",
        decisions=[{
            "session_id": deferred_session,
            "action": "resolve_defer",
            "defer_id": "batch-defer-1",
            "reason": "native review resolved the interval",
        }],
        output_batch_id="batch-test-resolve-defer",
        batch_root=batch_root,
    )
    assert resolved["completed_session_count"] == 1
    assert resolved["error_count"] == 0
    assert resolved["entries"][0]["resolved_defer_count"] == 1
    deferred_review = json.loads((review_root / deferred_session / "review.json").read_text(encoding="utf-8"))
    assert deferred_review["deferred_intervals"][0]["status"] == "resolved"
    assert deferred_review["deferred_intervals"][0]["resolution_reason"] == "native review resolved the interval"
    resolved_again = resolve_defer_review(
        review_root / deferred_session / "review.json",
        defer_id="batch-defer-1",
        reason="another worker reached a newer conclusion",
    )
    assert resolved_again["reused"] is True
    assert resolved_again["reason_mismatch"] is True
    assert resolved_again["existing_resolution_reason"] == "native review resolved the interval"
    assert resolved_again["requested_resolution_reason"] == "another worker reached a newer conclusion"
    deferred_review = json.loads((review_root / deferred_session / "review.json").read_text(encoding="utf-8"))
    assert deferred_review["deferred_intervals"][0]["resolution_reason"] == "native review resolved the interval"
    source_unavailable = defer_review(
        review_root / deferred_session / "review.json",
        start_seconds=1.7,
        end_seconds=1.9,
        reason="source_unavailable",
        defer_id="source-unavailable-defer",
    )
    assert source_unavailable["deferred_interval"]["reason"] == "source_unavailable"
    resolve_defer_review(
        review_root / deferred_session / "review.json",
        defer_id="source-unavailable-defer",
        reason="terminal unknown",
    )
    applied = apply_review_decisions(
        review_root / deferred_session / "review.json",
        decisions=[
            {
                "truth": "no_crossing",
                "start_seconds": 0.1,
                "end_seconds": 0.2,
                "case_id": "apply-review-neg",
                "notes": "single-process apply test",
            },
            {
                "action": "defer",
                "start_seconds": 1.2,
                "end_seconds": 1.6,
                "reason": "needs_native",
                "defer_id": "apply-review-defer",
            },
            {
                "action": "resolve_defer",
                "defer_id": "apply-review-defer",
                "reason": "resolved in the same apply call",
            },
        ],
    )
    assert applied["decision_count"] == 3
    assert applied["reused_count"] == 0
    assert _compact_cli_result("apply-review", applied)["decision_count"] == 3
    deferred_review = json.loads((review_root / deferred_session / "review.json").read_text(encoding="utf-8"))
    assert any(row.get("case_id") == "apply-review-neg" for row in deferred_review["findings"])
    assert any(
        row.get("defer_id") == "apply-review-defer" and row.get("status") == "resolved"
        for row in deferred_review["deferred_intervals"]
    )

    legacy_review_path = review_root / "legacy-empty" / "review.json"
    legacy_review_path.parent.mkdir(parents=True)
    legacy_review_path.write_text(json.dumps({
        "schema_version": 1,
        "session": str((root / "legacy-empty").resolve()),
        "source_fingerprints": [{"path": "camera_a.mp4", "sha256": "a" * 64, "bytes": 1}],
        "reviewed_intervals": [],
        "findings": [],
    }), encoding="utf-8")
    adopted = apply_review_decisions(
        legacy_review_path,
        selection_integrity="candidate_blind_navigation",
        decisions=[{
            "action": "defer",
            "start_seconds": 0.0,
            "end_seconds": 1.0,
            "reason": "source_unavailable",
            "defer_id": "legacy-terminal-unknown",
        }],
    )
    assert adopted["selection_integrity"] == "candidate_blind_navigation"
    legacy_review = json.loads(legacy_review_path.read_text(encoding="utf-8"))
    assert legacy_review["review"] == {
        "reviewer_kind": "agent_visual_review",
        "candidate_output_opened_before_truth": False,
        "selection_integrity": "candidate_blind_navigation",
    }
    with pytest.raises(ValueError, match="cannot change selection provenance"):
        apply_review_decisions(
            legacy_review_path,
            selection_integrity="passage_output_selected_audit",
            decisions=[{
                "action": "defer",
                "start_seconds": 1.0,
                "end_seconds": 2.0,
                "reason": "source_unavailable",
            }],
        )
    resolved_plan = day_plan(
        root,
        date="2026-09-22",
        review_root=review_root,
        include_deferred=True,
    )
    assert not any(
        row["kind"] == "passage_event" and row["session_id"] == deferred_session
        for row in resolved_plan["candidates"]
    )
    resolved_session = next(
        row for row in resolved_plan["sessions"] if row["session_id"] == deferred_session
    )
    assert resolved_session["resolved_deferred_interval_count"] == 3
    assert resolved_session["resolved_deferred_passage_event_count"] == 1

    released = release_review_claims_by_owner(review_root, owner="agent-batch")
    assert released["released_count"] == 0
    assert released["review_state_deleted"] is False
    assert not (review_root / ".claims" / selected).exists()
    assert (review_root / selected / "review.json").is_file()

    with pytest.raises(ValueError, match="not in the source batch"):
        refine_review_batch(
            batch_root / "batch-test" / "batch.json",
            output_batch_id="batch-test-missing",
            batch_root=batch_root,
            sample_fps=8.0,
            frame_budget=16,
            session_ids=["missing-session"],
        )


def test_refine_releases_claim_when_source_disappears(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    review_root = tmp_path / "reviews"
    batch_root = tmp_path / "batches"
    root.mkdir()
    session = root / "20260922_090000_expiring_source"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=10.0, frames=20)
    _write_video(session / "camera_b.mp4", fps=10.0, frames=20, offset=20)
    (session / "manifest.json").write_text(json.dumps({
        "duration_seconds": 2.0,
        "review_summary": {
            "has_people": True,
            "peak_people": 1,
            "passage_events": [{
                "event_id": "event-expiring",
                "at_seconds": 0.8,
                "confidence": 0.9,
                "direction": "entry",
                "status": "confirmed",
            }],
        },
    }), encoding="utf-8")
    batch = batch_first_look(
        root,
        date="2026-09-22",
        batch_id="expiring-source-batch",
        claim_owner="expiring-source-agent",
        count=1,
        review_root=review_root,
        batch_root=batch_root,
        frame_budget=8,
    )
    assert batch["rendered_count"] == 1
    session_id = batch["entries"][0]["session_id"]
    claim_path = review_root / ".claims" / session_id / "claim.json"
    assert claim_path.is_file()
    (session / "camera_a.mp4").unlink()
    (session / "camera_b.mp4").unlink()

    refined = refine_review_batch(
        batch_root / "expiring-source-batch" / "batch.json",
        output_batch_id="expiring-source-refine",
        batch_root=batch_root,
        sample_fps=-1.0,
        frame_budget=64,
        session_ids=[session_id],
    )

    assert refined["rendered_count"] == 0
    assert refined["error_count"] == 1
    assert refined["errors"][0]["error_type"] == "SourceUnavailable"
    assert refined["errors"][0]["terminal"] is True
    assert refined["errors"][0]["claim_released"] is True
    assert not claim_path.exists()


def test_batch_first_look_exposes_low_texture_quality_flags(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    review_root = tmp_path / "reviews"
    batch_root = tmp_path / "batches"
    root.mkdir()
    session = root / "20260922_080000_quality"
    session.mkdir()
    _write_flat_video(session / "camera_a.mp4", fps=10.0, frames=30)
    _write_moving_video(session / "camera_b.mp4", fps=10.0, frames=30)
    (session / "manifest.json").write_text(json.dumps({
        "duration_seconds": 3.0,
        "review_summary": {
            "has_people": True,
            "peak_people": 1,
            "passage_events": [{
                "event_id": "quality-event",
                "at_seconds": 1.5,
                "confidence": 0.99,
                "direction": "entry",
                "status": "confirmed",
            }],
        },
    }), encoding="utf-8")

    result = batch_first_look(
        root,
        date="2026-09-22",
        batch_id="quality-batch",
        claim_owner="quality-agent",
        count=1,
        review_root=review_root,
        batch_root=batch_root,
        frame_budget=8,
    )

    assert result["rendered_count"] == 1
    row = result["entries"][0]
    assert row["quality_flags"] == ["possible_low_texture_occlusion:inside"]
    assert row["camera_quality"]["inside"]["possible_low_texture_occlusion"] is True
    compact = _compact_cli_result("batch", result)
    assert compact["entries"][0]["quality_flags"] == ["possible_low_texture_occlusion:inside"]


def test_batch_first_look_respects_source_byte_budget(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    review_root = tmp_path / "reviews"
    batch_root = tmp_path / "batches"
    root.mkdir()
    sessions = []
    for index in range(3):
        session = root / f"20260922_1{index}0000_budget{index}"
        session.mkdir()
        _write_video(session / "camera_a.mp4", fps=10.0, frames=20)
        _write_video(session / "camera_b.mp4", fps=10.0, frames=20, offset=30)
        (session / "manifest.json").write_text(json.dumps({
            "duration_seconds": 2.0,
            "review_summary": {
                "has_people": True,
                "peak_people": 1,
                "passage_events": [{
                    "event_id": f"budget-event-{index}",
                    "at_seconds": 0.8,
                    "confidence": 0.99 - index * 0.01,
                    "direction": "entry",
                    "status": "confirmed",
                }],
            },
        }), encoding="utf-8")
        sessions.append(session)
    one_session_bytes = sum(
        path.stat().st_size
        for path in (sessions[0] / "camera_a.mp4", sessions[0] / "camera_b.mp4")
    )

    result = batch_first_look(
        root,
        date="2026-09-22",
        batch_id="budget-test",
        claim_owner="budget-agent",
        count=3,
        review_root=review_root,
        batch_root=batch_root,
        frame_budget=8,
        max_source_bytes=one_session_bytes + 1,
    )

    assert result["rendered_count"] == 1
    assert result["planned_count"] == 1
    assert result["planned_source_bytes"] <= one_session_bytes + 1
    assert result["skipped_source_budget_count"] >= 2
    assert result["source_budget_unfilled_slots"] == 2
    assert result["source_budget_underfilled"] is True
    assert len(list((review_root / ".claims").glob("*/claim.json"))) == 1


def test_batch_first_look_doubles_budget_for_started_cleanup(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    review_root = tmp_path / "reviews"
    batch_root = tmp_path / "batches"
    root.mkdir()
    sessions = []
    for index in range(2):
        session = root / f"20260922_1{index}0000_started_budget{index}"
        session.mkdir()
        _write_video(session / "camera_a.mp4", fps=10.0, frames=20)
        _write_video(session / "camera_b.mp4", fps=10.0, frames=20, offset=30)
        (session / "manifest.json").write_text(json.dumps({
            "duration_seconds": 2.0,
            "review_summary": {
                "has_people": True,
                "peak_people": 1,
                "passage_events": [{
                    "event_id": f"started-budget-event-{index}",
                    "at_seconds": 0.8,
                    "confidence": 0.99 - index * 0.01,
                    "direction": "entry",
                    "status": "confirmed",
                }],
            },
        }), encoding="utf-8")
        packet(
            session,
            review_root / session.name,
            mode="discovery",
            start_seconds=1.5,
            end_seconds=1.9,
            frame_budget=2,
            selection_integrity="passage_output_selected_audit",
        )
        sessions.append(session)

    one_session_bytes = sum(
        path.stat().st_size
        for path in (sessions[0] / "camera_a.mp4", sessions[0] / "camera_b.mp4")
    )
    result = batch_first_look(
        root,
        date="2026-09-22",
        batch_id="started-budget-test",
        claim_owner="started-budget-agent",
        count=2,
        review_root=review_root,
        batch_root=batch_root,
        frame_budget=8,
        max_source_bytes=one_session_bytes + 1,
    )

    assert result["review_status"] == "review_started"
    assert result["max_source_bytes"] == one_session_bytes + 1
    assert result["effective_max_source_bytes"] == (one_session_bytes + 1) * 2
    assert result["rendered_count"] == 2
    assert result["source_budget_unfilled_slots"] == 0


def test_batch_first_look_raises_default_budget_for_candidate_blind(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    review_root = tmp_path / "reviews"
    batch_root = tmp_path / "batches"
    root.mkdir()
    session = root / "20260922_120000_blind_budget"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=10.0, frames=20)
    _write_video(session / "camera_b.mp4", fps=10.0, frames=20, offset=30)
    (session / "manifest.json").write_text(json.dumps({
        "duration_seconds": 2.0,
        "review_summary": {
            "has_people": True,
            "peak_people": 1,
            "first_person_at_seconds": 0.2,
            "last_person_at_seconds": 1.8,
            "passage_events": [],
        },
    }), encoding="utf-8")

    result = batch_first_look(
        root,
        date="2026-09-22",
        batch_id="blind-default-budget-test",
        claim_owner="blind-budget-agent",
        count=1,
        review_root=review_root,
        batch_root=batch_root,
        frame_budget=8,
    )

    assert result["selection_integrity"] == "candidate_blind_navigation"
    assert result["max_source_bytes"] == 96 * 1024 * 1024
    assert result["effective_max_source_bytes"] == 384 * 1024 * 1024


def test_batch_first_look_defers_oversized_leader_to_fill_smaller_work(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    review_root = tmp_path / "reviews"
    batch_root = tmp_path / "batches"
    root.mkdir()

    large = root / "20260922_080000_large"
    large.mkdir()
    _write_video(large / "camera_a.mp4", fps=10.0, frames=200)
    _write_video(large / "camera_b.mp4", fps=10.0, frames=200, offset=30)
    (large / "manifest.json").write_text(json.dumps({
        "duration_seconds": 20.0,
        "review_summary": {
            "has_people": True,
            "peak_people": 1,
            "passage_events": [{
                "event_id": "large-event",
                "at_seconds": 5.0,
                "confidence": 0.999,
                "direction": "entry",
                "status": "confirmed",
            }],
        },
    }), encoding="utf-8")

    small_sessions = []
    for index in range(2):
        session = root / f"20260922_09{index}000_small{index}"
        session.mkdir()
        _write_video(session / "camera_a.mp4", fps=10.0, frames=20)
        _write_video(session / "camera_b.mp4", fps=10.0, frames=20, offset=40 + index)
        (session / "manifest.json").write_text(json.dumps({
            "duration_seconds": 2.0,
            "review_summary": {
                "has_people": True,
                "peak_people": 1,
                "passage_events": [{
                    "event_id": f"small-event-{index}",
                    "at_seconds": 0.8,
                    "confidence": 0.90 - index * 0.01,
                    "direction": "entry",
                    "status": "confirmed",
                }],
            },
        }), encoding="utf-8")
        small_sessions.append(session)

    small_bytes = sum(
        path.stat().st_size
        for path in (small_sessions[0] / "camera_a.mp4", small_sessions[0] / "camera_b.mp4")
    )
    large_bytes = sum(
        path.stat().st_size
        for path in (large / "camera_a.mp4", large / "camera_b.mp4")
    )
    budget = small_bytes * 2 + 1024
    assert large_bytes > budget

    result = batch_first_look(
        root,
        date="2026-09-22",
        batch_id="oversize-pack-test",
        claim_owner="oversize-pack-agent",
        count=2,
        review_root=review_root,
        batch_root=batch_root,
        frame_budget=8,
        max_source_bytes=budget,
    )

    assert result["rendered_count"] == 2
    assert result["oversized_singleton"] is False
    assert result["oversized_source_candidate_count"] >= 1
    assert result["skipped_oversized_source_candidate_count"] >= 1
    assert {row["session_id"] for row in result["entries"]} == {session.name for session in small_sessions}
    assert not (review_root / ".claims" / large.name).exists()


def test_batch_first_look_keeps_fresh_tier_ahead_of_started_smaller_work(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    review_root = tmp_path / "reviews"
    batch_root = tmp_path / "batches"
    root.mkdir()

    fresh = root / "20260922_080000_fresh_large"
    fresh.mkdir()
    _write_video(fresh / "camera_a.mp4", fps=10.0, frames=200)
    _write_video(fresh / "camera_b.mp4", fps=10.0, frames=200, offset=30)
    (fresh / "manifest.json").write_text(json.dumps({
        "duration_seconds": 20.0,
        "review_summary": {
            "has_people": True,
            "peak_people": 1,
            "passage_events": [{
                "event_id": "fresh-large-event",
                "at_seconds": 5.0,
                "confidence": 0.999,
                "direction": "entry",
                "status": "confirmed",
            }],
        },
    }), encoding="utf-8")

    started = root / "20260922_090000_started_small"
    started.mkdir()
    _write_video(started / "camera_a.mp4", fps=10.0, frames=20)
    _write_video(started / "camera_b.mp4", fps=10.0, frames=20, offset=40)
    (started / "manifest.json").write_text(json.dumps({
        "duration_seconds": 2.0,
        "review_summary": {
            "has_people": True,
            "peak_people": 1,
            "passage_events": [{
                "event_id": "started-small-event",
                "at_seconds": 0.8,
                "confidence": 0.90,
                "direction": "entry",
                "status": "confirmed",
            }],
        },
    }), encoding="utf-8")
    started_review = review_root / started.name / "review.json"
    started_review.parent.mkdir(parents=True)
    started_review.write_text(json.dumps({
        "schema_version": 1,
        "session": str(started.resolve()),
        "review": {
            "reviewer_kind": "agent_visual_review",
            "candidate_output_opened_before_truth": True,
            "selection_integrity": "passage_output_selected_audit",
        },
        "findings": [],
        "reviewed_intervals": [],
    }), encoding="utf-8")

    small_bytes = sum(
        path.stat().st_size
        for path in (started / "camera_a.mp4", started / "camera_b.mp4")
    )
    fresh_bytes = sum(
        path.stat().st_size
        for path in (fresh / "camera_a.mp4", fresh / "camera_b.mp4")
    )
    budget = small_bytes + 1024
    assert fresh_bytes > budget

    result = batch_first_look(
        root,
        date="2026-09-22",
        batch_id="fresh-tier-test",
        claim_owner="fresh-tier-agent",
        count=2,
        review_root=review_root,
        batch_root=batch_root,
        frame_budget=8,
        max_source_bytes=budget,
    )

    assert result["rendered_count"] == 1
    assert result["oversized_singleton"] is True
    assert result["review_status"] == "unreviewed"
    assert result["skipped_review_status_count"] >= 1
    assert [row["session_id"] for row in result["entries"]] == [fresh.name]
    assert not (review_root / ".claims" / started.name).exists()


def test_batch_first_look_uses_oversized_singleton_when_nothing_smaller_fits(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    review_root = tmp_path / "reviews"
    batch_root = tmp_path / "batches"
    root.mkdir()
    session = root / "20260922_100000_oversize"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=10.0, frames=20)
    _write_video(session / "camera_b.mp4", fps=10.0, frames=20, offset=30)
    (session / "manifest.json").write_text(json.dumps({
        "duration_seconds": 2.0,
        "review_summary": {
            "has_people": True,
            "peak_people": 1,
            "passage_events": [{
                "event_id": "oversize-only-event",
                "at_seconds": 0.8,
                "confidence": 0.99,
                "direction": "entry",
                "status": "confirmed",
            }],
        },
    }), encoding="utf-8")

    result = batch_first_look(
        root,
        date="2026-09-22",
        batch_id="oversize-singleton-test",
        claim_owner="oversize-singleton-agent",
        count=4,
        review_root=review_root,
        batch_root=batch_root,
        frame_budget=8,
        max_source_bytes=1,
    )

    assert result["rendered_count"] == 1
    assert result["oversized_singleton"] is True
    assert result["oversized_source_candidate_count"] == 1
    assert result["skipped_oversized_source_candidate_count"] == 0
    assert result["source_budget_underfilled"] is True
    assert result["planned_source_bytes"] > result["max_source_bytes"]
    assert result["entries"][0]["session_id"] == session.name


def test_batch_first_look_does_not_mix_audit_and_blind_provenance(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    review_root = tmp_path / "reviews"
    batch_root = tmp_path / "batches"
    root.mkdir()

    passage = root / "20260922_100000_passage"
    passage.mkdir()
    _write_video(passage / "camera_a.mp4", fps=10.0, frames=30)
    _write_video(passage / "camera_b.mp4", fps=10.0, frames=30, offset=30)
    (passage / "manifest.json").write_text(json.dumps({
        "duration_seconds": 3.0,
        "review_summary": {
            "has_people": True,
            "peak_people": 1,
            "passage_events": [{
                "event_id": "passage-event",
                "at_seconds": 1.0,
                "confidence": 0.99,
                "direction": "entry",
                "status": "confirmed",
            }],
        },
    }), encoding="utf-8")

    blind = root / "20260922_101000_blind"
    blind.mkdir()
    _write_video(blind / "camera_a.mp4", fps=10.0, frames=20)
    _write_video(blind / "camera_b.mp4", fps=10.0, frames=20, offset=60)
    (blind / "manifest.json").write_text(json.dumps({
        "duration_seconds": 2.0,
        "review_summary": {
            "has_people": True,
            "peak_people": 1,
            "first_person_at_seconds": 0.2,
            "last_person_at_seconds": 1.8,
            "passage_events": [],
        },
    }), encoding="utf-8")

    result = batch_first_look(
        root,
        date="2026-09-22",
        batch_id="provenance-homogeneous-test",
        claim_owner="provenance-agent",
        count=2,
        review_root=review_root,
        batch_root=batch_root,
        frame_budget=8,
        max_source_bytes=1,
    )

    assert result["rendered_count"] == 1
    assert result["oversized_singleton"] is True
    assert result["selection_integrity"] == "passage_output_selected_audit"
    assert result["skipped_selection_integrity_count"] >= 1
    assert [row["session_id"] for row in result["entries"]] == [passage.name]
    assert all(
        row["selection_integrity"] == "passage_output_selected_audit"
        for row in result["entries"]
    )
    assert not (review_root / ".claims" / blind.name).exists()


def test_batch_first_look_skips_existing_review_provenance_conflicts_before_claim(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    review_root = tmp_path / "reviews"
    batch_root = tmp_path / "batches"
    root.mkdir()

    sessions = []
    for name, confidence in (
        ("20260922_100000_conflict", 0.99),
        ("20260922_101000_eligible", 0.98),
    ):
        session = root / name
        session.mkdir()
        _write_video(session / "camera_a.mp4", fps=10.0, frames=30)
        _write_video(session / "camera_b.mp4", fps=10.0, frames=30, offset=30)
        (session / "manifest.json").write_text(json.dumps({
            "duration_seconds": 3.0,
            "review_summary": {
                "has_people": True,
                "peak_people": 1,
                "passage_events": [{
                    "event_id": f"event-{name}",
                    "at_seconds": 1.0,
                    "confidence": confidence,
                    "direction": "entry",
                    "status": "confirmed",
                }],
            },
        }), encoding="utf-8")
        sessions.append(session)

    conflict_review = review_root / sessions[0].name / "review.json"
    conflict_review.parent.mkdir(parents=True)
    conflict_review.write_text(json.dumps({
        "schema_version": 1,
        "session": str(sessions[0].resolve()),
        "review": {
            "reviewer_kind": "agent_visual_review",
            "candidate_output_opened_before_truth": False,
            "selection_integrity": "candidate_blind_navigation",
        },
        "findings": [],
        "reviewed_intervals": [],
        "deferred_intervals": [{
            "defer_id": "blind-defer",
            "status": "deferred",
            "start_seconds": 1.5,
            "end_seconds": 1.8,
        }],
    }), encoding="utf-8")

    packet(
        sessions[1],
        review_root / sessions[1].name,
        mode="discovery",
        start_seconds=0.0,
        end_seconds=2.0,
        frame_budget=8,
        selection_integrity="passage_output_selected_audit",
    )

    planned = day_plan(
        root,
        date="2026-09-22",
        review_root=review_root,
    )
    assert planned["summary"]["provenance_conflict_candidate_count"] == 1
    assert [
        row["session_id"] for row in planned["provenance_conflicts"]
    ] == [sessions[0].name]
    assert planned["provenance_conflicts"][0]["selection_integrity"] == "passage_output_selected_audit"
    assert planned["provenance_conflicts"][0]["existing_selection_integrities"] == [
        "candidate_blind_navigation"
    ]
    assert all(
        row["session_id"] != sessions[0].name
        for row in planned["candidates"]
    )
    assert planned["next_action"]["session"].endswith(sessions[1].name)

    result = batch_first_look(
        root,
        date="2026-09-22",
        batch_id="existing-provenance-filter-test",
        claim_owner="provenance-filter-agent",
        count=1,
        review_root=review_root,
        batch_root=batch_root,
        frame_budget=8,
    )

    assert result["rendered_count"] == 1
    assert result["error_count"] == 0
    assert result["skipped_existing_provenance_count"] == 0
    assert result["entries"][0]["session_id"] == sessions[1].name
    assert not (review_root / ".claims" / sessions[0].name).exists()


def test_label_batch_cli_accepts_base64_decisions(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    review_root = tmp_path / "reviews"
    batch_root = tmp_path / "batches"
    root.mkdir()
    session = root / "20260922_130000_cli"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=10.0, frames=20)
    _write_video(session / "camera_b.mp4", fps=10.0, frames=20, offset=30)
    (session / "manifest.json").write_text(json.dumps({
        "duration_seconds": 2.0,
        "review_summary": {
            "has_people": True,
            "peak_people": 1,
            "passage_events": [{
                "event_id": "cli-event",
                "at_seconds": 0.8,
                "confidence": 0.99,
                "direction": "entry",
                "status": "confirmed",
            }],
        },
    }), encoding="utf-8")
    batch = batch_first_look(
        root,
        date="2026-09-22",
        batch_id="cli-source",
        claim_owner="cli-owner",
        count=1,
        review_root=review_root,
        batch_root=batch_root,
    )
    sid = batch["entries"][0]["session_id"]
    payload = base64.b64encode(json.dumps({
        "decisions": [{
            "session_id": sid,
            "truth": "no_crossing",
            "start_seconds": 0.2,
            "end_seconds": 0.6,
            "case_id": "cli-neg",
        }],
    }).encode("utf-8")).decode("ascii")

    completed = subprocess.run(
        [
            sys.executable,
            "pipeline/passage/review/recordings.py",
            "label-batch",
            "--source-batch", str(batch_root / "cli-source" / "batch.json"),
            "--decisions-base64", payload,
            "--output-batch-id", "cli-label",
            "--batch-root", str(batch_root),
        ],
        cwd=Path(__file__).resolve().parents[4],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert (batch_root / "cli-label" / "batch.json").is_file()
    review = json.loads((review_root / sid / "review.json").read_text(encoding="utf-8"))
    assert any(row.get("case_id") == "cli-neg" for row in review["findings"])


def test_inspect_cli_transport_dir_stages_only_current_packet(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    session = root / "20260922_131000_transport"
    review_dir = tmp_path / "review"
    transport_dir = tmp_path / "transport"
    session.mkdir(parents=True)
    review_dir.mkdir()
    _write_video(session / "camera_a.mp4", fps=10.0, frames=20)
    _write_video(session / "camera_b.mp4", fps=10.0, frames=20, offset=30)
    (session / "manifest.json").write_text(json.dumps({
        "duration_seconds": 2.0,
        "target_fps": 10.0,
        "review_summary": {
            "has_people": True,
            "peak_people": 1,
            "passage_events": [],
        },
    }), encoding="utf-8")
    stale = review_dir / "stale_old_evidence.jpg"
    assert cv2.imwrite(str(stale), np.full((50, 50, 3), 80, dtype=np.uint8))

    completed = subprocess.run(
        [
            sys.executable,
            "pipeline/passage/review/recordings.py",
            "inspect",
            "--session", str(session),
            "--output-dir", str(review_dir),
            "--transport-dir", str(transport_dir),
            "--mode", "blind",
            "--from", "0.0",
            "--to", "1.0",
            "--fps", "8",
            "--frames", "8",
            "--view", "sheet",
        ],
        cwd=Path(__file__).resolve().parents[4],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert (transport_dir / "review.json").is_file()
    transported_images = list(transport_dir.rglob("*.jpg"))
    assert transported_images
    assert not (transport_dir / stale.name).exists()
    assert stale.is_file()


def test_day_plan_reuses_navigation_cache_for_deep_no_event_scan(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    session = root / "20260924_120000_active"
    session.mkdir(parents=True)
    (session / "manifest.json").write_text(json.dumps({
        "duration_seconds": 2.0,
        "target_fps": 10.0,
        "review_summary": {
            "has_people": True,
            "peak_people": 1,
            "first_person_at_seconds": 0.0,
            "last_person_at_seconds": 1.9,
            "passage_events": [],
        },
    }), encoding="utf-8")
    first_ns = 10_000_000_000
    rows = []
    for index in range(20):
        track = {
            "track_id": 7,
            "bbox": [10, 10, 40, 100 if 6 <= index <= 10 else 75],
            "confidence": 0.9,
            "pose_keypoints": [[1, 2, 0.9], [2, 3, 0.9], [3, 4, 0.9]],
        }
        rows.append({
            "sample_index": index,
            "recorded_at_monotonic_ns": first_ns + index * 100_000_000,
            "capture_skew_ms": 2.0,
            "A": {"detector_signal": {"usable": True}},
            "B": {"detector_signal": {"usable": True}},
            "tracks": {
                "A": {"frame_size": [100, 100], "tracks": [track]},
                "B": {"frame_size": [100, 100], "tracks": [track]},
            },
        })
    (session / "samples.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )
    reviews = tmp_path / "reviews"

    first = day_plan(root, date="2026-09-24", benchmark_manifest=None, review_root=reviews, deep_metadata=True)
    second = day_plan(root, date="2026-09-24", benchmark_manifest=None, review_root=reviews, deep_metadata=True)

    assert first["summary"]["metadata_cache_misses"] == 1
    assert first["summary"]["metadata_cache_hits"] == 0
    assert second["summary"]["metadata_cache_hits"] == 1
    assert second["summary"]["metadata_cache_misses"] == 0
    assert any(row["kind"] == "metadata_activity" for row in second["candidates"])

def test_review_queue_stratifies_days_and_excludes_benchmark_sessions(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    root.mkdir()
    specs = [
        ("20260921_090000_a", 1, 45, 15),
        ("20260921_100000_b", 7, 240, 15),
        ("20260922_090000_c", 2, 90, 15),
        ("20260922_100000_d", 4, 220, 15),
        ("20260922_110000_lowfps", 9, 200, 2),
    ]
    for session_id, peak, duration, fps in specs:
        session = root / session_id
        session.mkdir()
        (session / "manifest.json").write_text(json.dumps({
            "session_id": session_id,
            "state": "complete",
            "duration_seconds": duration,
            "target_fps": fps,
            "paired_samples": max(1, int(duration * fps)),
            "dropped_pairs": 0,
            "review_summary": {"has_people": True, "peak_people": peak},
        }), encoding="utf-8")
    benchmark = tmp_path / "bench.json"
    benchmark.write_text(json.dumps({
        "sessions": [{"session_id": "20260921_090000_a"}],
    }), encoding="utf-8")

    result = review_queue(root, benchmark_manifest=benchmark, per_day=2, limit=4)

    ids = [row["session_id"] for row in result["sessions"]]
    assert "20260921_090000_a" not in ids
    assert "20260922_110000_lowfps" not in ids
    assert result["summary"]["selected_day_count"] == 2
    assert result["metadata_policy"] == "person_activity_recorder_metadata_only; completed paired recordings; Passage outputs hidden"
    assert {row["day"] for row in result["sessions"]} == {"20260921", "20260922"}


def test_triage_review_queue_ranks_transfer_like_safe_evidence_without_truth(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    root.mkdir()
    queue_rows = []
    first_ns = 50_000_000_000
    for name, transfer in (("20260921_090000_transfer", True), ("20260922_090000_one_side", False)):
        session = root / name
        session.mkdir()
        rows = []
        for index in range(30):
            if transfer:
                a_tracks = [{"track_id": 1, "bbox": [20, 10, 40, 80], "confidence": 0.9, "pose_keypoints": [[1,2,0.9],[2,3,0.8],[3,4,0.7]]}] if index < 12 else []
                b_tracks = [{"track_id": 2, "bbox": [30, 10, 50, 80], "confidence": 0.9, "pose_keypoints": [[1,2,0.9],[2,3,0.8],[3,4,0.7]]}] if index >= 14 else []
            else:
                a_tracks = [{"track_id": 3, "bbox": [20, 10, 40, 80], "confidence": 0.9, "pose_keypoints": [[1,2,0.9],[2,3,0.8],[3,4,0.7]]}]
                b_tracks = []
            rows.append({
                "sample_index": index,
                "recorded_at_monotonic_ns": first_ns + index * 100_000_000,
                "capture_skew_ms": 4.0,
                "A": {"detector_signal": {"usable": True}},
                "B": {"detector_signal": {"usable": True}},
                "tracks": {
                    "A": {"frame_size": [100,100], "tracks": a_tracks},
                    "B": {"frame_size": [100,100], "tracks": b_tracks},
                    "passage": {"events": [{"event_id": "MUST_NOT_READ"}]},
                },
            })
        (session / "samples.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows), encoding="utf-8")
        queue_rows.append({
            "session_id": name,
            "path": str(session),
            "day": name[:8],
            "crowd_stratum": "solo",
            "duration_stratum": "short",
            "target_fps": 10.0,
            "peak_people": 1,
            "duration_seconds": 3.0,
        })
    queue_path = tmp_path / "queue.json"
    queue_path.write_text(json.dumps({"sessions": queue_rows}), encoding="utf-8")

    result = triage_review_queue(queue_path, max_windows=4)
    rendered = json.dumps(result, sort_keys=True)

    assert result["sessions"][0]["session_id"].endswith("transfer")
    assert result["sessions"][0]["transfer_window_count"] >= 1
    assert all(row["truth"] is None for row in result["sessions"])
    assert "MUST_NOT_READ" not in rendered
    assert result["metadata_policy"].startswith("YOLO_pose_TrackTrack_timing_only")


def test_triage_review_queue_retains_metadata_when_sidecar_missing(tmp_path: Path) -> None:
    session = tmp_path / "20260921_090000_missing"
    session.mkdir()
    (session / "camera_a.mp4").write_bytes(b"a")
    (session / "camera_b.mp4").write_bytes(b"b")
    queue_path = tmp_path / "queue.json"
    queue_path.write_text(json.dumps({"sessions": [{
        "session_id": session.name,
        "path": str(session),
        "day": "20260921",
        "crowd_stratum": "solo",
        "duration_stratum": "medium",
        "target_fps": 15.0,
        "peak_people": 1,
        "duration_seconds": 60.0,
    }]}), encoding="utf-8")

    result = triage_review_queue(queue_path)
    row = result["sessions"][0]

    assert row["status"] == "sidecar_unavailable"
    assert row["video_reviewable"] is True
    assert row["day"] == "20260921"
    assert row["crowd_stratum"] == "solo"
    assert row["duration_seconds"] == 60.0
    assert result["summary"]["sidecar_unavailable_session_count"] == 1
    assert result["summary"]["video_reviewable_session_count"] == 1


def test_plan_from_samples_finds_pose_identity_and_in_clip_event(tmp_path: Path) -> None:
    path = tmp_path / "samples.jsonl"
    first_ns = 10_000_000_000
    rows = []
    for index in range(16):
        t = index * 0.1
        track = {"track_id": 7, "pose_keypoints": None, "decision_label": None, "passage_identity": None, "appearance_identity": None}
        if 5 <= index <= 8:
            track["pose_keypoints"] = [[1.0, 2.0, 0.9]]
        if index >= 10:
            track["decision_label"] = "Ada"
        event = {
            "event_id": "passage:test:1",
            "revision": 1,
            "timestamp_ms": first_ns / 1e6 + 1200.0,
            "status": "confirmed",
            "direction": "entry",
        }
        rows.append({
            "sample_index": index,
            "recorded_at_monotonic_ns": first_ns + int(t * 1e9),
            "tracks": {
                "A": {"tracks": [track]},
                "B": {"tracks": []},
                "passage": {"events": [event] if index >= 12 else []},
            },
        })
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    result = plan_from_samples(path, max_windows=8)
    reasons = {reason for window in result["windows"] for reason in window["reasons"]}

    assert "pose:A:appeared" in reasons
    assert "identity:resolved" in reasons
    assert "passage:confirmed" in reasons
    assert result["summary"]["sample_count"] == 16
    assert result["metadata_policy"] == "development_only_model_metadata_opened"


def test_safe_sample_plan_finds_transfer_like_cues_without_candidate_fields(tmp_path: Path) -> None:
    path = tmp_path / "samples.jsonl"
    first_ns = 10_000_000_000
    rows = []
    for index in range(8):
        a_tracks = [] if index >= 3 else [{"track_id": 11, "bbox": [10, 10, 30, 80], "confidence": 0.8, "pose_keypoints": [[1, 2, 0.9], [2, 3, 0.8], [3, 4, 0.7]], "decision_label": "DO_NOT_READ"}]
        b_tracks = [{"track_id": 22, "bbox": [20, 10, 40, 80], "confidence": 0.8, "pose_keypoints": None, "appearance_identity": "DO_NOT_READ"}] if index >= 5 else []
        rows.append({
            "sample_index": index,
            "recorded_at_monotonic_ns": first_ns + index * 100_000_000,
            "capture_skew_ms": 12.0,
            "A": {"detector_signal": {"usable": True}},
            "B": {},
            "tracks": {
                "A": {"frame_size": [100, 100], "tracks": a_tracks},
                "B": {"frame_size": [100, 100], "tracks": b_tracks},
                "passage": {"events": [{"event_id": "MUST_NOT_LEAK", "direction": "exit"}]},
            },
        })
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    result = plan_from_safe_samples(path, max_windows=4, media_fps=10.0)
    rendered = json.dumps(result, sort_keys=True)

    assert result["metadata_policy"].startswith("YOLO_pose_TrackTrack_timing_only")
    assert any("safe_transfer_like:A_loss_B_birth" in row["reasons"] for row in result["windows"])
    assert result["timeline"]
    assert any(
        endpoint["track_id"] == 11
        for window in result["windows"]
        for endpoint in window["track_endpoints"]["A"]
    )
    assert any(
        endpoint["track_id"] == 22
        for window in result["windows"]
        for endpoint in window["track_endpoints"]["B"]
    )
    assert all(
        0.0 <= endpoint["pose_fraction"] <= 1.0
        for window in result["windows"]
        for side in ("A", "B")
        for endpoint in window["track_endpoints"][side]
    )
    assert "MUST_NOT_LEAK" not in rendered
    assert "DO_NOT_READ" not in rendered


def test_safe_sample_plan_rejects_birth_well_before_loss_as_transfer(tmp_path: Path) -> None:
    path = tmp_path / "samples.jsonl"
    first_ns = 60_000_000_000
    rows = []
    for index in range(30):
        a_tracks = [{
            "track_id": 10, "bbox": [20, 10, 40, 80], "confidence": 0.9,
            "pose_keypoints": [[1,2,0.9],[2,3,0.8],[3,4,0.7]],
        }] if index < 15 else []
        b_tracks = [{
            "track_id": 20, "bbox": [30, 10, 50, 80], "confidence": 0.9,
            "pose_keypoints": [[1,2,0.9],[2,3,0.8],[3,4,0.7]],
        }] if index >= 5 else []
        rows.append({
            "sample_index": index,
            "recorded_at_monotonic_ns": first_ns + index * 100_000_000,
            "capture_skew_ms": 3.0,
            "A": {"detector_signal": {"usable": True}},
            "B": {"detector_signal": {"usable": True}},
            "tracks": {
                "A": {"frame_size": [100, 100], "tracks": a_tracks},
                "B": {"frame_size": [100, 100], "tracks": b_tracks},
                "passage": {"events": [{"event_id": "MUST_NOT_READ"}]},
            },
        })
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    result = plan_from_safe_samples(path, max_windows=4, media_fps=10.0)
    transfer_reasons = [
        reason
        for window in result["windows"]
        for reason in window["reasons"]
        if reason.startswith("safe_transfer_like:")
    ]

    assert transfer_reasons == []
    assert "MUST_NOT_READ" not in json.dumps(result, sort_keys=True)


def test_safe_sample_plan_surfaces_sustained_bottom_proximity_on_both_cameras(tmp_path: Path) -> None:
    path = tmp_path / "samples.jsonl"
    first_ns = 70_000_000_000
    rows = []
    for index in range(12):
        a_bottom = index in {2, 3, 4}
        b_bottom = index in {5, 6, 7}

        def tracks_for(side: str, touching: bool) -> list[dict]:
            if not touching:
                return []
            return [{
                "track_id": 10 if side == "A" else 20,
                "bbox": [20, 20, 45, 100],
                "confidence": 0.9,
                "pose_keypoints": [[1, 2, 0.9], [2, 3, 0.8], [3, 4, 0.7]],
            }]

        rows.append({
            "sample_index": index,
            "recorded_at_monotonic_ns": first_ns + index * 100_000_000,
            "capture_skew_ms": 5.0,
            "A": {"detector_signal": {"usable": True}},
            "B": {"detector_signal": {"usable": True}},
            "tracks": {
                "A": {"frame_size": [100, 100], "tracks": tracks_for("A", a_bottom)},
                "B": {"frame_size": [100, 100], "tracks": tracks_for("B", b_bottom)},
                "passage": {"events": [{"event_id": "MUST_NOT_READ"}]},
            },
        })
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    result = plan_from_safe_samples(path, max_windows=4, media_fps=10.0)
    reasons = {
        reason
        for window in result["windows"]
        for reason in window.get("reasons", [])
    }

    assert "safe_bottom_proximity:A" in reasons
    assert "safe_bottom_proximity:B" in reasons
    assert "safe_bottom_proximity:both" in reasons
    assert any(window["proximity"]["geometry"] == "near_both" for window in result["windows"])
    assert max(float(row["A_max_bottom_fraction"]) for row in result["timeline"]) == 1.0
    assert max(float(row["B_max_bottom_fraction"]) for row in result["timeline"]) == 1.0
    assert "MUST_NOT_READ" not in json.dumps(result, sort_keys=True)


def test_safe_sample_plan_surfaces_active_contrast_away_from_transfer_cues(tmp_path: Path) -> None:
    path = tmp_path / "samples.jsonl"
    first_ns = 30_000_000_000
    rows = []
    # Stable one-sided person activity from 0-3 s should be contrast material.
    # A true transfer-like lifecycle change around 5 s must not become contrast.
    for index in range(80):
        t = index / 10.0
        if t < 4.0:
            a_tracks = [{
                "track_id": 1,
                "bbox": [20, 10, 45, 85],
                "confidence": 0.9,
                "pose_keypoints": [[1, 2, 0.9], [2, 3, 0.8], [3, 4, 0.7]],
            }]
            b_tracks = []
        elif t < 5.0:
            a_tracks = [{
                "track_id": 2,
                "bbox": [20, 10, 45, 85],
                "confidence": 0.9,
                "pose_keypoints": [[1, 2, 0.9], [2, 3, 0.8], [3, 4, 0.7]],
            }]
            b_tracks = []
        else:
            a_tracks = []
            b_tracks = [{
                "track_id": 3,
                "bbox": [30, 10, 55, 85],
                "confidence": 0.9,
                "pose_keypoints": [[1, 2, 0.9], [2, 3, 0.8], [3, 4, 0.7]],
            }]
        rows.append({
            "sample_index": index,
            "recorded_at_monotonic_ns": first_ns + index * 100_000_000,
            "capture_skew_ms": 5.0,
            "A": {"detector_signal": {"usable": True}},
            "B": {"detector_signal": {"usable": True}},
            "tracks": {
                "A": {"frame_size": [100, 100], "tracks": a_tracks},
                "B": {"frame_size": [100, 100], "tracks": b_tracks},
                "passage": {"events": [{"event_id": "MUST_NOT_READ"}]},
            },
        })
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    result = plan_from_safe_samples(
        path,
        max_windows=4,
        max_contrast_windows=3,
        media_fps=10.0,
    )
    assert result["contrast_candidates"]
    assert result["contrast_candidates"][0]["proximity"]["geometry"] == "far_field_only"

    transfer_times = [
        hint["time_seconds"]
        for window in result["windows"]
        for hint in window.get("cue_hints", [])
        if str(hint["reason"]).startswith("safe_transfer_like:")
    ]
    assert transfer_times
    assert result["contrast_candidates"]
    for candidate in result["contrast_candidates"]:
        assert candidate["review_candidate_kind"] == "contrast_candidate"
        assert candidate["truth"] is None
        assert "contrast_person_activity_without_transfer_cue" in candidate["reasons"]
        assert "background_activity_no_bottom_proximity" in candidate["reasons"]
        assert all(
            abs(float(candidate["center_seconds"]) - float(t)) > 2.5
            for t in transfer_times
        )
    assert "MUST_NOT_READ" not in json.dumps(result, sort_keys=True)


def test_blind_packet_renders_contrast_candidates_without_labeling_them(tmp_path: Path) -> None:
    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=10.0, frames=80, offset=0)
    _write_video(session / "camera_b.mp4", fps=10.0, frames=80, offset=30)
    first_ns = 40_000_000_000
    rows = []
    for index in range(80):
        track = {
            "track_id": 7,
            "bbox": [20, 10, 45, 85],
            "confidence": 0.9,
            "pose_keypoints": [[1, 2, 0.9], [2, 3, 0.8], [3, 4, 0.7]],
        }
        rows.append({
            "sample_index": index,
            "recorded_at_monotonic_ns": first_ns + index * 100_000_000,
            "capture_skew_ms": 3.0,
            "A": {"detector_signal": {"usable": True}},
            "B": {"detector_signal": {"usable": True}},
            "tracks": {
                "A": {"frame_size": [100, 100], "tracks": [track]},
                "B": {"frame_size": [100, 100], "tracks": []},
                "passage": {"events": []},
            },
        })
    (session / "samples.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )

    result = packet(
        session,
        tmp_path / "inspect",
        mode="blind",
        overview_frames=6,
        max_windows=1,
        max_contrast_windows=2,
        max_focus_frames=8,
    )

    assert result["contrast_windows"]
    for window in result["contrast_windows"]:
        assert window["review_candidate_kind"] == "contrast_candidate"
        assert window["truth"] is None
        assert all(Path(page["path"]).is_file() for page in window["storyboard"]["pages"])
    compact = _compact_cli_result("inspect", result)
    assert compact["contrast_windows"]
    assert all(row["truth"] is None for row in compact["contrast_windows"])



def test_storyboard_renders_synchronized_pages(tmp_path: Path) -> None:
    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "camera_a.mp4", offset=0)
    _write_video(session / "camera_b.mp4", offset=30)

    result = storyboard(session, tmp_path / "packet", start_seconds=0.2, end_seconds=1.2, sample_fps=5.0, tiles_per_page=4, columns=2)

    assert result["summary"]["sample_count"] >= 5
    assert result["summary"]["page_count"] >= 2
    assert all(Path(page["path"]).is_file() for page in result["pages"])
    assert [row["label"] for row in result["videos"]] == ["A / INSIDE", "B / OUTSIDE"]


def test_storyboard_auto_layout_stays_near_square_for_one_or_two_cameras(tmp_path: Path) -> None:
    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=10.0, frames=20)
    _write_video(session / "camera_b.mp4", fps=10.0, frames=20, offset=30)

    both = storyboard(
        session,
        tmp_path / "both",
        start_seconds=0.0,
        end_seconds=1.1,
        sample_fps=10.0,
        tiles_per_page=12,
        columns=0,
        camera_width=320,
        camera="both",
    )
    inside = storyboard(
        session,
        tmp_path / "inside",
        start_seconds=0.0,
        end_seconds=1.1,
        sample_fps=10.0,
        tiles_per_page=12,
        columns=0,
        camera_width=320,
        camera="inside",
    )

    assert both["summary"]["columns"] == 2
    assert inside["summary"]["columns"] == 3
    assert both["summary"]["layout_mode"] == "auto_square"
    assert inside["summary"]["layout_mode"] == "auto_square"

    partial = storyboard(
        session,
        tmp_path / "partial",
        start_seconds=0.0,
        end_seconds=1.5,
        sample_fps=10.0,
        tiles_per_page=12,
        columns=0,
        camera_width=320,
        camera="both",
    )
    assert len(partial["pages"]) == 2
    assert partial["pages"][0]["columns"] == 2
    assert partial["pages"][1]["columns"] == 1


def test_trail_stacks_two_cameras_into_one_readable_motion_image(tmp_path: Path) -> None:
    session = tmp_path / "session"
    session.mkdir()
    _write_moving_video(session / "camera_a.mp4")
    _write_moving_video(session / "camera_b.mp4", reverse=True)

    result = trail(
        session,
        tmp_path / "trail",
        start_seconds=0.0,
        end_seconds=2.5,
        frame_budget=16,
        camera_width=320,
    )

    assert result["summary"]["visual_kind"] == "temporal_motion_trail"
    assert result["summary"]["sample_count"] <= 16
    image = cv2.imread(result["pages"][0]["path"])
    assert image is not None
    height, width = image.shape[:2]
    assert 0.8 <= width / height <= 1.3
    assert float(image.std()) > 5.0


def test_adaptive_sample_times_are_bounded_and_focus_near_center() -> None:
    times = adaptive_sample_times(10.0, 20.0, center_seconds=16.0, frame_budget=16, focus_seconds=2.0)

    assert len(times) <= 16
    assert times == sorted(set(times))
    assert all(10.0 <= value <= 20.0 for value in times)
    assert 16.0 in times
    assert sum(15.0 <= value <= 17.0 for value in times) >= 8
    assert times[0] == 10.0
    assert times[-1] == 20.0


def test_zoom_renders_one_bounded_adaptive_sheet(tmp_path: Path) -> None:
    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "camera_a.mp4", offset=0)
    _write_video(session / "camera_b.mp4", offset=30)

    result = zoom(
        session,
        tmp_path / "zoom",
        start_seconds=0.2,
        end_seconds=1.6,
        center_seconds=0.9,
        frame_budget=12,
        focus_seconds=0.6,
        camera_width=180,
        columns=3,
    )

    assert result["window"]["sampling_mode"] == "explicit_times"
    assert result["summary"]["sample_count"] <= 12
    assert result["summary"]["page_count"] == 1
    assert Path(result["pages"][0]["path"]).is_file()


def test_native_fps_zoom_does_not_skip_frames_from_half_frame_start(tmp_path: Path) -> None:
    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=15.0, frames=600, offset=0)
    _write_video(session / "camera_b.mp4", fps=15.0, frames=600, offset=30)

    result = zoom(
        session,
        tmp_path / "zoom-native",
        start_seconds=35.1,
        end_seconds=36.5,
        frame_budget=64,
        sample_fps=15.0,
        fps_ceiling=15.0,
        camera_width=180,
        columns=3,
    )

    indices = [
        frame["cameras"]["A"]["frame_index"]
        for page in result["pages"]
        for frame in page["frames"]
    ]
    assert indices == list(range(indices[0], indices[-1] + 1))
    assert result["adaptive_sampling"]["requested_fps"] == 15.0


def test_plan_defaults_to_track_fallback(tmp_path: Path) -> None:
    path = tmp_path / "samples.jsonl"
    first_ns = 20_000_000_000
    rows = []
    for index in range(6):
        tracks = [] if index < 2 else [{"track_id": 4, "pose_keypoints": None}]
        rows.append({
            "sample_index": index,
            "recorded_at_monotonic_ns": first_ns + index * 100_000_000,
            "tracks": {"A": {"tracks": tracks}, "B": {"tracks": []}, "passage": {"events": []}},
        })
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    result = plan_from_samples(path)

    assert result["summary"]["window_count"] == 1
    assert result["windows"][0]["reasons"] == ["track:A:change"]


def test_blind_pixel_plan_finds_activity_without_manifest_or_samples(tmp_path: Path) -> None:
    session = tmp_path / "session"
    session.mkdir()
    fps = 10.0
    writer_a = cv2.VideoWriter(str(session / "camera_a.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 90))
    writer_b = cv2.VideoWriter(str(session / "camera_b.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 90))
    assert writer_a.isOpened() and writer_b.isOpened()
    try:
        for index in range(50):
            a = np.zeros((90, 160, 3), dtype=np.uint8)
            b = np.zeros((90, 160, 3), dtype=np.uint8)
            if 18 <= index <= 30:
                x = 10 + (index - 18) * 7
                cv2.rectangle(a, (x, 20), (x + 28, 75), (255, 255, 255), -1)
            writer_a.write(a)
            writer_b.write(b)
    finally:
        writer_a.release(); writer_b.release()

    result = plan_from_pixels(
        session,
        sample_fps=5.0,
        activity_threshold=0.02,
        max_windows=4,
        analysis_width=160,
    )

    assert result["metadata_policy"] == "candidate_output_metadata_not_opened"
    assert result["summary"]["active_sample_count"] > 0
    assert result["summary"]["window_count"] >= 1
    assert all(window["reasons"] == ["pixel_activity"] for window in result["windows"])


def test_blind_packet_uses_pixel_activity_and_dynamic_focus_budget(tmp_path: Path) -> None:
    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=10.0, frames=40, offset=0)
    _write_video(session / "camera_b.mp4", fps=10.0, frames=40, offset=30)

    result = packet(
        session,
        tmp_path / "inspect",
        mode="blind",
        overview_frames=8,
        focus_fps=10.0,
        max_focus_frames=12,
        max_windows=2,
        blind_activity_fps=2.0,
        blind_activity_threshold=0.0,
    )

    assert result["plan"]["metadata_policy"] == "candidate_output_metadata_not_opened"
    assert result["strategy"]["max_focus_frames_per_window"] == 12
    assert result["strategy"]["metadata_opened"] is False
    assert result["strategy"]["metadata_signals_requested"] == []
    assert result["overview"]["summary"]["sample_count"] == 8
    assert result["overview"]["pages"][0]["sha256"]
    for window in result["focus_windows"]:
        assert window["storyboard"]["summary"]["sample_count"] <= 12
        assert window["effective_focus_fps"] <= 10.0


def test_agent_packet_cache_reuses_exact_sources_and_parameters(tmp_path: Path) -> None:
    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=10.0, frames=30, offset=0)
    _write_video(session / "camera_b.mp4", fps=10.0, frames=30, offset=30)
    output = tmp_path / "inspect"

    first = packet(
        session,
        output,
        mode="blind",
        overview_frames=6,
        max_windows=1,
        max_focus_frames=8,
        blind_activity_threshold=0.0,
    )
    second = packet(
        session,
        output,
        mode="blind",
        overview_frames=6,
        max_windows=1,
        max_focus_frames=8,
        blind_activity_threshold=0.0,
    )

    assert first["reused"] is False
    assert second["reused"] is True
    assert second["source_fingerprints"] == first["source_fingerprints"]


def test_review_source_hash_cache_reuses_stable_files_but_invalidates_on_stat_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pipeline.passage.review.recordings as harness

    session = tmp_path / "session"
    session.mkdir()
    (session / "camera_a.mp4").write_bytes(b"a" * 4096)
    (session / "camera_b.mp4").write_bytes(b"b" * 4096)
    cache_dir = tmp_path / "review"
    original_sha256 = harness._sha256
    calls: list[str] = []

    def counted(path: Path) -> str:
        calls.append(Path(path).name)
        return original_sha256(Path(path))

    monkeypatch.setattr(harness, "_sha256", counted)
    first = harness._packet_source_fingerprints(
        session,
        mode="blind",
        cache_dir=cache_dir,
    )
    assert calls == ["camera_a.mp4", "camera_b.mp4"]

    second = harness._packet_source_fingerprints(
        session,
        mode="blind",
        cache_dir=cache_dir,
    )
    assert second == first
    assert calls == ["camera_a.mp4", "camera_b.mp4"]

    with (session / "camera_a.mp4").open("ab") as handle:
        handle.write(b"changed")
    third = harness._packet_source_fingerprints(
        session,
        mode="blind",
        cache_dir=cache_dir,
    )
    assert calls == ["camera_a.mp4", "camera_b.mp4", "camera_a.mp4"]
    assert third[0] != first[0]
    assert third[1] == first[1]

    harness._packet_source_fingerprints(session, mode="blind")
    assert calls[-2:] == ["camera_a.mp4", "camera_b.mp4"]


def test_agent_packet_can_share_case_directory_with_other_evidence(tmp_path: Path) -> None:
    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=10.0, frames=20, offset=0)
    _write_video(session / "camera_b.mp4", fps=10.0, frames=20, offset=30)
    output = tmp_path / "case"
    output.mkdir()
    evidence = output / "passage-evidence.json"
    evidence.write_text('{"owner":"passage"}\n', encoding="utf-8")

    result = packet(
        session,
        output,
        mode="blind",
        start_seconds=0.2,
        end_seconds=1.0,
        frame_budget=8,
    )

    assert result["reused"] is False
    assert evidence.read_text(encoding="utf-8") == '{"owner":"passage"}\n'
    assert (output / "index.json").is_file()
    assert (output / "review.json").is_file()


def test_agent_packet_cache_rebuilds_after_parameter_or_page_change(tmp_path: Path) -> None:
    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=10.0, frames=30, offset=0)
    _write_video(session / "camera_b.mp4", fps=10.0, frames=30, offset=30)
    output = tmp_path / "inspect"

    first = packet(
        session,
        output,
        mode="blind",
        overview_frames=6,
        max_windows=1,
        max_focus_frames=8,
        blind_activity_threshold=0.0,
    )
    page = Path(first["overview"]["pages"][0]["path"])
    page.write_bytes(b"stale-page")

    repaired = packet(
        session,
        output,
        mode="blind",
        overview_frames=6,
        max_windows=1,
        max_focus_frames=8,
        blind_activity_threshold=0.0,
    )
    assert repaired["reused"] is False
    assert page.read_bytes() != b"stale-page"

    changed = packet(
        session,
        output,
        mode="blind",
        overview_frames=7,
        max_windows=1,
        max_focus_frames=8,
        blind_activity_threshold=0.0,
    )
    assert changed["reused"] is False
    assert changed["request"]["overview_frames"] == 7


def test_focused_inspect_has_unique_frame_refs_and_preserves_review(tmp_path: Path) -> None:
    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=5, frames=10)
    _write_video(session / "camera_b.mp4", fps=5, frames=10)
    output = tmp_path / "review"
    result = packet(session, output, mode="blind", start_seconds=0.2, end_seconds=0.8, frame_budget=16)
    story = result["focus_windows"][0]["storyboard"]
    assert story["summary"]["sample_count"] <= 4
    refs = [ref for page in story["pages"] for ref in page["frames"]]
    indices = [ref["cameras"]["A"]["frame_index"] for ref in refs]
    assert len(indices) == len(set(indices))
    review = Path(result["review_path"])
    saved = json.loads(review.read_text())
    saved["findings"].append({"case_id": "keep-my-review"})
    review.write_text(json.dumps(saved))
    packet(session, output, mode="blind", start_seconds=0.0, end_seconds=1.4, frame_budget=12)
    assert json.loads(review.read_text())["findings"] == [{"case_id": "keep-my-review"}]


def test_focused_inspect_preserves_prior_range_evidence(tmp_path: Path) -> None:
    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=10, frames=30)
    _write_video(session / "camera_b.mp4", fps=10, frames=30, offset=30)
    output = tmp_path / "review"

    first = packet(
        session,
        output,
        mode="blind",
        start_seconds=0.4,
        end_seconds=1.0,
        frame_budget=8,
        sample_fps=-1.0,
        view="sheet",
    )
    first_page = Path(first["focus_windows"][0]["storyboard"]["pages"][0]["path"])
    first_bytes = first_page.read_bytes()
    first_window_id = first["focus_windows"][0]["window_id"]

    second = packet(
        session,
        output,
        mode="blind",
        start_seconds=1.6,
        end_seconds=2.2,
        frame_budget=8,
        sample_fps=8.0,
        view="sheet",
    )
    second_page = Path(second["focus_windows"][0]["storyboard"]["pages"][0]["path"])

    assert first_window_id != second["focus_windows"][0]["window_id"]
    assert first_page != second_page
    assert first_page.is_file()
    assert first_page.read_bytes() == first_bytes


def test_focused_inspect_recovers_when_review_survives_missing_index(tmp_path: Path) -> None:
    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=5, frames=10)
    _write_video(session / "camera_b.mp4", fps=5, frames=10)
    output = tmp_path / "review"
    result = packet(session, output, mode="blind", start_seconds=0.2, end_seconds=0.8, frame_budget=8)
    review_path = Path(result["review_path"])
    review = json.loads(review_path.read_text(encoding="utf-8"))
    review["findings"] = [{"case_id": "keep-after-render-failure"}]
    review_path.write_text(json.dumps(review), encoding="utf-8")
    Path(result["index_path"]).unlink()

    repaired = packet(
        session,
        output,
        mode="blind",
        start_seconds=0.2,
        end_seconds=0.8,
        frame_budget=8,
    )

    assert repaired["reused"] is False
    assert Path(repaired["index_path"]).is_file()
    assert json.loads(review_path.read_text(encoding="utf-8"))["findings"] == [
        {"case_id": "keep-after-render-failure"}
    ]


def test_focused_inspect_rejects_bad_frame_budget_before_touching_cached_packet(tmp_path: Path) -> None:
    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=5, frames=10)
    _write_video(session / "camera_b.mp4", fps=5, frames=10)
    output = tmp_path / "review"
    result = packet(session, output, mode="blind", start_seconds=0.2, end_seconds=0.8, frame_budget=8)
    index_path = Path(result["index_path"])
    before = index_path.read_bytes()

    with pytest.raises(ValueError, match="frame_budget must be between 2 and 64"):
        packet(session, output, mode="blind", start_seconds=0.2, end_seconds=0.8, frame_budget=65)

    assert index_path.read_bytes() == before


def test_passage_selected_inspect_records_explicit_selection_provenance(tmp_path: Path) -> None:
    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=5, frames=10)
    _write_video(session / "camera_b.mp4", fps=5, frames=10)
    output = tmp_path / "review"

    packet(
        session,
        output,
        mode="discovery",
        start_seconds=0.2,
        end_seconds=0.8,
        frame_budget=8,
        selection_integrity="passage_output_selected_audit",
    )

    review = json.loads((output / "review.json").read_text(encoding="utf-8"))
    assert review["review"]["selection_integrity"] == "passage_output_selected_audit"
    assert review["review"]["candidate_output_opened_before_truth"] is True


def test_empty_review_can_upgrade_to_more_specific_selection_provenance(tmp_path: Path) -> None:
    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=5, frames=10)
    _write_video(session / "camera_b.mp4", fps=5, frames=10)
    output = tmp_path / "review"
    packet(session, output, mode="discovery", start_seconds=0.2, end_seconds=0.8, frame_budget=8)

    packet(
        session,
        output,
        mode="discovery",
        start_seconds=0.2,
        end_seconds=0.8,
        frame_budget=8,
        selection_integrity="passage_output_selected_audit",
    )

    review = json.loads((output / "review.json").read_text(encoding="utf-8"))
    assert review["review"]["selection_integrity"] == "passage_output_selected_audit"
    assert review["review"]["candidate_output_opened_before_truth"] is True


def test_review_promotion_freezes_source_bound_passage_truth(tmp_path: Path) -> None:
    session = tmp_path / "session-123"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=10.0, frames=20)
    _write_video(session / "camera_b.mp4", fps=10.0, frames=20, offset=30)
    packet_result = packet(
        session,
        tmp_path / "review",
        mode="blind",
        start_seconds=0.2,
        end_seconds=1.2,
        frame_budget=8,
    )
    review_path = Path(packet_result["review_path"])
    review = json.loads(review_path.read_text())
    review["reviewed_intervals"] = [{"start_seconds": 0.3, "end_seconds": 0.9}]
    review["findings"] = [
        {
            "case_id": "passby-1",
            "status": "reviewed",
            "start_seconds": 0.3,
            "end_seconds": 0.9,
            "camera_role": "both",
            "truth": "no_crossing",
            "failure_type": "hard_negative",
            "notes": "outside pass-by, inside empty",
        }
    ]
    review_path.write_text(json.dumps(review), encoding="utf-8")
    output = tmp_path / "passage-truth.json"

    truth = promote_passage_review(review_path, output)

    assert output.is_file()
    assert truth["session_id"] == "session-123"
    assert truth["timebase"]["mode"] == "paired_media_time"
    assert truth["events"] == []
    assert truth["review"]["reviewer_kind"] == "agent_visual_review"
    assert truth["review"]["candidate_output_opened_before_truth"] is False
    assert truth["review"]["selection_integrity"] == "candidate_blind_review_packet"
    assert truth["hard_negative_intervals"] == [
        {
            "start_seconds": 0.3,
            "end_seconds": 0.9,
            "description": "outside pass-by, inside empty",
        }
    ]
    assert truth["source_videos"]["inside"]["frames"] == 20
    assert truth["source_videos"]["outside"]["frames"] == 20


def test_review_promotion_can_require_explicit_provenance(tmp_path: Path) -> None:
    session = tmp_path / "session-123"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=10.0, frames=20)
    _write_video(session / "camera_b.mp4", fps=10.0, frames=20, offset=30)
    packet_result = packet(
        session,
        tmp_path / "review",
        mode="blind",
        start_seconds=0.2,
        end_seconds=1.2,
        frame_budget=8,
    )
    review_path = Path(packet_result["review_path"])
    review = json.loads(review_path.read_text(encoding="utf-8"))
    review.pop("review")
    review["reviewed_intervals"] = [{"start_seconds": 0.3, "end_seconds": 0.9}]
    review["findings"] = [{
        "case_id": "passby-1",
        "status": "reviewed",
        "start_seconds": 0.3,
        "end_seconds": 0.9,
        "camera_role": "both",
        "truth": "no_crossing",
    }]
    review_path.write_text(json.dumps(review), encoding="utf-8")

    with pytest.raises(ValueError, match="explicit review provenance"):
        promote_passage_review(
            review_path,
            tmp_path / "passage-truth.json",
            require_provenance=True,
        )


def test_label_review_records_idempotent_agent_decision(tmp_path: Path) -> None:
    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=10.0, frames=20)
    _write_video(session / "camera_b.mp4", fps=10.0, frames=20, offset=30)
    result = packet(
        session,
        tmp_path / "review",
        mode="blind",
        start_seconds=0.2,
        end_seconds=1.2,
        frame_budget=8,
    )
    review_path = Path(result["review_path"])
    claim_dir = review_path.parent.parent / ".claims" / review_path.parent.name
    claim_dir.mkdir(parents=True)
    (claim_dir / "claim.json").write_text(json.dumps({
        "session_id": review_path.parent.name,
        "owner": "agent-a",
        "expires_at_unix": 9_999_999_999.0,
    }), encoding="utf-8")

    first = label_review(
        review_path,
        truth="entry",
        start_seconds=0.4,
        end_seconds=0.9,
        case_id="entry-1",
        notes="visible outside to inside transfer",
        release_claim=True,
    )
    assert first["claim_released"] is True
    assert not claim_dir.exists()
    claim_dir.mkdir(parents=True)
    (claim_dir / "claim.json").write_text(json.dumps({
        "session_id": review_path.parent.name,
        "owner": "agent-b",
        "expires_at_unix": 9_999_999_999.0,
    }), encoding="utf-8")
    second = label_review(
        review_path,
        truth="entry",
        start_seconds=0.4,
        end_seconds=0.9,
        case_id="entry-1",
        notes="same crossing, independently reviewed wording",
        release_claim=True,
    )

    saved = json.loads(review_path.read_text(encoding="utf-8"))
    assert first["reused"] is False
    assert second["reused"] is True
    assert second["note_mismatch"] is True
    assert second["existing_notes"] == "visible outside to inside transfer"
    assert second["requested_notes"] == "same crossing, independently reviewed wording"
    assert second["claim_released"] is True
    assert not claim_dir.exists()
    assert len(saved["findings"]) == 1
    assert saved["findings"][0]["truth"] == "crossing"
    assert saved["findings"][0]["direction"] == "entry"
    assert saved["reviewed_intervals"] == [{
        "start_seconds": 0.4,
        "end_seconds": 0.9,
        "camera_role": "both",
        "notes": "visible outside to inside transfer",
    }]
    with pytest.raises(ValueError, match="case_id already exists with different content"):
        label_review(
            review_path,
            truth="exit",
            start_seconds=0.4,
            end_seconds=0.9,
            case_id="entry-1",
            notes="conflicting direction must not reuse",
        )


def test_retract_review_preserves_audit_history_and_rebuilds_coverage(tmp_path: Path) -> None:
    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=10.0, frames=20)
    _write_video(session / "camera_b.mp4", fps=10.0, frames=20, offset=30)
    result = packet(
        session,
        tmp_path / "review",
        mode="blind",
        start_seconds=0.2,
        end_seconds=1.8,
        frame_budget=8,
    )
    review_path = Path(result["review_path"])
    label_review(
        review_path,
        truth="no_crossing",
        start_seconds=0.4,
        end_seconds=0.9,
        case_id="wrong-neg",
        notes="initial decision",
    )
    label_review(
        review_path,
        truth="entry",
        start_seconds=1.1,
        end_seconds=1.5,
        case_id="keep-entry",
        notes="confirmed transfer",
    )

    first = retract_review(
        review_path,
        case_id="wrong-neg",
        reason="denser review is ambiguous; keep unknown",
    )
    second = retract_review(
        review_path,
        case_id="wrong-neg",
        reason="same retry is idempotent",
    )

    saved = json.loads(review_path.read_text(encoding="utf-8"))
    assert first["reused"] is False
    assert second["reused"] is True
    assert [row["case_id"] for row in saved["findings"]] == ["keep-entry"]
    assert saved["reviewed_intervals"] == [{
        "start_seconds": 1.1,
        "end_seconds": 1.5,
        "camera_role": "both",
        "notes": "confirmed transfer",
    }]
    assert len(saved["retractions"]) == 1
    assert saved["retractions"][0]["case_id"] == "wrong-neg"
    assert saved["retractions"][0]["finding"]["truth"] == "no_crossing"


def test_review_promotion_requires_explicit_crossing_direction(tmp_path: Path) -> None:
    session = tmp_path / "session-123"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=10.0, frames=20)
    _write_video(session / "camera_b.mp4", fps=10.0, frames=20, offset=30)
    packet_result = packet(
        session,
        tmp_path / "review",
        mode="blind",
        start_seconds=0.2,
        end_seconds=1.2,
        frame_budget=8,
    )
    review_path = Path(packet_result["review_path"])
    review = json.loads(review_path.read_text())
    review["reviewed_intervals"] = [{"start_seconds": 0.3, "end_seconds": 0.9}]
    review["findings"] = [
        {
            "case_id": "crossing-1",
            "status": "reviewed",
            "start_seconds": 0.3,
            "end_seconds": 0.9,
            "camera_role": "both",
            "truth": "crossing",
            "direction": None,
        }
    ]
    review_path.write_text(json.dumps(review), encoding="utf-8")

    with pytest.raises(ValueError, match="requires explicit direction"):
        promote_passage_review(review_path, tmp_path / "passage-truth.json")


def test_review_promotion_rejects_changed_source_bytes(tmp_path: Path) -> None:
    session = tmp_path / "session-123"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=10.0, frames=20)
    _write_video(session / "camera_b.mp4", fps=10.0, frames=20, offset=30)
    packet_result = packet(
        session,
        tmp_path / "review",
        mode="blind",
        start_seconds=0.2,
        end_seconds=1.2,
        frame_budget=8,
    )
    review_path = Path(packet_result["review_path"])
    review = json.loads(review_path.read_text())
    review["reviewed_intervals"] = [{"start_seconds": 0.3, "end_seconds": 0.9}]
    review["findings"] = [
        {
            "case_id": "passby-1",
            "status": "reviewed",
            "start_seconds": 0.3,
            "end_seconds": 0.9,
            "camera_role": "both",
            "truth": "no_crossing",
        }
    ]
    review_path.write_text(json.dumps(review), encoding="utf-8")
    with (session / "camera_a.mp4").open("ab") as handle:
        handle.write(b"changed")

    with pytest.raises(ValueError, match="source bytes changed"):
        promote_passage_review(review_path, tmp_path / "passage-truth.json")


def test_discovery_exports_only_sampled_numeric_evidence(tmp_path: Path) -> None:
    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "camera_a.mp4")
    _write_video(session / "camera_b.mp4")
    rows = [{"sample_index": i, "recorded_at_monotonic_ns": i * 100_000_000,
             "tracks": {"A": {"tracks": [{"track_id": 7, "bbox": [1, 2, 3, 4],
                 "pose_keypoints": [[2, 3, .8]], "decision_label": "PRIVATE_NAME"}]}}}
            for i in range(20)]
    (session / "samples.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = packet(session, tmp_path / "review", start_seconds=0.3, end_seconds=0.9, frame_budget=6)
    story = result["focus_windows"][0]["storyboard"]
    evidence = Path(story["evidence_path"]).read_text()
    assert "PRIVATE_NAME" not in evidence
    samples = json.loads(evidence)["samples"]
    assert samples and len(samples) <= 6
    assert all(3 <= row["sample_index"] <= 9 for row in samples)
    assert samples[0]["cameras"]["A"]["tracks"][0]["pose_keypoints"]


def test_continuous_metadata_changes_do_not_discard_later_spans(tmp_path: Path) -> None:
    path = tmp_path / "samples.jsonl"
    rows = [{"sample_index": i, "recorded_at_monotonic_ns": i * 1_000_000_000,
             "tracks": {"A": {"tracks": [{"track_id": i, "pose_keypoints": [[1, 2, .8]]}]}}}
            for i in range(40)]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = plan_from_samples(path, max_windows=8)
    assert len(result["windows"]) > 1
    assert max(window["end_seconds"] for window in result["windows"]) >= 38


def test_blind_focused_review_never_opens_sidecars(tmp_path: Path, monkeypatch) -> None:
    import pipeline.passage.review.recordings as harness
    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "camera_a.mp4")
    _write_video(session / "camera_b.mp4")
    monkeypatch.setattr(harness, "_samples_path", lambda *_: pytest.fail("blind sidecar access"))
    result = packet(session, tmp_path / "review", mode="blind", start_seconds=0.2, end_seconds=1.0)
    assert result["focus_windows"][0]["storyboard"]["evidence_path"] is None


def test_quiet_spans_do_not_fill_the_image_budget():
    times, receipt = _motion_sample_times([0, 1, 2, 3, 4, 5], [0.001] * 5,
                                         frame_budget=24, fps_ceiling=5)
    assert times == [0, 5]
    assert receipt["quiet_intervals"] == 5


def test_activity_refines_only_the_changing_interval():
    times, _ = _motion_sample_times([0, 1, 2, 3, 4, 5], [0, 0, .2, 0, 0],
                                  frame_budget=24, fps_ceiling=5)
    assert times[0] == 0 and times[-1] == 5
    assert all(2 <= value <= 3 for value in times[1:-1])
    assert len(times) == 8  # six 5 FPS samples in the active second + two endpoints


def test_exposure_change_alone_does_not_request_dense_images():
    before = np.full((90, 160, 3), 80, dtype=np.uint8)
    after = np.full((90, 160, 3), 120, dtype=np.uint8)
    assert _localized_motion(before, after) == 0


def test_explicit_cadence_can_override_quiet_sampling(tmp_path: Path):
    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "camera_a.mp4", frames=20)
    _write_video(session / "camera_b.mp4", frames=20)
    result = packet(session, tmp_path / "review", mode="blind", start_seconds=0, end_seconds=1,
                    sample_fps=5, frame_budget=12)
    story = result["focus_windows"][0]["storyboard"]
    assert story["summary"]["sample_count"] == 6
    assert story["adaptive_sampling"]["requested_fps"] == 5


def test_inspect_mixes_camera_time_and_frame_ranges(tmp_path: Path):
    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "camera_a.mp4", frames=30)
    _write_video(session / "camera_b.mp4", frames=30)
    result = packet(session, tmp_path / "review", mode="blind", segments=[
        {"frame_range": [1, 15], "camera": "inside", "fps": 2},
        {"seconds": [1.5, 2.5], "camera": "outside", "fps": 5, "max_frames": 8},
    ])
    inside, outside = [window["storyboard"] for window in result["focus_windows"]]
    assert [video["label"] for video in inside["videos"]] == ["A / INSIDE"]
    assert [video["label"] for video in outside["videos"]] == ["B / OUTSIDE"]
    refs = [frame for page in inside["pages"] for frame in page["frames"]]
    assert refs[0]["cameras"]["A"]["frame_index"] == 0
    assert refs[-1]["cameras"]["A"]["frame_index"] == 14
    assert outside["summary"]["sample_count"] == 6
    assert Path(result["review_path"]).is_file()


def test_single_camera_inspect_does_not_decode_other_camera(tmp_path: Path, monkeypatch):
    import pipeline.passage.review.recordings as harness
    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "camera_a.mp4")
    _write_video(session / "camera_b.mp4")
    decode = harness._sample_frames_sequential
    def inside_only(path, *args, **kwargs):
        assert path.name == "camera_a.mp4"
        return decode(path, *args, **kwargs)
    monkeypatch.setattr(harness, "_sample_frames_sequential", inside_only)
    result = packet(session, tmp_path / "review", camera="inside", mode="blind",
                    start_seconds=0.1, end_seconds=1.0)
    assert len(result["focus_windows"][0]["storyboard"]["videos"]) == 1


def test_single_camera_inspect_accepts_canonical_replay_names(tmp_path: Path):
    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "cam_A.mp4")
    _write_video(session / "cam_B.mp4", offset=20)

    inside = packet(
        session,
        tmp_path / "inside-review",
        camera="inside",
        mode="blind",
        start_seconds=0.1,
        end_seconds=1.0,
    )
    outside = packet(
        session,
        tmp_path / "outside-review",
        camera="outside",
        mode="blind",
        start_seconds=0.1,
        end_seconds=1.0,
    )

    assert inside["focus_windows"][0]["storyboard"]["videos"][0]["label"] == "A / INSIDE"
    assert outside["focus_windows"][0]["storyboard"]["videos"][0]["label"] == "B / OUTSIDE"


def test_auto_focused_inspect_uses_compact_aligned_timeline(tmp_path: Path) -> None:
    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=10.0, frames=40)
    _write_video(session / "camera_b.mp4", fps=10.0, frames=40, offset=30)

    result = packet(
        session,
        tmp_path / "review",
        mode="blind",
        start_seconds=0.5,
        end_seconds=3.0,
    )
    window = result["focus_windows"][0]
    story = window["storyboard"]
    image = cv2.imread(story["pages"][0]["path"])

    assert window["visual_kind"] == "timeline"
    assert story["summary"]["visual_kind"] == "aligned_camera_timeline"
    assert story["summary"]["sample_count"] == 8
    assert image is not None
    assert image.shape[1] / image.shape[0] < 2.5


def test_native_focused_inspect_renders_contiguous_saved_frames(tmp_path: Path) -> None:
    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=15.0, frames=90)
    _write_video(session / "camera_b.mp4", fps=15.0, frames=90, offset=30)

    result = packet(
        session,
        tmp_path / "review",
        mode="blind",
        start_seconds=0.5,
        end_seconds=1.2,
        sample_fps=-1.0,
    )
    window = result["focus_windows"][0]
    story = window["storyboard"]
    refs = [frame for page in story["pages"] for frame in page["frames"]]
    indexes = [int(frame["cameras"]["A"]["frame_index"]) for frame in refs]

    assert window["visual_kind"] == "sheet"
    assert story["adaptive_sampling"]["method"] == "native_saved_frames"
    assert story["adaptive_sampling"]["requested_fps"] == "native"
    assert indexes == list(range(indexes[0], indexes[-1] + 1))
    assert result["next_action"].startswith("Native saved-frame evidence")


def test_segment_recipe_accepts_native_and_renders_all_saved_frames(tmp_path: Path) -> None:
    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=10.0, frames=50)
    _write_video(session / "camera_b.mp4", fps=10.0, frames=50, offset=30)

    result = packet(
        session,
        tmp_path / "review",
        mode="blind",
        segments=[{"seconds": [1.0, 1.5], "fps": "native", "max_frames": 4}],
    )
    window = result["focus_windows"][0]
    story = window["storyboard"]
    refs = [frame for page in story["pages"] for frame in page["frames"]]
    indexes = [int(frame["cameras"]["A"]["frame_index"]) for frame in refs]

    assert window["visual_kind"] == "sheet"
    assert story["adaptive_sampling"]["method"] == "native_saved_frames"
    assert indexes == list(range(indexes[0], indexes[-1] + 1))
    assert len(indexes) > 4  # native ignores the presentation/frame budget


def test_sparse_frame_sampler_matches_deterministic_sequential_pixels(tmp_path: Path) -> None:
    import pipeline.passage.review.recordings as harness

    path = tmp_path / "camera.mp4"
    _write_video(path, fps=10.0, frames=100)
    times = [0.0, 3.0, 6.0, 9.0]

    sparse = harness._sample_frames_auto(path, times, 160)
    sequential = harness._sample_frames_sequential(path, times, 160)

    assert len(sparse) == len(sequential) == len(times)
    assert all(np.array_equal(left, right) for left, right in zip(sparse, sequential, strict=True))


def test_auto_sampler_uses_sequential_for_short_first_look_and_sparse_for_broad_overview(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pipeline.passage.review.recordings as harness

    calls: list[str] = []
    monkeypatch.setattr(
        harness,
        "_probe",
        lambda _path: {"fps": 15.0, "frame_count": 3000},
    )
    monkeypatch.setattr(
        harness,
        "_sample_frames_sequential",
        lambda *_args, **_kwargs: calls.append("sequential") or [],
    )
    monkeypatch.setattr(
        harness,
        "_sample_frames_sparse_seek",
        lambda *_args, **_kwargs: calls.append("sparse") or [],
    )

    harness._sample_frames_auto(Path("unused.mp4"), np.linspace(0.0, 8.0, 8).tolist(), 300)
    harness._sample_frames_auto(Path("unused.mp4"), np.linspace(0.0, 30.0, 8).tolist(), 300)

    assert calls == ["sequential", "sparse"]


def test_parallel_camera_sampler_preserves_camera_order_and_pixels(tmp_path: Path) -> None:
    import pipeline.passage.review.recordings as harness

    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=10.0, frames=80)
    _write_video(session / "camera_b.mp4", fps=10.0, frames=80, offset=30)
    videos = harness._session_videos(session, "both")
    times = [0.2, 1.0, 2.5, 4.0, 6.5]

    parallel = harness._sample_camera_frames(videos, times, 160)
    sequential = [harness._sample_frames_auto(path, times, 160) for _, path in videos]

    assert len(parallel) == len(sequential) == 2
    for parallel_camera, sequential_camera in zip(parallel, sequential, strict=True):
        assert len(parallel_camera) == len(sequential_camera) == len(times)
        assert all(
            np.array_equal(left, right)
            for left, right in zip(parallel_camera, sequential_camera, strict=True)
        )


def test_blind_safe_sample_loader_strips_only_nested_passage_payload() -> None:
    import pipeline.passage.review.recordings as harness

    row = {
        "sample_index": 3,
        "recorded_at_monotonic_ns": 123,
        "A": {"detector_signal": {"usable": True}},
        "tracks": {
            "A": {"frame_size": [100, 100], "tracks": [{"track_id": 7, "bbox": [1, 2, 3, 99]}]},
            "B": {"frame_size": [100, 100], "tracks": []},
            "passage": {
                "events": [{"reason": "nested { braces } and \\\"quotes\\\"", "scores": [1, 2, {"x": 3}]}],
                "huge": "x" * 5000,
            },
        },
    }
    decoded = harness._loads_blind_safe_sample(json.dumps(row))

    assert decoded["sample_index"] == 3
    assert decoded["tracks"]["A"]["tracks"][0]["bbox"] == [1, 2, 3, 99]
    assert "passage" not in decoded["tracks"]


def test_compact_day_stdout_is_bounded_and_drops_nested_event_payloads() -> None:
    candidates = [
        {
            "kind": "passage_event",
            "priority": 100,
            "session_id": f"session-{index}",
            "start_seconds": float(index),
            "end_seconds": float(index + 1),
            "event_count": 1,
            "passage_confidence_max": 0.9,
            "review_status": "unreviewed",
            "selection_integrity": "passage_output_selected_audit",
            "events": [{"event_id": f"event-{index}", "reason": "large nested payload"}],
        }
        for index in range(20)
    ]
    compact = _compact_cli_result(
        "day",
        {
            "date": "2026-09-22",
            "summary": {"actionable_candidate_count": len(candidates)},
            "next_action": {"action": "inspect"},
            "candidates": candidates,
            "policy": "test",
        },
    )

    assert len(compact["candidates"]) == 8
    assert compact["stdout_truncated"] is True
    assert all("events" not in row for row in compact["candidates"])


def test_require_sha256_fails_closed_on_manifest_drift(tmp_path: Path) -> None:
    import hashlib
    import pipeline.passage.review.recordings as harness

    path = tmp_path / "benchmark.json"
    path.write_text('{"sessions": []}\n', encoding="utf-8")
    expected = hashlib.sha256(path.read_bytes()).hexdigest()

    harness._require_sha256(path, expected, label="benchmark manifest")
    with pytest.raises(RuntimeError, match="benchmark manifest mismatch"):
        harness._require_sha256(path, "0" * 64, label="benchmark manifest")


def test_blind_metadata_inspect_allows_deep_safe_drilldown_without_passage_leak(tmp_path: Path) -> None:
    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=10.0, frames=30)
    _write_video(session / "camera_b.mp4", fps=10.0, frames=30, offset=30)
    rows = []
    first_ns = 50_000_000_000
    for index in range(20):
        touching = 5 <= index <= 9
        tracks = [{
            "track_id": 10,
            "bbox": [20, 20, 45, 90 if not touching else 100],
            "confidence": 0.9,
            "pose_keypoints": [[1, 2, 0.9], [2, 3, 0.8], [3, 4, 0.7]],
        }]
        rows.append({
            "sample_index": index,
            "recorded_at_monotonic_ns": first_ns + index * 100_000_000,
            "capture_skew_ms": 4.0,
            "A": {"detector_signal": {"usable": True}},
            "B": {"detector_signal": {"usable": True}},
            "tracks": {
                "A": {"frame_size": [100, 100], "tracks": tracks},
                "B": {"frame_size": [100, 100], "tracks": tracks},
                "passage": {"events": [{"event_id": "MUST_NOT_READ"}]},
            },
        })
    (session / "samples.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )

    result = metadata_inspect(
        session,
        mode="blind",
        start_seconds=0.3,
        end_seconds=1.2,
        timeline_bin_seconds=0.2,
    )
    serialized = json.dumps(result, sort_keys=True)

    assert result["samples_path"].endswith("samples.jsonl")
    assert result["plan"]["timeline"]
    assert any(
        window.get("proximity", {}).get("geometry") == "near_both"
        for window in result["plan"].get("windows", [])
    )
    assert result["raw_samples"]
    assert result["raw_samples"][0]["cameras"]["A"]["tracks"][0]["bbox"]
    assert "MUST_NOT_READ" not in serialized
