from __future__ import annotations

import json
import gzip
import hashlib
from datetime import datetime
from pathlib import Path
import shutil
import time

import cv2
import numpy as np
import pytest

from pipeline.passage.review.package import (
    clean_packages,
    inspect_images,
    inspect_source_frames, inspect_source_windows,
    map_refinement_time,
    map_review_decisions,
    map_saved_session,
    map_video_time,
    package_inventory,
    prepare_review_video,
    refine_review_video,
    review_item,
    retire_package,
    stage_agent_workspace,
)


pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is required")


def _write_video(path: Path, *, fps: float = 10.0, frames: int = 20, offset: int = 0) -> None:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (96, 54),
    )
    assert writer.isOpened()
    try:
        for index in range(frames):
            frame = np.zeros((54, 96, 3), dtype=np.uint8)
            frame[:, :, 0] = (offset + index * 7) % 255
            cv2.rectangle(frame, (10 + index % 20, 12), (25 + index % 20, 38), (0, 220, 0), -1)
            writer.write(frame)
    finally:
        writer.release()


def _write_timing(path: Path, *, frames: int = 20, fps: float = 10.0) -> None:
    rows = []
    for index in range(frames):
        rows.append(
            {
                "sample_index": index,
                "video_index": index,
                "encoded_at_seconds": round(index / fps, 6),
                "pair_source_offset_ms": round(index * 125.0, 3),
                "pair_skew_ms": 5.0 + index / 10.0,
            }
        )
    path.write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    ("outside_repeat", "marked", "claimed", "expected_rate", "expected_audit_eligible"),
    [
        (1, True, True, True, True),
        (3, True, True, False, False),
        (1, False, True, True, False),
        (1, True, False, True, False),
    ],
)
def test_independent_audit_rate_uses_unique_source_frames_not_encoded_fps(
    tmp_path: Path, outside_repeat: int, marked: bool, claimed: bool,
    expected_rate: bool, expected_audit_eligible: bool,
) -> None:
    session = tmp_path / "audit"
    session.mkdir()
    for name in ("camera_a.mp4", "camera_b.mp4"):
        _write_video(session / name, fps=15.0, frames=40)
    rows = []
    for index in range(40):
        outside_frame = index // outside_repeat
        rows.append({
            "sample_index": index,
            "video_index": index,
            "encoded_at_seconds": round(index / 15, 6),
            "pair_source_offset_ms": round(index * 1000 / 15, 3),
            "pair_skew_ms": 0,
            "recorded_monotonic_offset_ms": round(index * 1000 / 15, 3),
            "cameras": {
                "A": {"source_offset_ms": round(index * 1000 / 15, 3), "frame_key": f"a:{index}"},
                "B": {"source_offset_ms": round(outside_frame * outside_repeat * 1000 / 15, 3),
                      "frame_key": f"b:{outside_frame}"},
            },
        })
    (session / "timing.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    (session / "manifest.json").write_text(json.dumps({"metadata": {"validation_audit": claimed}}))
    if marked:
        (session / "validation_audit.marker").touch()
    package = prepare_review_video(session, tmp_path / "review", full_source=True, encoder="libx264")
    item = review_item(tmp_path / "review")
    assert item["source_fps"] == {"inside": 15.0, "outside": 15.0}
    assert item["aggregate_rate_eligible"] is expected_rate
    assert item["independent_audit_eligible"] is expected_audit_eligible
    assert item["source_rate_basis"] == "distinct_frame_keys_per_pair_source_elapsed_time"
    assert item["measured_source_fps"]["inside"] == pytest.approx(15, abs=0.01)
    if outside_repeat == 3:
        assert item["measured_source_fps"]["outside"] < 6
        assert package["timing"]["source_cadence"]["cameras"]["B"]["repeated_samples"] > 0


def test_audit_without_camera_timestamps_cannot_pass_high_rate_gate(tmp_path: Path) -> None:
    session = tmp_path / "audit"
    session.mkdir()
    for name in ("camera_a.mp4", "camera_b.mp4"):
        _write_video(session / name, fps=15.0, frames=20)
    _write_timing(session / "timing.jsonl", fps=15.0)
    (session / "manifest.json").write_text(json.dumps({"metadata": {"validation_audit": True}}))
    (session / "validation_audit.marker").touch()
    prepare_review_video(session, tmp_path / "review", full_source=True, encoder="libx264")
    item = review_item(tmp_path / "review")
    assert item["source_fps"] == {"inside": 15.0, "outside": 15.0}
    assert item["minimum_measured_source_fps"] is None
    assert item["aggregate_rate_eligible"] is False
    assert item["independent_audit_eligible"] is False


def test_audit_with_high_mean_rate_but_long_source_gap_is_ineligible(tmp_path: Path) -> None:
    session = tmp_path / "audit-gap"
    session.mkdir()
    for name in ("camera_a.mp4", "camera_b.mp4"):
        _write_video(session / name, fps=15.0, frames=120)
    rows = []
    for index in range(120):
        outside = 19 if 20 <= index < 40 else index
        rows.append({
            "sample_index": index, "video_index": index,
            "encoded_at_seconds": index / 15,
            "recorded_monotonic_offset_ms": index * 1000 / 15,
            "cameras": {
                "A": {"source_offset_ms": index * 1000 / 15, "frame_key": f"a:{index}"},
                "B": {"source_offset_ms": outside * 1000 / 15, "frame_key": f"b:{outside}"},
            },
        })
    (session / "timing.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (session / "manifest.json").write_text(json.dumps({"metadata": {"validation_audit": True}}))
    (session / "validation_audit.marker").touch()
    prepare_review_video(session, tmp_path / "review", full_source=True, encoder="libx264")
    item = review_item(tmp_path / "review")
    assert item["minimum_measured_source_fps"] > 10
    assert item["source_cadence"]["cameras"]["B"]["max_source_gap_ms"] > 1000
    assert item["source_gap_eligible"] is False
    assert item["aggregate_rate_eligible"] is False
    assert item["independent_audit_eligible"] is False


@pytest.mark.parametrize("timing_filename", ["timing.jsonl", "capture-times.jsonl"])
def test_prepare_review_video_preserves_motion_and_source_binding(tmp_path: Path, timing_filename: str) -> None:
    session = tmp_path / "20261002_010203_abcd1234"
    session.mkdir()
    _write_video(session / "camera_a.mp4")
    _write_video(session / "camera_b.mp4", offset=40)
    _write_timing(session / timing_filename)
    if timing_filename != "timing.jsonl":
        (session / "manifest.json").write_text(json.dumps({"timing": {"index_file": timing_filename}}))
    output = tmp_path / "package"

    package = prepare_review_video(
        session,
        output,
        crf=24,
        preset="veryfast",
        slowdown=4.0,
        selection_integrity="candidate_blind_navigation",
    )

    assert package["kind"] == "passage_video_native_review_package"
    assert package["session_id"] == session.name
    assert package["selection_integrity"] == "candidate_blind_navigation"
    assert package["review_contract"]["candidate_output_included"] is False
    assert package["timing"]["mode"] == "paired_media_time"
    assert package["timing"]["player_seconds_are_truth_seconds"] is False
    assert package["timing"]["slowdown_factor"] == 4
    assert package["timing"]["source_timing_index_present"] is True
    assert package["timing"]["max_pair_skew_ms"] > 0.0
    assert package["video"]["layout"] == "left=outside,right=inside"
    video = output / package["video"]["path"]
    assert video.is_file()
    cap = cv2.VideoCapture(str(video))
    try:
        assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 192
        assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 54
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 20
        assert float(cap.get(cv2.CAP_PROP_FPS)) == pytest.approx(2.5, abs=0.1)
    finally:
        cap.release()
    assert (output / "package.json").is_file()
    assert (output / package["timing"]["source_clock"]).is_file()


def test_prepare_encodes_only_the_planners_resolved_windows(tmp_path: Path) -> None:
    from pipeline.recording.writer import REVIEW_SUMMARY_VERSION
    session = tmp_path / "session"
    session.mkdir()
    for name in ("camera_a.mp4", "camera_b.mp4"):
        _write_video(session / name, fps=10, frames=100)
    (session / "manifest.json").write_text(json.dumps({
        "review_summary": {"version": REVIEW_SUMMARY_VERSION,
            "cameras": {slot: {"bottom_contact_intervals": []} for slot in ("A", "B")},
            "passage_neighborhoods": [{"first_sample_index": 0, "last_sample_index": 19},
                                      {"first_sample_index": 60, "last_sample_index": 89}]},
    }))
    output = tmp_path / "package"
    package = prepare_review_video(session, output, encoder="libx264",
                                   review_windows=[{"start_seconds": 6, "end_seconds": 9}])
    assert len(package["clips"]) == 1
    assert package["clips"][0]["source_start_frame"] == 60
    assert package["clips"][0]["source_end_frame"] == 89
    assert package["clips"][0]["frame_count"] == 30
    with pytest.raises(ValueError, match="no paired doorway"):
        prepare_review_video(session, output, review_windows=[])


def test_prepare_rejects_source_timing_frame_count_mismatch(tmp_path: Path) -> None:
    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "camera_a.mp4", frames=20)
    _write_video(session / "camera_b.mp4", frames=20, offset=20)
    _write_timing(session / "timing.jsonl", frames=19)

    with pytest.raises(ValueError, match="frame count does not match the source timing index"):
        prepare_review_video(session, tmp_path / "package")


def test_map_video_time_preserves_paired_media_seconds(tmp_path: Path) -> None:
    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=10.0, frames=20)
    _write_video(session / "camera_b.mp4", fps=10.0, frames=20, offset=20)
    _write_timing(session / "timing.jsonl", frames=20, fps=10.0)
    output = tmp_path / "package"
    prepare_review_video(session, output)

    mapped = map_video_time(output, 0.6)

    assert mapped["video_seconds"] == pytest.approx(0.6)
    assert mapped["session_seconds"] == pytest.approx(0.15, abs=1e-6)
    assert mapped["timing_quality"] == "paired_media_time"
    assert mapped["source_timing_index_present"] is True


def test_refine_review_video_slows_short_window_for_dense_static_sampling(tmp_path: Path) -> None:
    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=10.0, frames=40)
    _write_video(session / "camera_b.mp4", fps=10.0, frames=40, offset=20)
    _write_timing(session / "timing.jsonl", frames=40, fps=10.0)
    package_dir = tmp_path / "package"
    package = prepare_review_video(session, package_dir)

    refinement = refine_review_video(
        package_dir,
        media=package["video"]["path"],
        start_seconds=4.0,
        end_seconds=8.0,
        inspection_fps=8.0,
    )

    path = Path(refinement["path"])
    assert path.is_file()
    assert refinement["slowdown_factor"] == 2.0
    assert 7.0 <= refinement["refined_duration_seconds"] <= 8.5
    mapped = map_refinement_time(path, 4.0)
    assert mapped["overview_video_seconds"] == pytest.approx(6.0, abs=1e-6)
    assert mapped["session_seconds"] == pytest.approx(1.5, abs=1e-6)


def test_refine_keeps_long_requested_footage(tmp_path: Path) -> None:
    session = tmp_path / "source"
    session.mkdir()
    for name in ("camera_a.mp4", "camera_b.mp4"):
        _write_video(session / name, fps=2, frames=80)
    directory = tmp_path / "review"
    package = prepare_review_video(session, directory)
    refined = refine_review_video(directory, media=package["video"]["path"], start_seconds=0, end_seconds=160, inspection_fps=8)
    assert refined["refined_duration_seconds"] == pytest.approx(320)
    assert map_refinement_time(Path(refined["path"]), 200)["session_seconds"] == pytest.approx(25)


def test_zoom_and_repeated_refinement_keep_source_clock_and_context(tmp_path: Path) -> None:
    session = tmp_path / "source"
    session.mkdir()
    for name in ("camera_a.mp4", "camera_b.mp4"):
        _write_video(session / name, fps=10, frames=40)
    _write_timing(session / "timing.jsonl", frames=40, fps=10)
    directory = tmp_path / "review"
    package = prepare_review_video(session, directory)
    first = refine_review_video(directory, media=package["video"]["path"],
                                start_seconds=4, end_seconds=12, inspection_fps=8)
    zoom = refine_review_video(directory, media=Path(first["path"]).relative_to(directory).as_posix(),
                               start_seconds=4, end_seconds=8, inspection_fps=4, crop=(0, 0, .5, 1))
    assert zoom["overview_start_seconds"] == pytest.approx(6)
    assert zoom["overview_end_seconds"] == pytest.approx(8)
    assert map_refinement_time(Path(zoom["path"]), 1)["session_seconds"] == pytest.approx(1.75)
    capture = cv2.VideoCapture(zoom["path"])
    ok, frame = capture.read()
    capture.release()
    assert ok
    assert frame.shape[1] == package["video"]["width"]
    assert frame.shape[0] > package["video"]["height"]  # The original view/clock stays above zoom.
    cropped_media = Path(zoom["path"]).relative_to(directory).as_posix()
    result = map_review_decisions(directory, {"media": cropped_media, "decisions": [
        {"truth": "entry", "start_frame": 15, "end_frame": 19}]})
    assert result["decisions"][0]["start_seconds"] == pytest.approx(1.5)
    assert result["decisions"][0]["end_seconds"] == pytest.approx(2)
    metadata = Path(zoom["path"]).with_suffix(".json")
    altered = json.loads(metadata.read_text())
    altered["crop"] = [.5, 0, .5, 1]
    metadata.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="binding changed"):
        map_refinement_time(Path(zoom["path"]), 1)


def test_clean_packages_only_removes_marked_disposable_packages(tmp_path: Path) -> None:
    root = tmp_path / "video_reviews"
    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "camera_a.mp4")
    _write_video(session / "camera_b.mp4", offset=20)
    package_dir = root / "old"
    prepare_review_video(session, package_dir)
    package_path = package_dir / "package.json"
    package = json.loads(package_path.read_text(encoding="utf-8"))
    package["created_unix"] = time.time() - 72 * 3600
    package["last_used_unix"] = time.time() - 72 * 3600
    package_path.write_text(json.dumps(package), encoding="utf-8")
    unrelated = root / "keep-me"
    unrelated.mkdir(parents=True)
    (unrelated / "notes.txt").write_text("not a package", encoding="utf-8")

    dry = clean_packages(root, max_age_hours=48.0, dry_run=True)
    assert dry["removed_count"] == 1
    assert package_dir.is_dir()

    result = clean_packages(root, max_age_hours=48.0)

    assert result["removed_count"] == 1
    assert not package_dir.exists()
    assert unrelated.is_dir()
    assert package_inventory(root)["package_count"] == 0


def test_retire_package_removes_only_matching_marked_session(tmp_path: Path) -> None:
    root = tmp_path / "video_reviews"
    session = tmp_path / "session-a"
    session.mkdir()
    _write_video(session / "camera_a.mp4")
    _write_video(session / "camera_b.mp4", offset=20)
    package_dir = root / session.name
    prepare_review_video(session, package_dir)
    unrelated = root / "keep-me"
    unrelated.mkdir(parents=True)
    (unrelated / "notes.txt").write_text("not a package", encoding="utf-8")

    dry = retire_package(root, session.name, dry_run=True)
    assert dry["removed"] is True
    assert package_dir.is_dir()

    result = retire_package(root, session.name)

    assert result["removed"] is True
    assert result["removed_bytes"] > 0
    assert not package_dir.exists()
    assert unrelated.is_dir()


def test_stage_agent_workspace_exposes_only_video(tmp_path: Path) -> None:
    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "camera_a.mp4")
    _write_video(session / "camera_b.mp4", offset=20)
    package_dir = tmp_path / "package"
    package = prepare_review_video(session, package_dir)
    workspace = tmp_path / "agent-workspace"

    result = stage_agent_workspace(package_dir, workspace)

    assert result["visible_files"] == [package["video"]["path"]]
    assert result["disposable_workspace"] is True
    assert sorted(path.name for path in workspace.iterdir()) == result["visible_files"]
    assert (package_dir / "package.json").is_file()
    assert sorted(path.name for path in package_dir.iterdir()) == ["package.json", package["video"]["path"], "source-clock.json"]


@pytest.mark.parametrize("fps", [10, 15])
def test_trimmed_review_maps_labels_without_covering_omitted_gaps(tmp_path: Path, fps: int) -> None:
    from pipeline.recording.writer import RecordingReviewSummary
    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=fps, frames=16 * fps)
    _write_video(session / "camera_b.mp4", fps=fps, frames=16 * fps, offset=40)
    _write_timing(session / "timing.jsonl", frames=16 * fps, fps=fps)
    summary = RecordingReviewSummary(fps)
    for index in range(16 * fps):
        summary.observe(index, {}, at_seconds=index / fps)
    person = {"frame_size": [100, 100], "tracks": [{"track_id": 1, "bbox": [0, 0, 90, 100]}]}
    summary.observe(3 * fps, {"A": person, "B": person}, at_seconds=3)
    summary.observe(14 * fps, {"A": person, "B": person}, at_seconds=14)
    (session / "manifest.json").write_text(json.dumps({"review_summary": summary.payload()}))
    output = tmp_path / "package"
    package = prepare_review_video(session, output)
    duration = 4 * (8 + 1 / fps)
    seam = 4 * (4 + 1 / fps)
    assert len(package["clips"]) == 1
    assert sum(clip["frame_count"] for clip in package["clips"]) == 8 * fps + 1
    assert package["timing"]["review_duration_seconds"] == pytest.approx(duration, abs=.01)
    assert map_video_time(output, seam)["session_seconds"] == pytest.approx(12)
    refinement = refine_review_video(output, media=package["video"]["path"], start_seconds=0, end_seconds=duration)
    refined_media = Path(refinement["path"]).relative_to(output).as_posix()
    mapped = map_review_decisions(output, {"media": refined_media, "decisions": [
        {"truth": "no_crossing", "start_seconds": 0, "end_seconds": duration},
    ]})
    assert len(mapped["decisions"]) == 2
    assert (mapped["decisions"][0]["start_seconds"], mapped["decisions"][0]["end_seconds"]) == pytest.approx((1, 5 + 1 / fps))
    assert (mapped["decisions"][1]["start_seconds"], mapped["decisions"][1]["end_seconds"]) == pytest.approx((12, 16))
    whole = map_review_decisions(output, {"media": refined_media, "decisions": [
        {"truth": "no_crossing", "whole_clip": True},
    ]})
    np.testing.assert_allclose([(row["start_seconds"], row["end_seconds"]) for row in whole["decisions"]],
        [(row["start_seconds"], row["end_seconds"]) for row in mapped["decisions"]])
    with pytest.raises(ValueError, match="omitted gap"):
        map_review_decisions(output, [{"media": refined_media, "truth": "entry", "start_seconds": seam - .4, "end_seconds": seam + .4}])
    refinement = refine_review_video(output, media=package["video"]["path"], start_seconds=seam, end_seconds=seam + 4)
    assert refinement["inspection_fps"] == 4
    assert refinement["refined_duration_seconds"] == pytest.approx(4)
    assert map_refinement_time(Path(refinement["path"]), 2)["session_seconds"] == pytest.approx(12.5)
    assert len(refinement["source_clips"]) == 1
    preceding = refine_review_video(output, media=package["clips"][0]["path"], start_seconds=seam - 4, end_seconds=seam + 4, inspection_fps=8)
    assert len(preceding["source_clips"]) == 1
    assert preceding["refined_duration_seconds"] == pytest.approx(16)
    assert map_refinement_time(Path(preceding["path"]), 10)["session_seconds"] == pytest.approx(12.25)
    joined = refine_review_video(output)
    assert len(joined["source_clips"]) == len(package["clips"])
    first = refine_review_video(output, start_seconds=0, end_seconds=seam)
    second = refine_review_video(output, start_seconds=seam, end_seconds=duration)
    all_media = [Path(item["path"]).relative_to(output).as_posix() for item in (first, second)]
    grouped = map_saved_session(output, {"reviewed_media": [package["video"]["path"]], "decisions": [
        {"media": all_media, "truth": "no_crossing", "whole_clip": True},
    ]})
    np.testing.assert_allclose([(row["start_seconds"], row["end_seconds"]) for row in grouped["decisions"]],
        [(1, 5 + 1 / fps), (12, 16)])
    with pytest.raises(ValueError, match="omitted gap"):
        map_review_decisions(output, {"media": Path(joined["path"]).relative_to(output).as_posix(), "decisions": [
            {"truth": "entry", "start_seconds": seam - .4, "end_seconds": seam + .4},
        ]})
    with pytest.raises(ValueError, match="acknowledge every"):
        map_saved_session(output, {"reviewed_media": [], "media": package["video"]["path"], "decisions": [{"truth": "no_crossing", "whole_clip": True}]})
    saved = map_saved_session(output, {"media": package["video"]["path"], "reviewed_media": [c["path"] for c in package["clips"]],
                                      "decisions": [{"truth": "no_crossing", "start_seconds": 0, "end_seconds": 1}], "replace": True})
    assert saved["replace"] is True
    full = prepare_review_video(session, output, full_source=True)
    assert len(full["clips"]) == 1
    assert full["clips"][0]["frame_count"] == 16 * fps
    assert sorted(path.name for path in output.glob("review-*.mp4")) == [full["clips"][0]["path"]]
    assert not list((output / "refinements").glob("refine-*"))


@pytest.mark.parametrize("density", [1, 4, 8])
def test_long_clips_map_local_and_refined_times_without_reviewer_math(tmp_path: Path, density: int) -> None:
    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=2, frames=260)
    _write_video(session / "camera_b.mp4", fps=2, frames=260, offset=20)
    directory = tmp_path / "package"
    package = prepare_review_video(session, directory, inspection_fps=density, encoder="libx264")
    clips = package["clips"]
    assert len(clips) == 1
    assert clips[0]["duration_seconds"] == pytest.approx(130 * density)
    assert sum(row["frame_count"] for row in clips) == 260
    clip = clips[-1]
    payload = {"media": clip["path"], "decisions": [{"truth": "entry", "start_seconds": 0, "end_seconds": 4,
        "count": 2, "details": {"track_fragments": [{"camera": "outside", "track_id": 3, "at_seconds": 2}], "scenario": "back to back"}}]}
    mapped = map_review_decisions(directory, payload)["decisions"][0]
    assert mapped["start_seconds"] == pytest.approx(clip["overview_start_seconds"] / density)
    assert mapped["details"]["track_fragments"][0]["at_seconds"] == pytest.approx((clip["overview_start_seconds"] + 2) / density)
    refinement = refine_review_video(directory, media=clip["path"], start_seconds=0, end_seconds=4, inspection_fps=8)
    refined_media = str(Path(refinement["path"]).relative_to(directory)).replace("\\", "/")
    refined = map_review_decisions(directory, {"media": refined_media, "decisions": [{"truth": "entry", "start_seconds": 0, "end_seconds": 8 / density}]})
    assert refined["decisions"][0]["end_seconds"] == pytest.approx((clip["overview_start_seconds"] + 1) / density)
    with pytest.raises(ValueError, match="specify media"):
        map_review_decisions(directory, [{"truth": "entry", "start_seconds": 0, "end_seconds": 1}])
    original = (directory / "package.json").read_text()
    changed = json.loads(original)
    changed["timing"]["slowdown_factor"] = 8 if density != 8 else 4
    (directory / "package.json").write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="binding changed"):
        map_review_decisions(directory, payload)
    (directory / "package.json").write_text(original)
    (directory / clip["path"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="media bytes changed"):
        map_review_decisions(directory, payload)


def _write_clock_session(session: Path) -> None:
    from pipeline.recording.writer import REVIEW_SUMMARY_VERSION
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=15, frames=30)
    _write_video(session / "camera_b.mp4", fps=15, frames=30, offset=40)
    _write_timing(session / "timing.jsonl", fps=15, frames=30)
    anchor = int(datetime.fromisoformat("2026-09-23T02:00:00+00:00").timestamp()) * 1_000_000_000
    (session / "manifest.json").write_text(json.dumps({
        "timing": {"anchor": {"wall_unix_ns": anchor}},
        "review_summary": {"version": REVIEW_SUMMARY_VERSION},
    }))
    rows = []
    for index in range(30):
        def camera(track_id: int) -> dict:
            return {"frame_size": [96, 54], "engine_run_id": "run-1", "tracks": [{
                "track_id": track_id, "bbox": [10, 12, 25, 54], "confidence": .9,
                "identity_label": "must stay private", "pose_keypoints": [[10, 12, .9]],
            }]}
        rows.append({"sample_index": index, "tracks": {
            "A": camera(1 if index < 10 else 4),
            "B": camera(18) if index >= 15 else {"frame_size": [96, 54], "tracks": []},
        }})
    (session / "samples.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.mark.parametrize("density", [1, 4, 8])
def test_printed_absolute_clock_and_tracks_survive_slowdown_and_refinement(tmp_path: Path, density: int) -> None:
    session = tmp_path / "source"
    _write_clock_session(session)
    directory = tmp_path / "package"
    package = prepare_review_video(session, directory, inspection_fps=density, encoder="libx264")
    clock = json.loads((directory / "source-clock.json").read_text())
    assert clock[14] == {"frame": 14, "recorded_at": "2026-09-23T09:00:01.750+07:00"}
    assert [(item["ref"], item["camera"], item["track_id"]) for item in package["track_fragments"]] == [
        ("T1", "inside", 1), ("T2", "inside", 4), ("T3", "outside", 18)]
    with gzip.open(directory / "tracks.jsonl.gz", "rt") as stream:
        assert "must stay private" not in stream.read()
    decision = {"truth": "exit", "start_at": clock[14]["recorded_at"], "end_at": clock[18]["recorded_at"],
                "tracks": [{"ref": "T2", "start_frame": 12, "end_frame": 23},
                           {"ref": "T3", "start_frame": 15, "end_frame": 23}]}
    def mapped(media: str, row: dict = decision) -> dict:
        return map_review_decisions(directory, {"media": media, "decisions": [row]})["decisions"][0]
    event = mapped(package["video"]["path"])
    assert (event["start_seconds"], event["end_seconds"]) == pytest.approx((14 / 15, 19 / 15))
    assert event["details"]["review_timing"] == {
        "input_clock": "recorded_timestamps", "media": package["video"]["path"],
        "source_start_frame": 14, "source_end_frame": 18,
        "recorded_start_at": clock[14]["recorded_at"], "recorded_end_at": clock[18]["recorded_at"],
    }
    assert event["details"]["track_membership"] == "same_person"
    assert [item["track_id"] for item in event["details"]["track_fragments"]] == [4, 18]
    refinement = refine_review_video(directory, media=package["video"]["path"],
                                    start_seconds=.8 * density, end_seconds=1.6 * density, inspection_fps=8)
    media = Path(refinement["path"]).relative_to(directory).as_posix()
    refined = mapped(media)
    assert (refined["start_seconds"], refined["end_seconds"]) == pytest.approx((14 / 15, 19 / 15))
    assert refined["details"]["track_fragments"][0]["start_frame"] == 12
    assert refined["details"]["track_fragments"][0]["end_frame"] == 23
    point = mapped(media, {"truth": "entry", "start_at": clock[18]["recorded_at"], "end_at": clock[18]["recorded_at"]})
    assert (point["start_seconds"], point["end_seconds"]) == pytest.approx((18 / 15, 19 / 15))
    bounded = mapped(media, {**decision, "tracks": [{"ref": "T2", "start_frame": 14, "end_frame": 18}]})
    assert bounded["details"]["track_fragments"][0]["start_frame"] == 14
    assert bounded["details"]["track_fragments"][0]["end_frame"] == 18
    rounded = mapped(media, {**decision, "end_at": "2026-09-23T09:00:02.251+07:00"})
    assert rounded["details"]["review_timing"]["source_end_frame"] == 18
    assert rounded["details"]["review_timing"]["recorded_end_at"] == clock[18]["recorded_at"]
    midpoint = "2026-09-23T09:00:02.187500+07:00"
    point = mapped(media, {"truth": "entry", "start_at": midpoint, "end_at": midpoint})
    assert point["details"]["review_timing"]["source_start_frame"] == 17
    assert point["details"]["review_timing"]["source_end_frame"] == 17
    assert [(row["ref"], row["camera"]) for row in package["clips"][0]["doorway_contacts"]] == [
        ("T1", "inside"), ("T2", "inside"), ("T3", "outside"),
    ]
    with pytest.raises(ValueError, match="outside the reviewed video"):
        mapped(media, {**decision, "start_at": clock[0]["recorded_at"]})
    with pytest.raises(ValueError, match="outside the specified reviewed media"):
        mapped(media, {**decision, "tracks": [{"ref": "T1", "start_frame": 0, "end_frame": 9}]})
    metadata = Path(refinement["path"]).with_suffix(".json")
    original = metadata.read_text()
    altered = json.loads(original)
    altered["overview_start_seconds"] += 1
    metadata.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="timing binding changed"):
        mapped(media)
    with pytest.raises(ValueError, match="timing binding changed"):
        map_refinement_time(Path(refinement["path"]), 1)
    metadata.write_text(original)
    clock[14]["recorded_at"] = "2026-09-23T09:00:01.999+07:00"
    (directory / "source-clock.json").write_text(json.dumps(clock))
    with pytest.raises(ValueError, match="source clock changed"):
        mapped(media)


def test_source_frames_remain_usable_without_inventing_a_wall_clock(tmp_path: Path) -> None:
    session = tmp_path / "20260923_090000_filename_is_not_a_clock"
    session.mkdir()
    _write_video(session / "camera_a.mp4")
    _write_video(session / "camera_b.mp4")
    directory = tmp_path / "package"
    package = prepare_review_video(session, directory)
    clock = json.loads((directory / "source-clock.json").read_text())
    assert all(item["recorded_at"] is None for item in clock)
    mapped = map_review_decisions(directory, {"media": package["video"]["path"], "decisions": [
        {"truth": "exit", "start_frame": 12, "end_frame": 12},
    ]})["decisions"][0]
    assert (mapped["start_seconds"], mapped["end_seconds"]) == pytest.approx((1.2, 1.3))
    assert mapped["details"]["review_timing"]["recorded_start_at"] is None


def test_identity_segments_survive_id_reuse_and_durable_promotion(tmp_path: Path) -> None:
    from pipeline.passage.review.recordings import (
        init_review_state,
        apply_review_decisions,
        promote_passage_review,
    )
    session = tmp_path / "source"
    _write_clock_session(session)
    directory = tmp_path / "package"
    package = prepare_review_video(session, directory, encoder="libx264")
    payload = {"media": package["video"]["path"], "decisions": [
        {"truth": "exit", "start_frame": 14, "end_frame": 18, "tracks": [
            {"ref": "T2", "start_frame": 10, "end_frame": 16},
            {"ref": "T3", "start_frame": 15, "end_frame": 22},
            {"ref": "T2", "start_frame": 24, "end_frame": 27},
        ]},
        {"truth": "exit", "start_frame": 20, "end_frame": 22, "tracks": [
            {"ref": "T2", "start_frame": 17, "end_frame": 23},
        ]},
    ]}
    mapped = map_saved_session(directory, payload)
    first, second = mapped["decisions"]
    assert [(track["ref"], track["start_frame"], track["end_frame"])
            for track in first["details"]["track_fragments"]] == [
        ("T2", 10, 16), ("T3", 15, 22), ("T2", 24, 27),
    ]
    assert [(track["ref"], track["start_frame"], track["end_frame"])
            for track in second["details"]["track_fragments"]] == [("T2", 17, 23)]
    assert (first["start_seconds"], first["end_seconds"]) == pytest.approx((14 / 15, 19 / 15))
    assert (second["start_seconds"], second["end_seconds"]) == pytest.approx((20 / 15, 23 / 15))
    state = init_review_state(session, review_root=tmp_path / "durable")
    review = Path(state["review_path"])
    apply_review_decisions(review, decisions=mapped["decisions"])
    truth = promote_passage_review(review, tmp_path / "truth.json")
    assert [event["details"] for event in truth["events"]] == [first["details"], second["details"]]
    for invalid in ["T2", {"ref": "T2"}, {"ref": "T2", "start_frame": 10}]:
        with pytest.raises(ValueError, match="each track needs"):
            map_saved_session(directory, {"media": payload["media"], "decisions": [
                {"truth": "exit", "start_frame": 14, "end_frame": 18, "tracks": [invalid]},
            ]})
    with pytest.raises(ValueError, match=r"decision 2, track T2:.*submitted 5\.\.25, visible 10\.\.29"):
        map_saved_session(directory, {"media": payload["media"], "decisions": [
            payload["decisions"][0],
            {"truth": "exit", "start_frame": 20, "end_frame": 22,
             "tracks": [{"ref": "T2", "start_frame": 5, "end_frame": 25}]},
        ]})
    unlinked = map_saved_session(directory, {"media": payload["media"], "decisions": [
        {"truth": "exit", "start_frame": 14, "end_frame": 18, "tracks": []},
    ]})["decisions"][0]
    assert "track_membership" not in unlinked["details"]
    assert unlinked["details"]["review_timing"]["source_start_frame"] == 14


def test_track_references_survive_missing_detections_but_not_tracker_restarts() -> None:
    from pipeline.passage.review.package import _track_fragments
    def row(index: int, run: str, present: bool) -> dict:
        return {"sample_index": index, "tracks": {"A": {"engine_run_id": run, "tracks": [{"track_id": 1}] if present else []}}}
    observations = [row(0, "one", True), row(1, "one", False), row(2, "one", True), row(3, "two", True)]
    clock = [{"frame": index, "recorded_at": None} for index in range(4)]
    fragments = _track_fragments(observations, clock)
    assert [(item["ref"], item["start_frame"], item["end_frame"]) for item in fragments] == [("T1", 0, 2), ("T2", 3, 3)]


def test_absolute_clock_and_track_membership_survive_durable_truth_promotion(tmp_path: Path) -> None:
    from pipeline.passage.review.recordings import (
        init_review_state,
        apply_review_decisions,
        promote_passage_review,
    )
    session = tmp_path / "source"
    _write_clock_session(session)
    directory = tmp_path / "package"
    package = prepare_review_video(session, directory, encoder="libx264")
    decision = {"truth": "exit", "start_at": "2026-09-23T09:00:01.750+07:00",
                "end_at": "2026-09-23T09:00:02.250+07:00",
                "tracks": [{"ref": "T2", "start_frame": 10, "end_frame": 29},
                           {"ref": "T3", "start_frame": 15, "end_frame": 29}]}
    mapped = map_review_decisions(directory, {"media": package["video"]["path"], "decisions": [decision]})
    state = init_review_state(session, review_root=tmp_path / "durable")
    review = Path(state["review_path"])
    apply_review_decisions(review, decisions=mapped["decisions"])
    truth = promote_passage_review(review, tmp_path / "truth.json")
    assert truth["events"][0]["details"] == mapped["decisions"][0]["details"]
    assert "track_membership" not in json.loads((session / "samples.jsonl").read_text().splitlines()[14])


def test_absolute_clock_maps_every_trimmed_clip_boundary(tmp_path: Path) -> None:
    from pipeline.recording.writer import REVIEW_SUMMARY_VERSION
    session = tmp_path / "source"
    session.mkdir()
    for name in ("camera_a.mp4", "camera_b.mp4"):
        _write_video(session / name, fps=15, frames=900)
    _write_timing(session / "timing.jsonl", fps=15, frames=900)
    (session / "manifest.json").write_text(json.dumps({
        "timing": {"anchor": {"wall_unix_ns": 1790128800000000000}},
        "review_summary": {"version": REVIEW_SUMMARY_VERSION,
            "cameras": {slot: {"bottom_contact_intervals": []} for slot in ("A", "B")},
            "passage_neighborhoods": [{"first_sample_index": 30, "last_sample_index": 169},
                                      {"first_sample_index": 210, "last_sample_index": 899}]},
    }))
    directory = tmp_path / "package"
    package = prepare_review_video(session, directory, inspection_fps=8, encoder="libx264")
    clock = json.loads((directory / "source-clock.json").read_text())
    cursor = 0
    for clip in package["clips"]:
        first, last = clock[cursor], clock[cursor + clip["frame_count"] - 1]
        mapped = map_review_decisions(directory, {"media": clip["path"], "decisions": [{
            "truth": "no_crossing", "start_at": first["recorded_at"], "end_at": last["recorded_at"],
        }]})["decisions"]
        assert mapped[0]["details"]["review_timing"]["source_start_frame"] == first["frame"]
        assert mapped[-1]["details"]["review_timing"]["source_end_frame"] == last["frame"]
        whole = map_review_decisions(directory, {"media": clip["path"], "decisions": [
            {"truth": "no_crossing", "whole_clip": True},
        ]})["decisions"]
        assert whole[0]["details"]["review_timing"]["source_start_frame"] == first["frame"]
        assert whole[-1]["details"]["review_timing"]["source_end_frame"] == last["frame"]
        assert whole[0]["details"]["review_timing"]["input_clock"] == "whole_clip"
        cursor += clip["frame_count"]
    assert cursor == len(clock) == 830
    with pytest.raises(ValueError, match="omitted footage"):
        map_review_decisions(directory, {"media": package["clips"][0]["path"], "decisions": [
            {"truth": "entry", "start_at": "2026-09-23T09:00:24.000+07:00", "end_at": "2026-09-23T09:00:24.000+07:00"},
        ]})
    for decision, error in [
        ({"truth": "entry", "whole_clip": True}, "crossings need"),
        ({"truth": "no_crossing", "whole_clip": True, "start_frame": 30, "end_frame": 31}, "omit other time fields"),
    ]:
        with pytest.raises(ValueError, match=error):
            map_review_decisions(directory, {"media": package["video"]["path"], "decisions": [decision]})


def test_detailed_crossing_can_end_at_last_source_frame(tmp_path: Path) -> None:
    session = tmp_path / "source"
    session.mkdir()
    for name in ("camera_a.mp4", "camera_b.mp4"):
        _write_video(session / name, fps=15, frames=79)
    _write_timing(session / "timing.jsonl", fps=15, frames=79)
    (session / "manifest.json").write_text(json.dumps({
        "timing": {"anchor": {"wall_unix_ns": 1790128800000000000}},
    }))
    directory = tmp_path / "package"
    package = prepare_review_video(session, directory, inspection_fps=4, encoder="libx264")
    payload = {"media": package["video"]["path"], "decisions": [{
        "truth": "entry", "start_frame": 60, "end_frame": 78,
        "details": {"scenario": "crossing at recording edge"},
    }]}
    decision = map_saved_session(directory, payload)["decisions"][0]
    assert decision["end_seconds"] == pytest.approx(79 / 15)
    assert decision["details"]["review_timing"]["source_end_frame"] == 78
    assert decision["details"]["scenario"] == "crossing at recording edge"


@pytest.mark.parametrize("source_fps", [2, 15])
def test_image_pages_preserve_source_clock_and_final_frame(tmp_path: Path, source_fps: int) -> None:
    session = tmp_path / "source"
    session.mkdir()
    for name in ("camera_a.mp4", "camera_b.mp4"):
        _write_video(session / name, fps=source_fps, frames=79)
    _write_timing(session / "timing.jsonl", fps=source_fps, frames=79)
    (session / "manifest.json").write_text(json.dumps({
        "timing": {"anchor": {"wall_unix_ns": 1790128800000000000}},
    }))
    directory = tmp_path / "package"
    package = prepare_review_video(session, directory, inspection_fps=4, encoder="libx264")
    task = review_item(directory)
    assert task["source_fps"] == {"inside": float(source_fps), "outside": float(source_fps)}
    assert task["minimum_source_fps"] == float(source_fps)
    assert task["aggregate_rate_eligible"] is (source_fps >= 10)
    offset, images = 0, []
    while True:
        page = inspect_images(directory, offset=offset, frames=12)
        assert page["media"] == package["video"]["path"]
        assert page["video"] == task["video"]
        assert page["label_hint"] == task["label_hint"]
        assert len(page["images"]) <= 12
        images.extend(page["images"])
        mapped = map_saved_session(directory, {"media": page["media"], "decisions": [{
            "truth": "no_crossing", **page["bounds"][0],
        }]})["decisions"][0]
        last_source_frame = mapped["details"]["review_timing"]["source_end_frame"]
        assert last_source_frame == int(Path(page["images"][-1]["image"]).stem.split("-")[-1])
        if page["next"] is None:
            break
        offset += len(page["images"])
    assert last_source_frame == 78
    assert len({row["image"] for row in images}) == len(images)
    assert all(Path(row["image"]).is_file() for row in images)
    if source_fps == 2:
        assert len(images) == 79  # More requested density cannot invent source frames.
    cached = Path(images[0]["image"])
    original_mtime = cached.stat().st_mtime_ns
    inspect_images(directory, frames=12)
    assert cached.stat().st_mtime_ns == original_mtime


def test_image_page_preserves_omitted_gap_and_zoom_context(tmp_path: Path) -> None:
    session = tmp_path / "source"
    session.mkdir()
    for name in ("camera_a.mp4", "camera_b.mp4"):
        _write_video(session / name, fps=10, frames=100)
    _write_timing(session / "timing.jsonl", fps=10, frames=100)
    (session / "manifest.json").write_text(json.dumps({
        "timing": {"anchor": {"wall_unix_ns": 1790128800000000000}},
    }))
    directory = tmp_path / "package"
    package = prepare_review_video(session, directory, encoder="libx264", review_windows=[
        {"start_seconds": 2, "end_seconds": 3}, {"start_seconds": 8, "end_seconds": 9},
    ])
    page = inspect_images(directory, frames=24, crop=[0, 0, .5, 1])
    assert page["next"] is None
    assert len(page["bounds"]) == 2
    spans = map_saved_session(directory, {"media": page["media"], "decisions": [
        {"truth": "no_crossing", **bounds} for bounds in page["bounds"]
    ]})["decisions"]
    assert page["bounds"][0]["start_frame"] == 20
    assert spans[0]["start_seconds"] == pytest.approx(2)
    assert spans[0]["end_seconds"] == pytest.approx(3)
    assert spans[1]["start_seconds"] == pytest.approx(8)
    image = cv2.imread(page["images"][0]["image"])
    assert image.shape[1] == package["video"]["width"]
    assert image.shape[0] > package["video"]["height"]
    band = package["video"]["height"] - 54
    assert float(image[band + 45, 5, 0]) == pytest.approx(20 * 7, abs=15)
    refined = refine_review_video(directory, media=page["media"], start_seconds=4, end_seconds=8, inspection_fps=8)
    refined_media = Path(refined["path"]).relative_to(directory).as_posix()
    detail = inspect_images(directory, media=refined_media, frames=24)
    assert detail["bounds"] == [{"start_frame": 80, "end_frame": 89}]
    mapped = map_saved_session(directory, {"media": refined_media, "decisions": [{
        "truth": "entry", "start_frame": 80, "end_frame": 85,
    }]})["decisions"][0]
    assert (mapped["start_seconds"], mapped["end_seconds"]) == pytest.approx((8, 8.6))


def test_exact_source_frames_preserve_order_pixels_and_omitted_gaps(tmp_path: Path) -> None:
    session = tmp_path / "source"
    session.mkdir()
    for name in ("camera_a.mp4", "camera_b.mp4"):
        _write_video(session / name, fps=10, frames=40)
    _write_timing(session / "timing.jsonl", fps=10, frames=40)
    (session / "manifest.json").write_text(json.dumps({
        "timing": {"anchor": {"wall_unix_ns": 1790128800000000000}},
    }))
    directory = tmp_path / "package"
    package = prepare_review_video(session, directory, encoder="libx264", review_windows=[
        {"start_seconds": .5, "end_seconds": 1.5}, {"start_seconds": 2, "end_seconds": 3},
    ])
    result = inspect_source_frames(directory, start_frame=21, end_frame=28)
    assert [f["source_frame"] for f in result["frames"]] == list(range(21, 29))
    assert [f["clip_frame"] for f in result["frames"]] == list(range(11, 19))
    assert [(p["start_frame"], p["end_frame"]) for p in result["pages"]] == [(21, 26), (27, 28)]
    capture = cv2.VideoCapture(str(directory / package["clips"][0]["path"]))
    try:
        for i in range(20):
            ok, pixels = capture.read()
            assert ok
            if 11 <= i <= 18:
                assert result["frames"][i-11]["pixel_sha256"] == hashlib.sha256(pixels.tobytes()).hexdigest()
    finally:
        capture.release()
    for page in result["pages"]:
        assert hashlib.sha256(Path(page["sheet"]).read_bytes()).hexdigest() == page["sha256"]
    assert inspect_source_frames(directory, start_frame=21, end_frame=28) == result
    windows = [(21, 28), (5, 9), (10, 14), (21, 28)]
    assert inspect_source_windows(directory, windows=windows) == [
        inspect_source_frames(directory, start_frame=a, end_frame=b) for a,b in windows
    ]
    with pytest.raises(ValueError, match="omitted frame"):
        inspect_source_windows(directory, windows=[(21, 28), (14, 20)])
    with pytest.raises(ValueError, match="omitted frame"):
        inspect_source_frames(directory, start_frame=14, end_frame=20)
    with pytest.raises(ValueError, match="outside retained media"):
        inspect_source_frames(directory, start_frame=0, end_frame=1)
    with pytest.raises(ValueError, match="1..24"):
        inspect_source_frames(directory, start_frame=5, end_frame=29)
    sheet = Path(result["pages"][0]["sheet"])
    sheet.write_bytes(b"changed")
    with pytest.raises(ValueError, match="cached exact-frame sheet changed"):
        inspect_source_frames(directory, start_frame=21, end_frame=28)
    clock = directory / package["timing"]["source_clock"]
    original_clock = clock.read_bytes()
    clock.write_bytes(b"[]")
    with pytest.raises(ValueError, match="source clock changed"):
        inspect_source_frames(directory, start_frame=21, end_frame=28)
    clock.write_bytes(original_clock)
    with (directory / package["clips"][0]["path"]).open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="media bytes changed"):
        inspect_source_frames(directory, start_frame=21, end_frame=28)


def test_image_page_can_write_contact_sheet_without_changing_frames(tmp_path: Path) -> None:
    session = tmp_path / "source"
    session.mkdir()
    for name in ("camera_a.mp4", "camera_b.mp4"):
        _write_video(session / name, fps=10, frames=40)
    _write_timing(session / "timing.jsonl", fps=10, frames=40)
    (session / "manifest.json").write_text(json.dumps({
        "timing": {"anchor": {"wall_unix_ns": 1790128800000000000}},
    }))
    directory = tmp_path / "package"
    prepare_review_video(session, directory, inspection_fps=4, encoder="libx264")
    page = inspect_images(directory, frames=7, sheet=True)
    assert len(page["images"]) == 7
    assert page["sheet"] is not None
    sheet = cv2.imread(page["sheet"])
    first = cv2.imread(page["images"][0]["image"])
    assert sheet.shape[1] == first.shape[1] * 4
    assert sheet.shape[0] == first.shape[0] * 2
    assert page["next"] is not None and page["next"].endswith(" --sheet")


def test_package_omits_model_payload_and_unavailable_tracks(tmp_path: Path) -> None:
    from pipeline.passage.review.package import _anonymous_observations, _track_fragments

    track = {"track_id": 7, "bbox": [1, 2, 3, 99], "decision_label": "TEST ONLY"}
    stream = {"tracks": [track], "frame_size": [100, 100]}
    rows = [{
        "sample_index": index, "A": camera, "B": {"recording_available": True},
        "tracks": {"A": stream, "B": stream, "passage": {"events": [{"crossing": "test"}]}},
    } for index, camera in enumerate((
        {"detector_signal": {"usable": False}}, {"recording_available": False},
    ))]
    (tmp_path / "samples.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    observations = _anonymous_observations(tmp_path, [0, 1], 15.0)
    assert len(observations) == 2
    for row in observations:
        assert set(row["tracks"]) == {"A", "B"}
        assert row["tracks"]["A"]["tracks"] == []
        assert row["tracks"]["A"]["evidence_unavailable"] is True
        assert row["tracks"]["B"]["tracks"] == [{"track_id": 7, "bbox": [1, 2, 3, 99]}]
    assert [fragment["camera"] for fragment in _track_fragments(observations, [])] == ["outside"]
