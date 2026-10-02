from __future__ import annotations

import json
from pathlib import Path
import shutil
import time

import cv2
import numpy as np
import pytest

from pipeline.validation.video_review_harness import clean_packages, map_refinement_time, map_review_decisions, map_video_time, package_inventory, prepare_review_video, refine_review_video, retire_package, stage_agent_workspace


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


def test_prepare_review_video_preserves_motion_and_source_binding(tmp_path: Path) -> None:
    session = tmp_path / "20261002_010203_abcd1234"
    session.mkdir()
    _write_video(session / "camera_a.mp4")
    _write_video(session / "camera_b.mp4", offset=40)
    _write_timing(session / "timing.jsonl")
    output = tmp_path / "package"

    package = prepare_review_video(
        session,
        output,
        crf=24,
        preset="veryfast",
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
    assert package["review_contract"]["label_timebase"] == (
        "specified media player seconds; save maps clips and refinements to source time"
    )
    assert package["agent_controls"]["inspection_fps_default"] == 4.0
    assert package["agent_controls"]["inspection_fps_min"] == 1.0
    assert package["agent_controls"]["inspection_fps_max"] == 8.0
    assert package["agent_controls"]["refinement_optional"] is True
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
    assert sorted(path.name for path in output.iterdir()) == ["package.json", package["video"]["path"]]


def test_prepare_reuses_matching_cached_package(tmp_path: Path) -> None:
    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "camera_a.mp4")
    _write_video(session / "camera_b.mp4", offset=20)
    output = tmp_path / "package"

    first = prepare_review_video(session, output)
    first_mtime = (output / first["video"]["path"]).stat().st_mtime_ns
    second = prepare_review_video(session, output)

    assert second["cache_reused"] is True
    assert second["last_used_unix"] >= first["last_used_unix"]
    assert (output / second["video"]["path"]).stat().st_mtime_ns == first_mtime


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


def test_refine_review_video_rejects_unbounded_slow_output(tmp_path: Path) -> None:
    (tmp_path / "package.json").write_text(json.dumps({
        "kind": "passage_video_native_review_package",
        "timing": {"slowdown_factor": 4},
        "video": {"duration_seconds": 100},
    }))
    with pytest.raises(ValueError, match="exceed 120 seconds"):
        refine_review_video(
            tmp_path,
            start_seconds=0.0,
            end_seconds=80.0,
            inspection_fps=8.0,
        )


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


def test_retire_package_is_idempotent_when_cache_is_already_gone(tmp_path: Path) -> None:
    result = retire_package(tmp_path / "video_reviews", "session-a")

    assert result["removed"] is False
    assert result["reason"] == "package_not_present"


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
    assert sorted(path.name for path in package_dir.iterdir()) == ["package.json", package["video"]["path"]]


def test_current_benchmark_materialization_uses_canonical_output_roots() -> None:
    manifest = json.loads(
        Path("pipeline/validation/ground_truth/passage_current_real_benchmark.json").read_text(
            encoding="utf-8-sig"
        )
    )

    for session in manifest["sessions"]:
        source_dir = session.get("source_dir")
        trace_dir = session.get("trace_dir")
        if source_dir:
            assert source_dir.startswith("output/passage/benchmark_sources/")
        if trace_dir:
            assert trace_dir.startswith(("output/passage/replays/", "output/passage/jetson_reviews/"))


@pytest.mark.parametrize("fps", [10, 15])
def test_trimmed_review_maps_labels_without_covering_omitted_gaps(tmp_path: Path, fps: int) -> None:
    from smartcampus.runtime.recording_sessions import RecordingReviewSummary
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
    assert package["video"]["frame_count"] == 8 * fps + 1
    assert package["video"]["duration_seconds"] == pytest.approx(duration, abs=.01)
    assert map_video_time(output, seam)["session_seconds"] == pytest.approx(12)
    mapped = map_review_decisions(output, {"media": package["video"]["path"], "decisions": [
        {"truth": "no_crossing", "start_seconds": 0, "end_seconds": duration},
    ]})
    assert len(mapped["decisions"]) == 2
    assert (mapped["decisions"][0]["start_seconds"], mapped["decisions"][0]["end_seconds"]) == pytest.approx((1, 5 + 1 / fps))
    assert (mapped["decisions"][1]["start_seconds"], mapped["decisions"][1]["end_seconds"]) == pytest.approx((12, 16))
    with pytest.raises(ValueError, match="omitted gap"):
        map_review_decisions(output, [{"media": package["video"]["path"], "truth": "entry", "start_seconds": seam - .4, "end_seconds": seam + .4}])
    refinement = refine_review_video(output, media=package["video"]["path"], start_seconds=seam, end_seconds=seam + 4)
    assert refinement["inspection_fps"] == 4
    assert refinement["refined_duration_seconds"] == pytest.approx(4)
    assert map_refinement_time(Path(refinement["path"]), 2)["session_seconds"] == pytest.approx(12.5)


@pytest.mark.parametrize("density", [1, 4, 8])
def test_bounded_clips_map_local_and_refined_times_without_reviewer_math(tmp_path: Path, density: int) -> None:
    session = tmp_path / "session"
    session.mkdir()
    _write_video(session / "camera_a.mp4", fps=2, frames=260)
    _write_video(session / "camera_b.mp4", fps=2, frames=260, offset=20)
    directory = tmp_path / "package"
    package = prepare_review_video(session, directory, inspection_fps=density, encoder="libx264")
    clips = package["clips"]
    assert len(clips) == (130 * density + 119) // 120
    assert all(row["duration_seconds"] <= 120.001 for row in clips)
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
