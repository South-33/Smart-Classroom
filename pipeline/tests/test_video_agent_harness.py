import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from pipeline.validation.video_agent_harness import (
    adaptive_sample_times,
    catalog,
    packet,
    plan_from_pixels,
    plan_from_samples,
    promote_passage_review,
    storyboard,
    zoom,
    _motion_sample_times,
    _localized_motion,
)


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
    assert truth["hard_negative_intervals"] == [
        {
            "start_seconds": 0.3,
            "end_seconds": 0.9,
            "description": "outside pass-by, inside empty",
        }
    ]
    assert truth["source_videos"]["inside"]["frames"] == 20
    assert truth["source_videos"]["outside"]["frames"] == 20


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
    import pipeline.validation.video_agent_harness as harness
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
    import pipeline.validation.video_agent_harness as harness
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
