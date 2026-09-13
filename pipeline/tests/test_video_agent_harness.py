import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.validation.video_agent_harness import catalog, plan_from_samples, storyboard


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
