from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from smartcampus.runtime.recording_browser import RecordingLibrary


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
    manifest = {
        "schema_version": 1,
        "session_id": session_id,
        "state": "complete",
        "started_at": "2026-08-25T05:00:00.000+00:00",
        "finished_at": "2026-08-25T05:00:02.000+00:00",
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
        },
        "videos": {"A": video.name},
        "error": None,
    }
    (session / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return session


def test_catalog_is_date_scoped_and_metadata_only(tmp_path) -> None:
    _make_recording(tmp_path)
    _make_recording(tmp_path, "20260824_235900_cafebabe")
    library = RecordingLibrary(root=tmp_path)
    try:
        payload = library.list_day("2026-08-25")
    finally:
        library.close()

    assert payload["days"] == ["2026-08-25", "2026-08-24"]
    assert len(payload["recordings"]) == 1
    item = payload["recordings"][0]
    assert item["session_id"] == "20260825_120000_deadbeef"
    assert item["retention_class"] == "event"
    assert item["videos"] == {"A": True, "B": False}
    assert item["playable"] is True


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


def test_event_focus_prefers_passage_arrival_without_decoding_video(tmp_path) -> None:
    session = _make_recording(tmp_path)
    # An intentionally non-video B file is enough here: focus selection reads
    # exact saved sample metadata and must not decode either recording.
    (session / "camera_b.mp4").write_bytes(b"not-a-video")
    manifest = json.loads((session / "manifest.json").read_text(encoding="utf-8"))
    manifest["videos"]["B"] = "camera_b.mp4"
    manifest["samples_file"] = "samples.jsonl"
    (session / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (session / "samples.jsonl").write_text(
        json.dumps(
            {
                "sample_index": 4,
                "tracks": {
                    "A": {"tracks": [{"bbox": [0, 0, 20, 20], "pose_keypoints": None}]},
                    "B": {"tracks": [{"bbox": [0, 0, 30, 30], "pose_keypoints": [[1, 1, 0.9]]}]},
                    "passage": {
                        "last_event": {
                            "event_id": "event-1",
                            "source": {"slot_id": "A"},
                            "arrival": {"slot_id": "B"},
                        }
                    },
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    library = RecordingLibrary(root=tmp_path)
    try:
        focus = library.focus(session.name)
    finally:
        library.close()

    assert focus == {
        "primary_camera": "B",
        "at_seconds": pytest.approx(1.0),
        "reason": "passage_arrival",
    }


def test_event_focus_falls_back_to_camera_with_stronger_saved_activity(tmp_path) -> None:
    session = _make_recording(tmp_path)
    (session / "camera_b.mp4").write_bytes(b"not-a-video")
    manifest = json.loads((session / "manifest.json").read_text(encoding="utf-8"))
    manifest["videos"]["B"] = "camera_b.mp4"
    manifest["samples_file"] = "samples.jsonl"
    (session / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (session / "samples.jsonl").write_text(
        json.dumps(
            {
                "sample_index": 5,
                "tracks": {
                    "A": {"tracks": [{"bbox": [0, 0, 10, 10], "pose_keypoints": None}]},
                    "B": {"tracks": [{"bbox": [0, 0, 80, 80], "pose_keypoints": [[1, 1, 0.9]]}]},
                    "passage": {"last_event": None},
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    library = RecordingLibrary(root=tmp_path)
    try:
        focus = library.focus(session.name)
    finally:
        library.close()

    assert focus["primary_camera"] == "B"
    assert focus["at_seconds"] == pytest.approx(1.25)
    assert focus["reason"] == "activity"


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
