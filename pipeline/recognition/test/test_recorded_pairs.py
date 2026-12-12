"""Read-only comparison of observed decisions, without loading cameras or models."""

from contextlib import closing
import gzip
import json
import sqlite3

import pytest

from pipeline.recognition.freeze_half_sample import _sha256
from pipeline.recognition.recorded_pairs import replay


def _fixture(tmp_path, *, late_status="rate", second_epoch=1):
    gallery = tmp_path / "gallery-full.sqlite3"
    with closing(sqlite3.connect(gallery)) as db:
        db.execute(
            "CREATE TABLE captures(run_id,slot_id,track_id,track_epoch_frame_index,"
            "frame_index,timestamp_ms,quality_json,face_bbox_json)"
        )
        db.execute("INSERT INTO captures VALUES ('private-run','A',5,1,10,1000,'{}','[0,0,120,120]')")
        db.commit()
    metadata = {"files": {gallery.name: {"sha256": _sha256(gallery)}}}
    (tmp_path / "freeze-manifest.json").write_text(json.dumps(metadata))
    folder = tmp_path / "recordings" / "private-session"
    folder.mkdir(parents=True)
    manifest = {
        "metadata": {"engine_run_id": "private-run"},
        "source_frame_sizes": {"A": [1920, 1080]},
        "paired_samples": 3,
    }
    (folder / "manifest.json").write_text(json.dumps(manifest))
    with gzip.open(folder / "samples.jsonl.gz", "wt") as stream:
        for frame, source, timestamp, confidence in [(12, 12, 1066, 0.99), (13, 13, 1100, 0.91), (14, 13, 1100, 0.91)]:
            status = "rate" if source == 12 else late_status
            track = {
                "frame_index": frame, "track_id": 5, "bbox": [100, 80, 600, 950],
                "candidate_label": "private-label",
                "pose_keypoints": [[300, 240, confidence], [330, 200, confidence], [270, 200, confidence]],
                "face_capture": {
                    "source_frame_index": source, "source_timestamp_ms": timestamp,
                    "track_epoch_frame_index": 1 if source == 12 else second_epoch,
                    "status": status, "pad_status": "live", "quality": {"eligible": status == "rate"},
                },
            }
            sample = {
                "A": {"frame_index": frame, "engine_run_id": "private-run"},
                "tracks": {"A": {"tracks": [track]}},
            }
            stream.write(json.dumps(sample) + "\n")
    return folder


def test_burst_boundary_uses_native_outcome_and_deduplicates_cached_frames(tmp_path):
    folder = _fixture(tmp_path)
    report = replay(tmp_path, folder.parent)
    assert "private-" not in json.dumps(report)
    counts = report["by_slot"]["A"]
    assert counts["decisions"] == 2
    assert counts["compared_pairs"] == counts["gains"] == 1
    assert counts["singleton_epochs"] == counts["rate_in_burst_window"] == 1
    assert replay(tmp_path, folder.parent, report) == report

    with gzip.open(folder / "samples.jsonl.gz", "at") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="samples changed"):
        replay(tmp_path, folder.parent, report)


def test_due_but_blurry_frame_is_not_a_gain(tmp_path):
    folder = _fixture(tmp_path, late_status="quality")
    counts = replay(tmp_path, folder.parent)["by_slot"]["A"]
    assert counts["compared_pairs"] == 1
    assert not counts.get("gains") and not counts.get("rate_in_burst_window")


def test_different_epochs_never_compete_or_borrow_first_saves(tmp_path):
    folder = _fixture(tmp_path, second_epoch=12)
    counts = replay(tmp_path, folder.parent)["by_slot"]["A"]
    assert not counts.get("compared_pairs") and not counts.get("rate_in_burst_window")


def test_partial_sidecar_and_wrong_reference_cannot_pass(tmp_path):
    folder = _fixture(tmp_path)
    report = replay(tmp_path, folder.parent)
    with pytest.raises(ValueError, match="wrong frozen gallery"):
        replay(tmp_path, folder.parent, {**report, "gallery_sha256": "wrong"})
    (folder / "samples.jsonl").write_text("\n")
    with pytest.raises(ValueError, match="incomplete recording samples"):
        replay(tmp_path, folder.parent)


def test_rotation_cannot_duplicate_or_change_the_same_source(tmp_path):
    folder = _fixture(tmp_path)
    next_folder = folder.parent / "rotated"
    next_folder.mkdir()
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["paired_samples"] = 1
    (next_folder / "manifest.json").write_text(json.dumps(manifest))
    with gzip.open(folder / "samples.jsonl.gz", "rt") as stream:
        row = json.loads(stream.readline())
    path = next_folder / "samples.jsonl"
    path.write_text(json.dumps(row))
    assert replay(tmp_path, folder.parent)["by_slot"]["A"]["decisions"] == 2
    row["tracks"]["A"]["tracks"][0]["face_capture"]["status"] = "quality"
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="conflicting decisions"):
        replay(tmp_path, folder.parent)
