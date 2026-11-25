import json
import base64
import hashlib

import cv2
import numpy as np
import pytest

from pipeline.passage.review.source_readiness import batch, check, geometry_batch


SID = "20261117_161612_d0cbde5b"


@pytest.fixture
def recording(tmp_path):
    folder = tmp_path / SID
    folder.mkdir()
    for name in ("camera_a.mp4", "camera_b.mp4", "samples.jsonl.gz", "timing.jsonl"):
        (folder / name).write_bytes(b"fixture")
    (folder / "manifest.json").write_text(json.dumps({
        "state": "complete", "paired_samples": 15,
        "samples_file": "samples.jsonl.gz", "timing": {"index_file": "timing.jsonl"},
        "review_summary": {"passage_events": ["do not expose"]},
    }), encoding="utf-8")
    return folder


def test_ready_and_no_prediction_metadata(recording):
    result = batch(recording.parent, [SID])
    assert result["ready_count"] == 1
    assert result["sessions"][0]["ready"] is True
    assert "do not expose" not in json.dumps(result)


@pytest.mark.parametrize("name,reason", [
    ("camera_a.mp4", "inside_video"), ("camera_b.mp4", "outside_video"),
    ("samples.jsonl.gz", "samples"), ("timing.jsonl", "source_clock"),
])
def test_missing_and_empty_source(recording, name, reason):
    (recording / name).write_bytes(b"")
    result = check(recording.parent, SID)
    assert result["missing"] == [reason]
    (recording / name).unlink()
    assert check(recording.parent, SID) == result


def test_unfinalized_and_unsafe_sidecar(recording):
    path = recording / "manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest.update(state="recording", samples_file="../other.jsonl")
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert check(recording.parent, SID)["missing"] == ["finalized", "samples"]


def test_legacy_video_alias(recording):
    (recording / "camera_a.mp4").rename(recording / "cam_A.mp4")
    assert check(recording.parent, SID)["ready"]


def test_invalid_batch_and_unknown_source(recording):
    assert not check(recording.parent, "20261117_163056_7740e81b")["ready"]
    with pytest.raises(ValueError):
        batch(recording.parent, [SID, SID])
    with pytest.raises(ValueError):
        check(recording.parent, "../elsewhere")
    with pytest.raises(FileNotFoundError):
        batch(recording / "absent", [SID])


def test_geometry_extracts_exact_indices_and_camera_order(recording):
    for role, name in enumerate(("camera_a.mp4", "camera_b.mp4")):
        path = recording / name
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15, (64, 48))
        assert writer.isOpened()
        try:
            for i in range(15):
                frame = np.full((48, 64, 3), 10 + 5*i + 100*role, np.uint8)
                writer.write(frame)
        finally:
            writer.release()
    result = geometry_batch(recording.parent, [SID, "20261117_163056_7740e81b"])
    row, missing = result["sessions"]
    assert row["sampled"] and result["sampled_count"] == 1
    assert row["sample_frames"] == [0, 7, 13]
    data = base64.b64decode(row["sheet_base64"])
    assert hashlib.sha256(data).hexdigest() == row["sheet_sha256"]
    assert len(data) == row["sheet_bytes"]
    sheet = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert sheet.shape == (612, 640, 3)
    for n, i in enumerate(row["sample_frames"]):
        assert abs(float(sheet[204*n+80, 160].mean()) - (110+5*i)) < 8
        assert abs(float(sheet[204*n+80, 480].mean()) - (10+5*i)) < 8
    assert not missing["sampled"] and "sheet_base64" not in missing
    assert "do not expose" not in json.dumps(result)


def test_geometry_decode_failure_is_not_a_negative_label(recording):
    result = geometry_batch(recording.parent, [SID])
    assert result["sampled_count"] == 0
    assert not result["sessions"][0]["sampled"]
    assert "sheet_base64" not in result["sessions"][0]
