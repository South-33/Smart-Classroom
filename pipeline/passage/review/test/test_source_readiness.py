import json

import pytest

from pipeline.passage.review.source_readiness import batch, check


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
