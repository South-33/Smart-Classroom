"""A failed collection must keep device evidence and support a safe retry."""
import json
from pathlib import Path

import pytest

from jetson.benchmark import collect


@pytest.fixture
def closed(tmp_path, monkeypatch):
    monkeypatch.setattr(collect, "OUTPUT", tmp_path / "output")
    root = collect.OUTPUT / "check"
    root.mkdir(parents=True)
    (root / "services.json").write_text('{"restored":true}')
    (root / "result.json").write_text('{"scope":"full-device synthetic scene"}')
    (root / "camera_a.mp4").write_bytes(b"video-a")
    (root / "camera_b.mp4").write_bytes(b"video-b")
    (root / "resources.jsonl").write_text('{"cpu":10}\n')
    return root


def test_collection_refuses_unrestored_non_synthetic_or_outside_runs(closed):
    with pytest.raises(ValueError, match="directly under"):
        collect.snapshot("../recordings")
    (closed / "services.json").write_text('{"restored":false}')
    with pytest.raises(ValueError, match="Restore"):
        collect.snapshot("check")
    (closed / "services.json").write_text('{"restored":true}')
    (closed / "result.json").write_text('{"scope":"real recordings"}')
    with pytest.raises(ValueError, match="isolated"):
        collect.snapshot("check")
    assert (closed / "camera_a.mp4").read_bytes() == b"video-a"
    (closed / "result.json").write_text('{"purpose":"system_trace","scope":"whole-device system trace","complete":false}')
    with pytest.raises(ValueError, match="Finish the system trace"):
        collect.snapshot("check")
    (closed / "result.json").write_text('{"purpose":"system_trace","scope":"whole-device system trace","closed":true,"complete":false,"cupti_health":{"errors":["lost records"]}}')
    assert collect.closed_run("check") == closed  # Closed loss evidence is still useful.
    (closed / "result.json").write_text('{"purpose":"system_trace","scope":"whole-device system trace","complete":true}')
    (closed / "services.json").unlink()  # Observation did not pause services.
    assert collect.closed_run("check") == closed
    (closed / "workload").mkdir()
    state = closed / "workload/services.json"
    state.write_text('{"restored":false}')
    with pytest.raises(ValueError, match="launched benchmark"):
        collect.closed_run("check")
    state.write_text('{"restored":true}')
    assert collect.closed_run("check") == closed
    (closed / "system.pftrace").write_bytes(b"trace")
    (closed / "system.sqlite").write_bytes(b"export")
    (closed / "workload/result.json").write_text('{"scope":"full-device synthetic scene"}')
    (closed / "workload/camera_a.mp4").write_bytes(b"synthetic")
    saved = collect.snapshot("check")
    collect.release("check", saved["sha256"])
    assert (closed / "resources.jsonl").exists()
    assert (closed / "camera_a.mp4").exists()
    assert not (closed / "system.pftrace").exists()
    assert not (closed / "system.sqlite").exists()
    assert not (closed / "workload/camera_a.mp4").exists()


def test_discard_synthetic_bulk_keeps_compact_results_and_labels(closed):
    from jetson.benchmark.report import report_run

    summary = {"workload_complete": True, "source": "preserved"}
    (closed / "summary.json").write_text(json.dumps(summary))
    (closed / "labels.jsonl").write_text('{"human":true}\n')
    (closed / "S01.jsonl").write_text('{"annotation":true}\n')
    original = (closed / "result.json").read_bytes()
    receipt = collect.discard_synthetic_bulk(closed)
    assert receipt["complete"] and receipt["policy"] == "compact-telemetry-retained"
    assert receipt["deleted_files"] == 2 and receipt["compressed_files"] == 1
    assert not (closed / "camera_a.mp4").exists()
    assert not (closed / "camera_b.mp4").exists()
    assert not (closed / "resources.jsonl").exists()
    assert (closed / "resources.jsonl.gz").is_file()
    assert (closed / "labels.jsonl").exists()
    assert (closed / "S01.jsonl").exists()
    assert (closed / "result.json").read_bytes() == original
    assert report_run(closed) == summary
    assert collect.discard_synthetic_bulk(closed) == receipt
    # Legacy compacted runs with no raw telemetry still fail cleanly on --detail.
    (closed / "resources.jsonl.gz").unlink()
    with pytest.raises(ValueError, match="saved summary"):
        report_run(closed, detail=True)
    with pytest.raises(ValueError, match="discarded"):
        collect.snapshot("check")


@pytest.mark.parametrize("scope,restored", [("real recordings", True), ("full-device synthetic scene", False)])
def test_discard_refuses_real_or_active_runs(closed, scope, restored):
    (closed / "result.json").write_text(json.dumps({"scope": scope}))
    (closed / "services.json").write_text(json.dumps({"restored": restored}))
    with pytest.raises(ValueError, match="closed, restored synthetic"):
        collect.discard_synthetic_bulk(closed)
    assert (closed / "camera_a.mp4").exists()


@pytest.mark.parametrize("summary", [None, "{broken", "[]", "{}"])
def test_discard_preserves_raw_evidence_without_a_readable_summary(closed, summary):
    if summary is not None:
        (closed / "summary.json").write_text(summary)
    with pytest.raises((OSError, ValueError)):
        collect.discard_synthetic_bulk(closed)
    assert (closed / "camera_a.mp4").read_bytes() == b"video-a"
    assert (closed / "resources.jsonl").exists()
    assert not (closed / "discarded.json").exists()


def test_collection_checks_all_bytes_before_releasing_any_evidence(closed):
    (closed / "result.json").unlink()
    (closed / "summary.json").write_text('{"purpose":"video","scope":"recorded production inference"}')
    receipt = collect.snapshot("check")
    assert receipt["total_bytes"] == sum((closed / name).stat().st_size for name in receipt["files"])
    with pytest.raises(ValueError, match="receipt"):
        collect.release("check", "wrong-copy")
    (closed / "resources.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        collect.release("check", receipt["sha256"])
    assert (closed / "camera_a.mp4").exists()
    assert (closed / "camera_b.mp4").exists()
    (closed / "resources.jsonl").write_text('{"cpu":10}\n')
    assert collect.release("check", receipt["sha256"])["released"]
    assert not (closed / "camera_a.mp4").exists()
    assert not (closed / "resources.jsonl").exists()
    assert json.loads((closed / "services.json").read_text())["restored"]


def test_collection_resumes_an_interrupted_release(closed, monkeypatch):
    receipt = collect.snapshot("check")
    unlink = Path.unlink

    def interrupted(path, *args, **kwargs):
        if path.name == "camera_b.mp4":
            raise OSError("interrupted")
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", interrupted)
        with pytest.raises(OSError, match="interrupted"):
            collect.release("check", receipt["sha256"])
    assert collect.snapshot("check")["release_started"]
    assert collect.release("check", receipt["sha256"])["released"]
    assert collect.release("check", receipt["sha256"])["released"]
    assert not (closed / "camera_b.mp4").exists()


def test_compute_collection_excludes_rebuildable_reports(closed):
    (closed / "summary.json").write_text('{"derived":1}')
    (closed / "brief.json").write_text('{"compact":1}')
    (closed / "report.html").write_text("first report")
    (closed / "detail.html").write_text("optional trace")
    receipt = collect.snapshot("check")

    assert "summary.json" not in receipt["files"]
    assert "brief.json" not in receipt["files"]
    assert "report.html" not in receipt["files"]
    assert "detail.html" not in receipt["files"]

    (closed / "summary.json").write_text('{"derived":2}')
    (closed / "report.html").write_text("second report")
    assert collect.release("check", receipt["sha256"])["released"]


def test_unreleased_compute_receipt_drops_legacy_report_hashes(closed):
    (closed / "summary.json").write_text('{"derived":1}')
    (closed / "report.html").write_text("report")
    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(collect, "derived_reports", lambda _root: set())
        old = collect.snapshot("check")
    finally:
        monkeypatch.undo()
    assert "summary.json" in old["files"]
    assert "report.html" in old["files"]

    migrated = collect.snapshot("check")
    assert "summary.json" not in migrated["files"]
    assert "report.html" not in migrated["files"]
    assert migrated["sha256"] != old["sha256"]


def test_inventory_is_bounded_and_never_reads_or_changes_evidence(closed, tmp_path):
    (closed / "recordings").mkdir()
    (closed / "recordings" / "large.mp4").write_bytes(b"synthetic video bytes")
    (closed / "brief.json").write_text('{"result":true}')
    (closed / "stages.jsonl").write_text('{"stage":"detector"}\n')
    other = tmp_path / "output" / "older"
    other.mkdir()
    (other / "services.json").write_text('{"restored":false}')
    (other / "result.json").write_text('{"scope":"full-device synthetic scene"}')
    (other / "camera_a.mp4").write_bytes(b"unfinished")
    before = (closed / "camera_a.mp4").read_bytes()
    overview = collect.inventory(closed.parent, limit=1)
    assert overview["folders"] == 2
    assert overview["closed"] == 1
    assert overview["uncollected_closed_compute"] == 1
    assert overview["largest_uncollected_closed_compute"] == [{"name": "check", "bytes": overview["bytes"] - sum(p.stat().st_size for p in other.rglob("*") if p.is_file())}]
    assert overview["video_bytes"] > 0
    assert (closed / "camera_a.mp4").read_bytes() == before
    assert collect.inventory(closed.parent, limit=0)["largest_uncollected_closed_compute"] == []

    (closed / "collection.json").write_text('{"released":true}', encoding="utf-8-sig")
    archived = collect.inventory(closed.parent)
    assert archived["collected"] == 1
    assert archived["uncollected_closed_compute"] == 0
