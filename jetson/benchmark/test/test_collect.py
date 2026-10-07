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
    with pytest.raises(ValueError, match="synthetic"):
        collect.snapshot("check")
    assert (closed / "camera_a.mp4").read_bytes() == b"video-a"


def test_collection_checks_all_bytes_before_releasing_any_evidence(closed):
    receipt = collect.snapshot("check")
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
