"""Video runs must preserve source evidence and detect incomplete replay."""
from contextlib import nullcontext
import json

import pytest

from jetson.benchmark import run, video


@pytest.fixture
def selection(tmp_path, monkeypatch):
    monkeypatch.setattr(video, "ROOT", tmp_path)
    folder = tmp_path / "pipeline/production/recording/data/session"
    folder.mkdir(parents=True)
    source = folder / "camera_a.mp4"
    source.write_bytes(b"original pixels")
    manifest = tmp_path / "selection.json"
    manifest.write_text(json.dumps({"selected_pair_windows": [{
        "case_id": "crowd", "source_directory": folder.relative_to(tmp_path).as_posix(),
        "source_file_hashes": {source.name: {"sha256": video.file_sha(source)}},
        "window": {"first_video_index": 3, "last_video_index_inclusive": 4, "pair_count": 2},
    }]}))
    return manifest, source


def test_video_selection_rejects_changed_pixels(selection):
    manifest, source = selection
    assert len(video.selected_windows(manifest)) == 1
    source.write_bytes(b"changed pixels")
    with pytest.raises(ValueError, match="hash mismatch"):
        video.selected_windows(manifest)


@pytest.mark.parametrize("completed_pairs", [1, 2])
def test_video_checks_completion_and_restores_services(selection, monkeypatch, completed_pairs):
    manifest, source = selection
    output = manifest.parent / "output"
    restored = []

    class Services:
        state = {"restored": False}

        def __init__(self, _path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.state["restored"] = True
            restored.append(True)

    def replay(command, **_kwargs):
        report = command[command.index("--output") + 1]
        from pathlib import Path
        Path(report).write_text(json.dumps({"completed_normally": True, "timed_pairs": completed_pairs}))

    monkeypatch.setattr(run, "device_lock", lambda _root: nullcontext())
    monkeypatch.setattr(run, "PilotServices", Services)
    monkeypatch.setattr(run, "service_settings", lambda: {"engine": {"environment": {}}})
    monkeypatch.setattr(video.subprocess, "run", replay)
    if completed_pairs == 1:
        with pytest.raises(RuntimeError, match="did not complete"):
            video.run_video(manifest, output, manifest, manifest)
    else:
        result = video.run_video(manifest, output, manifest, manifest)
        assert result["completed"] and result["services_restored"]
        assert not result["quality_scored"]
    assert restored == [True]
    assert source.read_bytes() == b"original pixels"
    assert json.loads((output / "summary.json").read_text())["completed"] == (completed_pairs == 2)
