"""Video runs must preserve source evidence and detect incomplete replay."""
from contextlib import nullcontext
import json

import pytest

from jetson.benchmark import run, video


@pytest.fixture
def selection(tmp_path, monkeypatch):
    monkeypatch.setattr(video, "ROOT", tmp_path)
    folder = tmp_path / "pipeline/recording/data/session"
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


def test_crossing_scores_use_source_clock_and_exclude_clipped_truth(tmp_path, monkeypatch):
    monkeypatch.setattr(video, "ROOT", tmp_path)
    labels = tmp_path / "pipeline/passage/review/labels"
    labels.mkdir(parents=True)
    (labels / "passage_current_real_benchmark.json").write_text(json.dumps({"sessions": [{
        "session_id": "session", "ground_truth": "pipeline/passage/review/labels/truth.json",
    }]}))
    (labels / "truth.json").write_text(json.dumps({
        "timebase": {"mode": "paired_media_time"},
        "source_videos": {"inside": {"sha256": "a", "fps": 10},
                          "outside": {"sha256": "b", "fps": 10}},
        "events": [{"event_id": "complete", "direction": "entry", "start_seconds": .2, "end_seconds": .3},
                   {"event_id": "clipped", "direction": "exit", "start_seconds": .3, "end_seconds": .5}],
        "hard_negative_intervals": [],
    }))
    source = tmp_path / "recording"
    source.mkdir()
    (source / "manifest.json").write_text(json.dumps({
        "cameras": {"A": {"role": "inside_cam"}, "B": {"role": "outside_cam"}},
        "videos": {"A": "camera_a.mp4", "B": "camera_b.mp4"},
    }))
    # A source gap makes encoded time differ from capture time.
    rows = [{"video_index": i, "cameras": {"A": {"source_offset_ms": ms},
                                             "B": {"source_offset_ms": ms - 5}}}
            for i, ms in enumerate((0, 100, 200, 800, 900, 1000))]
    from pipeline.recording import timing
    monkeypatch.setattr(timing, "load_timing_rows", lambda *_args: rows)
    window = {"session_id": "session", "source_directory": "recording",
              "source_file_hashes": {"camera_a.mp4": {"sha256": "a"}, "camera_b.mp4": {"sha256": "b"}},
              "window": {"first_video_index": 2, "last_video_index_inclusive": 4}}
    result = {"passage": {"enabled": True, "events": [{
        "direction": "entry", "timestamp_ms": 605, "emitted_at_ms": 700,
        "settlement": "support_confirmed", "evidence_ids": ["edge"],
    }]}}
    quality = video.score_reviewed_crossings(window, result)
    assert quality["metrics"]["tp"] == 1
    assert quality["metrics"]["fn"] == 0
    assert quality["omitted_events_outside_or_clipped"] == 1
    assert not quality["identity_scored"]
    window["source_file_hashes"]["camera_a.mp4"]["sha256"] = "changed"
    with pytest.raises(ValueError, match="truth does not match"):
        video.score_reviewed_crossings(window, result)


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


def test_video_target_label_is_forwarded_and_summarized(selection, monkeypatch):
    manifest, _source = selection
    output = manifest.parent / "target-output"

    class Services:
        state = {"restored": False}

        def __init__(self, _path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.state["restored"] = True

    def replay(command, **_kwargs):
        assert command[command.index("--target-label") + 1] == "ID002"
        report = command[command.index("--output") + 1]
        from pathlib import Path
        Path(report).write_text(json.dumps({
            "completed_normally": True,
            "timed_pairs": 2,
            "identity_outcomes": {
                "candidate_label_frame_counts": {"ID002": 4},
                "accepted_label_frame_counts": {"ID002": 3},
                "target_candidate_frames_by_stream": [4, 0],
                "target_accepted_frames_by_stream": [3, 0],
                "target_candidate_track_counts_by_stream": [1, 0],
                "target_accepted_track_counts_by_stream": [1, 0],
                "target_first_acceptances": [{"label": "ID002"}],
                "timeline_count": 4,
                "identity_timeline": [],
            },
        }))

    monkeypatch.setattr(run, "device_lock", lambda _root: nullcontext())
    monkeypatch.setattr(run, "PilotServices", Services)
    monkeypatch.setattr(run, "service_settings", lambda: {"engine": {"environment": {}}})
    monkeypatch.setattr(video.subprocess, "run", replay)

    result = video.run_video(
        manifest,
        output,
        manifest,
        manifest,
        target_label="ID002",
    )

    assert result["target_label"] == "ID002"
    assert result["identity_accounting_enabled"] is True
    assert result["windows"][0]["identity_outcomes"]["accepted_label_frame_counts"] == {
        "ID002": 3,
    }
    assert result["windows"][0]["identity_outcomes"]["timeline_count"] == 4
    assert "identity_timeline" not in result["windows"][0]["identity_outcomes"]
