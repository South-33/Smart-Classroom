from pathlib import Path

import pytest

from smartcampus.passage.training.runtime_tape import CameraSample, RuntimeTape, TrackBoundary
from smartcampus.passage.training.synthetic_runtime_evaluation import _PreparedWorld, _load_prepared, _save_prepared
from smartcampus.passage.training.train import TruthEvent


def test_prepared_synthetic_benchmark_preserves_clocks_lifecycle_and_truth(tmp_path: Path):
    tape = RuntimeTape(
        observations=({"timestamp_ms": 123.456, "bbox": [1, 2, 3, 4], "pose_keypoints": None},),
        boundaries=(TrackBoundary("A", "inside", 7, "retired", 200.5, 3),),
        censored_births=frozenset({("A", 7)}),
        camera_samples=(CameraSample("A", "inside", 123.456, 2), CameraSample("B", "outside", 124.9, 3)),
    )
    truth = TruthEvent("world", "family", "actor", "entry", 125.5)
    worlds = [_PreparedWorld("world", "family", tape, (truth,), frozenset({truth.key}))]
    path = tmp_path / "synthetic.json.gz"
    sources = {"runtime.py": "abc"}
    _save_prepared(path, worlds, dataset={"data_origin": "synthetic_only"}, sources=sources)
    recovered, dataset = _load_prepared(path, sources)
    assert recovered == worlds
    assert dataset["data_origin"] == "synthetic_only"
    with pytest.raises(ValueError, match="source differs"):
        _load_prepared(path, {"runtime.py": "changed"})


def test_worker_timing_counts_budget_overruns():
    from smartcampus.passage.training.synthetic_runtime_evaluation import _timing_summary
    summary = _timing_summary([4.9, 5.0, 5.1, 9.0])
    assert summary["at_or_above_5_ms"] == 3
    assert summary["fraction_under_5_ms"] == .25
    assert summary["max"] == 9.0


def test_prepared_benchmark_main_records_actual_environment(tmp_path: Path, monkeypatch):
    import json
    import torch
    from smartcampus.passage.training import synthetic_runtime_evaluation as evaluator

    sources = {"runtime.py": "abc"}
    prepared = tmp_path / "synthetic.json.gz"
    report = tmp_path / "report.json"
    _save_prepared(prepared, [], dataset={"data_origin": "synthetic_only"}, sources=sources)
    monkeypatch.setattr(evaluator, "source_bindings", lambda: sources)
    monkeypatch.setattr(evaluator, "artifact_bindings", lambda **kwargs: {
        "scene_crossing_model": {"sha256": "model"}, "prepared_dataset": {"sha256": "dataset"}})
    monkeypatch.setattr(evaluator, "require_stable_source_binding", lambda _: None)
    monkeypatch.setattr(evaluator, "require_stable_artifact_bindings", lambda _: None)
    monkeypatch.setattr(evaluator, "_evaluate_worlds", lambda *args, **kwargs: {"event": {}})

    evaluator.main(["--scene-crossing-model", "unused.pt", "--prepared-dataset", str(prepared),
                    "--report", str(report)])
    result = json.loads(report.read_text())
    assert result["benchmark_environment"]["torch_version"] == str(torch.__version__)
    assert result["benchmark_environment"]["torch_threads"] == torch.get_num_threads()
    assert result["dataset"]["prepared_dataset"]["sha256"] == "dataset"
