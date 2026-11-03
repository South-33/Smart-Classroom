from pathlib import Path
from types import SimpleNamespace

import pytest

from pipeline.passage.training.runtime_tape import CameraSample, RuntimeTape, TrackBoundary
from pipeline.passage.training.synthetic_runtime_evaluation import (
    _PreparedWorld,
    _iter_prepared_worlds,
    _load_prepared,
    _save_prepared,
)
from pipeline.passage.training.train import TruthEvent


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
    from pipeline.passage.training.synthetic_runtime_evaluation import _timing_summary
    summary = _timing_summary([4.9, 5.0, 5.1, 9.0])
    assert summary["mean"] == 6.0
    assert summary["p95"] == 9.0
    assert summary["max"] == 9.0


def test_batched_preparation_preserves_world_order_and_bounds_chunks(monkeypatch):
    from pipeline.passage.training import synthetic_runtime_evaluation as evaluator

    tape = RuntimeTape(observations=())
    items = tuple(
        SimpleNamespace(
            family="dense_crowd",
            world=SimpleNamespace(world_id=f"world-{index}"),
        )
        for index in range(5)
    )
    built = []

    def fake_samples(item, *, start_observe_seconds):
        built.append((item.world.world_id, start_observe_seconds))
        return SimpleNamespace(tape=tape, observable_event_keys=frozenset())

    monkeypatch.setattr(evaluator, "samples_for_world", fake_samples)
    monkeypatch.setattr(evaluator, "_truth_events", lambda _item: ())
    stats = {}
    prepared = list(
        _iter_prepared_worlds(
            items,
            batch_size=2,
            dataset_workers=1,
            start_observe_seconds=1.25,
            stats=stats,
        )
    )

    assert [world.world_id for world in prepared] == [
        "world-0",
        "world-1",
        "world-2",
        "world-3",
        "world-4",
    ]
    assert built == [(f"world-{index}", 1.25) for index in range(5)]
    assert stats["batches"] == 3
    assert float(stats["prepare_seconds"]) >= 0.0


def test_direct_batched_main_records_preparation_bounds(tmp_path: Path, monkeypatch):
    import json
    from pipeline.passage.training import synthetic_runtime_evaluation as evaluator

    sources = {"runtime.py": "abc"}
    report = tmp_path / "report.json"
    items = (object(), object(), object())
    tape = RuntimeTape(observations=())

    monkeypatch.setattr(evaluator, "source_bindings", lambda: sources)
    monkeypatch.setattr(
        evaluator,
        "artifact_bindings",
        lambda **_kwargs: {
            "scene_crossing_model": {"sha256": "model"},
            "prepared_dataset": None,
        },
    )
    monkeypatch.setattr(evaluator, "require_stable_source_binding", lambda _: None)
    monkeypatch.setattr(evaluator, "require_stable_artifact_bindings", lambda _: None)
    monkeypatch.setattr(
        evaluator,
        "_requested_dataset",
        lambda _args, _parser: (
            items,
            {
                "data_origin": "synthetic_only",
                "worlds": len(items),
                "counts": {},
                "base_seed": 1,
                "family_specs": [],
            },
        ),
    )

    def fake_batches(
        received_items,
        *,
        batch_size,
        dataset_workers,
        start_observe_seconds,
        stats,
    ):
        assert received_items == items
        assert batch_size == 2
        assert dataset_workers == 1
        assert start_observe_seconds > 0
        stats["prepare_seconds"] = 1.234
        stats["batches"] = 2
        for index in range(3):
            yield _PreparedWorld(
                f"world-{index}",
                "dense_crowd",
                tape,
                (),
                frozenset(),
            )

    monkeypatch.setattr(evaluator, "_iter_prepared_worlds", fake_batches)
    monkeypatch.setattr(
        evaluator,
        "_evaluate_worlds",
        lambda prepared, **_kwargs: {
            "event": {"worlds_seen": len(list(prepared))}
        },
    )

    evaluator.main(
        [
            "--scene-crossing-model",
            "unused.pt",
            "--scale",
            "0",
            "--dataset-workers",
            "1",
            "--evaluation-batch-size",
            "2",
            "--dense-crowd",
            "3",
            "--report",
            str(report),
        ]
    )
    result = json.loads(report.read_text())
    assert result["evaluation"]["event"]["worlds_seen"] == 3
    assert result["dataset"]["preparation_batch_size"] == 2
    assert result["dataset"]["preparation_batches"] == 2
    assert result["dataset"]["prepare_seconds"] == 1.234


def test_prepared_benchmark_main_records_actual_environment(tmp_path: Path, monkeypatch):
    import json
    import torch
    from pipeline.passage.training import synthetic_runtime_evaluation as evaluator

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
