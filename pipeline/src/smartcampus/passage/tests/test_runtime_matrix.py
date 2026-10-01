from __future__ import annotations

import json
from pathlib import Path

import pytest

from smartcampus.passage.training import runtime_matrix, source_binding
from smartcampus.passage.training.runtime_matrix import aggregate_rows


def test_runtime_matrix_aggregates_seed_and_family_metrics() -> None:
    result = aggregate_rows(
        [
            {
                "tp": 10,
                "fp": 1,
                "fn": 2,
                "duplicates": 1,
                "wrong_direction": 0,
                "truth_events": 12,
                "observable_truth_events": 10,
                "unobservable_truth_events": 2,
                "unobservable_false_negatives": 1,
                "predicted_events": 11,
                "deadline_recall_ms": {
                    "1000": {"tp": 8, "truth_events": 12, "recall": 8 / 12},
                    "2000": {"tp": 10, "truth_events": 12, "recall": 10 / 12},
                    "3000": {"tp": 10, "truth_events": 12, "recall": 10 / 12},
                },
                "observable_deadline_recall_ms": {
                    "1000": {"tp": 8, "truth_events": 10, "recall": 0.8},
                    "2000": {"tp": 9, "truth_events": 10, "recall": 0.9},
                    "3000": {"tp": 9, "truth_events": 10, "recall": 0.9},
                },
                "runtime_counters": {"scene.rescue_total": 2},
                "by_family": {"crowded": {"tp": 6, "fp": 1, "fn": 2}},
                "by_pattern": {
                    "crowded": {"double_entry": {"tp": 4, "fp": 1, "fn": 2}}
                },
            },
            {
                "tp": 11,
                "fp": 0,
                "fn": 1,
                "duplicates": 0,
                "wrong_direction": 1,
                "truth_events": 12,
                "observable_truth_events": 11,
                "unobservable_truth_events": 1,
                "unobservable_false_negatives": 0,
                "predicted_events": 11,
                "deadline_recall_ms": {
                    "1000": {"tp": 9, "truth_events": 12, "recall": 0.75},
                    "2000": {"tp": 11, "truth_events": 12, "recall": 11 / 12},
                    "3000": {"tp": 11, "truth_events": 12, "recall": 11 / 12},
                },
                "observable_deadline_recall_ms": {
                    "1000": {"tp": 9, "truth_events": 11, "recall": 9 / 11},
                    "2000": {"tp": 10, "truth_events": 11, "recall": 10 / 11},
                    "3000": {"tp": 10, "truth_events": 11, "recall": 10 / 11},
                },
                "runtime_counters": {"scene.rescue_total": 3},
                "by_family": {"crowded": {"tp": 7, "fp": 0, "fn": 1}},
                "by_pattern": {
                    "crowded": {"double_entry": {"tp": 5, "fp": 0, "fn": 1}}
                },
            },
        ]
    )

    assert result["tp"] == 21
    assert result["fp"] == 1
    assert result["fn"] == 3
    assert result["duplicates"] == 1
    assert result["wrong_direction"] == 1
    assert result["observable_truth_events"] == 21
    assert result["unobservable_truth_events"] == 3
    assert result["unobservable_false_negatives"] == 1
    assert result["deadline_recall_ms"]["1000"] == {
        "tp": 17,
        "truth_events": 24,
        "recall": 17 / 24,
    }
    assert result["deadline_recall_ms"]["2000"]["recall"] == 21 / 24
    assert result["observable_deadline_recall_ms"]["1000"]["recall"] == 17 / 21
    assert result["runtime_counters"]["scene.rescue_total"] == 5
    assert result["by_family"]["crowded"] == {"fn": 3, "fp": 1, "tp": 13}
    assert result["by_pattern"]["crowded"]["double_entry"] == {
        "fn": 3,
        "fp": 1,
        "tp": 9,
    }


@pytest.mark.parametrize(
    "changed_path",
    [
        "pipeline/src/smartcampus/passage/training/synthetic.py",
        "pipeline/src/smartcampus/passage/training/train.py",
        "pipeline/src/smartcampus/passage/track_sequence.py",
        "pipeline/src/smartcampus/passage/settlement.py",
        "pipeline/src/smartcampus/person/sfsort.yaml",
        "config.json",
        "dev.ps1",
    ],
)
def test_runtime_matrix_invalidates_cached_results_when_inputs_change(
    tmp_path: Path, monkeypatch, changed_path: str,
) -> None:
    monkeypatch.setattr(runtime_matrix, "ROOT", tmp_path)
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "dev.ps1").write_text("# test entry point", encoding="utf-8")
    source = tmp_path / changed_path
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("before", encoding="utf-8")
    model = tmp_path / "model.pt"
    model.write_bytes(b"checkpoint fingerprint only")
    kwargs = dict(
        seed=123, scale=0.1, multi_crossing=0, continuous_stream=0,
        local_multiplicity=0, handoff_robustness=0,
        dataset_workers=1, parent_model=model,
        retirement_start_model=None, scene_boundary_model=None,
        scene_cardinality_model=None,
        scene_crossing_model=None,
    )
    binding = runtime_matrix.build_binding(**kwargs)
    report = tmp_path / "report.json"
    payload = {"evaluation": "previous result"}
    report.write_text(json.dumps(payload), encoding="utf-8")
    runtime_matrix._write_binding(report, binding)
    assert runtime_matrix._cached_report(report, binding) == payload

    source.write_text("after", encoding="utf-8")
    assert runtime_matrix._cached_report(
        report, runtime_matrix.build_binding(**kwargs)
    ) is None

    source.write_text("before", encoding="utf-8")
    added = tmp_path / "pipeline/src/smartcampus/passage/new_policy.py"
    added.parent.mkdir(parents=True, exist_ok=True)
    added.write_text("# new policy", encoding="utf-8")
    assert runtime_matrix._cached_report(
        report, runtime_matrix.build_binding(**kwargs)
    ) is None
    added.unlink()
    assert runtime_matrix._cached_report(
        report, runtime_matrix.build_binding(**kwargs)
    ) == payload
    if source.suffix == ".py":
        source.unlink()
        assert runtime_matrix._cached_report(
            report, runtime_matrix.build_binding(**kwargs)
        ) is None


def test_runtime_matrix_rejects_source_change_during_seed(
    tmp_path: Path, monkeypatch,
) -> None:
    monkeypatch.setattr(runtime_matrix, "ROOT", tmp_path)
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "dev.ps1").write_text("# test entry point", encoding="utf-8")
    source = tmp_path / "pipeline/src/smartcampus/passage/training/synthetic.py"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("before", encoding="utf-8")
    model = tmp_path / "model.pt"
    model.write_bytes(b"checkpoint fingerprint only")
    kwargs = dict(
        seed=123,
        scale=0.1,
        multi_crossing=0,
        continuous_stream=0,
        local_multiplicity=0,
        handoff_robustness=0,
        dataset_workers=1,
        parent_model=model,
        retirement_start_model=None,
        scene_boundary_model=None,
        scene_cardinality_model=None,
        scene_crossing_model=None,
    )
    binding = runtime_matrix.build_binding(**kwargs)

    source.write_text("after", encoding="utf-8")

    with pytest.raises(RuntimeError, match="inputs changed while the seed was running"):
        runtime_matrix._require_stable_binding(binding, **kwargs)


def test_shared_source_binding_rejects_runtime_source_change(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "dev.ps1").write_text("# test entry point", encoding="utf-8")
    source = tmp_path / "pipeline/src/smartcampus/passage/scene_crossing.py"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("before", encoding="utf-8")

    binding = source_binding.source_bindings(tmp_path)
    source.write_text("after", encoding="utf-8")

    with pytest.raises(
        RuntimeError,
        match=r"runtime source changed.*changed=pipeline/src/smartcampus/passage/scene_crossing.py",
    ):
        source_binding.require_stable_source_binding(binding, root=tmp_path)


def test_shared_source_binding_ignores_unrelated_runtime_and_launcher_changes(
    tmp_path: Path,
) -> None:
    passage = tmp_path / "pipeline/src/smartcampus/passage/scene_crossing.py"
    passage.parent.mkdir(parents=True, exist_ok=True)
    passage.write_text("stable", encoding="utf-8")
    remote = tmp_path / "pipeline/src/smartcampus/runtime/remote_server.py"
    remote.parent.mkdir(parents=True, exist_ok=True)
    remote.write_text("before", encoding="utf-8")
    launcher = tmp_path / "dev.ps1"
    launcher.write_text("before", encoding="utf-8")

    binding = source_binding.source_bindings(tmp_path, scored_runtime_only=True)
    remote.write_text("after", encoding="utf-8")
    launcher.write_text("after", encoding="utf-8")

    source_binding.require_stable_source_binding(
        binding,
        root=tmp_path,
        scored_runtime_only=True,
    )


def test_runtime_matrix_rejects_nested_process_pools(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        runtime_matrix.main(
            [
                "--parent-model",
                str(tmp_path / "parent.pt"),
                "--seeds",
                "1",
                "--dataset-workers",
                "2",
                "--parallelism",
                "2",
                "--report-dir",
                str(tmp_path / "runs"),
                "--report",
                str(tmp_path / "matrix.json"),
            ]
        )


def test_scene_matrix_does_not_require_legacy_parent(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as error:
        runtime_matrix.main(
            [
                "--scene-crossing-model",
                str(tmp_path / "scene.pt"),
                "--seeds",
                "1",
                "--dataset-workers",
                "2",
                "--parallelism",
                "2",
                "--report",
                str(tmp_path / "matrix.json"),
            ]
        )
    # Parsing reached the nested-pool guard, proving the parent is no longer
    # required just to configure a scene-crossing benchmark.
    assert error.value.code == 2
