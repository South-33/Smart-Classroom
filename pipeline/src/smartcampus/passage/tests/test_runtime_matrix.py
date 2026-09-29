from __future__ import annotations

import json
from pathlib import Path

import pytest

from smartcampus.passage.training import runtime_matrix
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
                "predicted_events": 11,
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
                "predicted_events": 11,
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
