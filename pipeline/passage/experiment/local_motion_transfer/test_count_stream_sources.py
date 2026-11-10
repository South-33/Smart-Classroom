from pipeline.passage.experiment.local_motion_transfer.count_stream_sources import freeze


def test_count_stream_selection_frozen_before_model_fitting(tmp_path):
    plan = freeze(tmp_path / "precommitted.json")
    assert len(plan["cases"]) == 10
    assert plan["predeclared_synthetic_gate"] == {"min_tp": 25, "max_fp": 0}
    assert sum(2 + len(c["control_directions"]) for c in plan["cases"]) == 26
    assert any(c["delta_ms"] < 0 for c in plan["cases"])
    assert any(c["delta_ms"] <= 450 and
               c["first_direction"] == c["second_direction"]
               for c in plan["cases"])
    assert all(c["split"] == "holdout" for c in plan["cases"])
