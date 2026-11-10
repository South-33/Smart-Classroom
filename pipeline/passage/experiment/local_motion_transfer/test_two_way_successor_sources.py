from pipeline.passage.experiment.local_motion_transfer.two_way_successor_sources import freeze


def test_fresh_crowd_holdout_is_sealed_before_any_model_selection(tmp_path):
    result = freeze(tmp_path / "future.json")
    assert len(result["cases"]) == 6
    assert all(case["split"] == "holdout" for case in result["cases"])
    assert result["predeclared_synthetic_gate"] == {"min_tp": 14, "max_fp": 0}
    assert sum(2 + len(case["control_directions"]) for case in result["cases"]) == 16
