from pipeline.passage.experiment.local_motion_transfer.spatial_holdout_sources import freeze


def test_new_spatial_holdout_is_physically_frozen(tmp_path):
    plan = freeze(tmp_path / "future.json")
    assert len(plan["cases"]) == 6
    assert sum(2 + len(case["control_directions"]) for case in plan["cases"]) == 16
    assert plan["predeclared_gate"] == {"min_tp": 14, "max_fp": 0}
    assert all(case["split"] == "holdout" for case in plan["cases"])
    assert not plan["training_or_threshold_selection_allowed"]
