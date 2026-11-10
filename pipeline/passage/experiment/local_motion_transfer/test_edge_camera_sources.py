from pipeline.passage.experiment.local_motion_transfer import edge_camera_sources


def test_camera_edge_training_has_real_physical_planes_not_trained_holdouts(tmp_path):
    plan = edge_camera_sources.freeze(tmp_path / "synthetic-train.json")
    assert len(plan["cases"]) == 4
    assert plan["expected_crossings"] == 10
    assert {case["split"] for case in plan["cases"]} == {"train"}
    assert all(-50. < case["inside_yaw_deg"] < -30.
               for case in plan["cases"])
    assert plan["no_real_labels_in_training"] is True
