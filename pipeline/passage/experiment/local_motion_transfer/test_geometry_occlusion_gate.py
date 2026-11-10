import json

import pytest

from pipeline.passage.experiment.local_motion_transfer import (
    geometry_occlusion_gate as gate, geometry_occlusion_sources as source,
)


def test_new_camera_geometry_sources_are_physically_distinct(tmp_path):
    plan = source.freeze(tmp_path / "source.json")
    assert len(plan["cases"]) == 4
    assert sum(2 + len(c["control_directions"]) for c in plan["cases"]) == 10
    assert plan["predeclared_gate"] == {"min_tp": 8, "max_fp": 0}
    assert plan["model_or_decoder_selection_allowed"] is False
    assert len({c["inside_yaw_deg"] for c in plan["cases"]}) == 4
    assert len({c["outside_hfov_deg"] for c in plan["cases"]}) == 4
    for case in plan["cases"]:
        original = {"cameras": {
            role: {"forward": [0., 1., 0.], "hfov_deg": 100.,
                   "hfov_source": "nominal"}
            for role in ("inside", "outside")}}
        source.shifted_cameras(original, case)
        assert original["cameras"]["inside"]["hfov_deg"] == case["inside_hfov_deg"]
        assert original["cameras"]["outside"]["hfov_deg"] == case["outside_hfov_deg"]


def test_gate_rejects_unauthorized_renumbering_before_reading_source(tmp_path):
    plan = tmp_path / "source.json"
    plan.write_text(json.dumps({"kind": "unrecognized"}), encoding="utf-8")
    with pytest.raises(ValueError, match="uncommitted"):
        gate.score(plan, plan, tmp_path / "coarse", tmp_path / "fine",
                   tmp_path / "result.json")


def test_gate_refuses_receipt_overwrite(tmp_path):
    path = tmp_path / "existing.json"
    path.write_text("preserved", encoding="utf-8")
    with pytest.raises(FileExistsError):
        gate.score(tmp_path / "plan", tmp_path / "source",
                   tmp_path / "coarse", tmp_path / "fine", path)
