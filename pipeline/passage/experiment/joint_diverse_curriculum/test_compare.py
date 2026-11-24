import json
from pathlib import Path

import pytest
import torch

from pipeline.passage.experiment.joint_diverse_curriculum import compare
from pipeline.passage.experiment.joint_diverse_curriculum.compare import evaluate, index_acquisition


def test_frozen_gate_requires_timed_multiplicity_and_clean_negatives():
    gate = dict(event_tp_min=2, event_fp_max=2, event_fn_max=0,
                exact_scene_min=4, standalone_negative_fp_max=0,
                simultaneous_positive_both_matched=True)
    test = [dict(scene="double", arm="positive", y=torch.tensor([[2, 0]]))]
    test.extend(dict(scene=f"negative-{i}", arm="negative", y=torch.zeros((1, 2))) for i in range(4))

    def rows(second_time=1000., negative_fp=False):
        result = [dict(scene="double", truth=dict(entry=2, exit=0),
                       counts=dict(entry=2, exit=0),
                       target=[[1000., 1000.], []], ends=[[1000., second_time], []])]
        for i in range(4):
            false_entry = int(i == 0 and negative_fp)
            result.append(dict(scene=f"negative-{i}", truth=dict(entry=0, exit=0),
                               counts=dict(entry=false_entry, exit=0),
                               target=[[], []], ends=[[1000.] * false_entry, []]))
        return result

    assert evaluate(rows(), test, gate)["passed"]
    late = evaluate(rows(second_time=1501.), test, gate)
    assert late["exact"] == 5 and late["simultaneous_tp"] == 1 and not late["passed"]
    negative = evaluate(rows(negative_fp=True), test, gate)
    assert negative["standalone_negative_fp"] == 1 and not negative["passed"]


def test_prepare_requires_completed_acquisition_and_does_not_replace_freeze(tmp_path, monkeypatch):
    plan = {"rows": [{"spec_path": str(tmp_path / arm / "render-spec.json")}
                     for arm in ("positive", "retreat", "counterflow")]}
    for row in plan["rows"]:
        Path(row["spec_path"]).parent.mkdir()
    (tmp_path / "positive/source.json").write_text("{}")
    (tmp_path / "positive/observation.json").write_text("{}")
    (tmp_path / "retreat/source.json").write_text("{}")
    freeze_path = tmp_path / "freeze.json"
    monkeypatch.setattr(compare, "FREEZE", freeze_path)
    monkeypatch.setattr(compare, "ACQUISITION", tmp_path / "acquisition.json")
    monkeypatch.setattr(compare, "verify_plan", lambda: ({"plan_sha256": "plan"}, plan))
    status = compare.prepare()
    assert status["decision"] == "waiting_for_acquisition"
    assert status["total"] == 3
    assert status["checkpoint_counts"] == {"source": 2, "observation": 1}
    assert not freeze_path.exists()
    freeze_path.write_text("existing")
    with pytest.raises(FileExistsError):
        compare.prepare()
    assert freeze_path.read_text() == "existing"


def test_acquisition_index_requires_exact_plan_and_checkpoint_membership(tmp_path):
    receipt = {"plan_sha256": "plan", "bindings": {"segmenter_sha256": "model"}}
    plan = {"rows": []}
    acquisition = {"decision": "source_acquired", "plan_sha256": "plan", "rows": []}
    for arm in ("positive", "retreat", "counterflow"):
        directory = tmp_path / arm
        directory.mkdir()
        row = dict(group="train-00", arm=arm, split="train", spec_sha256=arm,
                   spec_path=str(directory / "render-spec.json"))
        plan["rows"].append(row)
        done = dict(group=row["group"], arm=arm, split="train", model_sha256="model",
                    source={"spec_sha256": arm})
        acquisition["rows"].append(done)
        (directory / "observation.json").write_text(json.dumps(done))
    assert len(index_acquisition(plan, receipt, acquisition)) == 3
    incomplete = {**acquisition, "rows": acquisition["rows"][:-1]}
    with pytest.raises(ValueError, match="incomplete or duplicate"):
        index_acquisition(plan, receipt, incomplete)
    duplicate = {**acquisition, "rows": acquisition["rows"][:2] + acquisition["rows"][:1]}
    with pytest.raises(ValueError, match="incomplete or duplicate"):
        index_acquisition(plan, receipt, duplicate)
    checkpoint = Path(plan["rows"][0]["spec_path"]).parent / "observation.json"
    checkpoint.write_text("{}")
    with pytest.raises(ValueError, match="checkpoint differs"):
        index_acquisition(plan, receipt, acquisition)


def test_prepare_publishes_bound_contract_only_after_checks(tmp_path, monkeypatch):
    acquisition = tmp_path / "acquisition.json"
    acquisition.write_text('{"decision": "source_acquired"}')
    freeze_path = tmp_path / "freeze.json"
    monkeypatch.setattr(compare, "ACQUISITION", acquisition)
    monkeypatch.setattr(compare, "FREEZE", freeze_path)
    monkeypatch.setattr(compare, "verify_helper_preflight", lambda *a, **k: {"valid": False})
    with pytest.raises(ValueError, match="preflight failed"):
        compare.prepare()
    assert not freeze_path.exists()

    monkeypatch.setattr(compare, "verify_helper_preflight", lambda *a, **k: {"valid": True})

    def reject(_):
        raise ValueError("incomplete acquisition")

    monkeypatch.setattr(compare, "bound_sources", reject)
    with pytest.raises(ValueError, match="incomplete acquisition"):
        compare.prepare()
    assert not freeze_path.exists()

    gate = {"gate": {"event_tp_min": 56}}

    def accept(freeze):
        assert freeze["bindings"]["acquisition_sha256"] == compare.sha256_file(acquisition)
        assert freeze["bindings"]["helper_sha256"] == compare.sha256_file(Path(compare.__file__))
        return {"comparison": gate}, {}, {"scene": {}}

    monkeypatch.setattr(compare, "bound_sources", accept)
    status = compare.prepare()
    assert status["decision"] == "comparison_frozen"
    assert status["freeze_sha256"] == compare.sha256_file(freeze_path)
    assert json.loads(freeze_path.read_bytes())["comparison"] == gate
