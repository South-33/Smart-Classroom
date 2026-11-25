import numpy as np
import pytest

from pipeline.passage.experiment.contact_stepping import kawabata_source_probe as probe

from pipeline.passage.experiment.contact_stepping.kawabata_source_probe import force_summary, screen, valid_rows
from pipeline.passage.training.classroom_scene import reference_classroom


def test_short_native_trial_uses_complete_extent():
    scene,_ = reference_classroom()
    t = np.linspace(-1.1,1.1,221)
    root = np.column_stack((.5*t,.7*np.abs(t),np.ones_like(t)))
    row = next(r for r in screen(root,scene,100) if r["yaw_deg"] == 0)
    assert row["pass_geometry"]
    assert [len(a["events"]) for a in row["arms"]] == [2,2,0]


def test_force_requires_loaded_plate_and_valid_cop():
    f=np.array([[100,0],[0,0],[0,100]])
    c=np.zeros((3,2,3))
    c[2,1]=-999999
    result=force_summary(f,c,0,3)
    assert result["loaded_samples"] == 2
    assert result["valid_cop_samples"] == 1
    assert valid_rows(np.array([[0,0,0,0,0],[0,0,0,-1,0]]),2).tolist() == [True,False]

def source_fixture():
    n = 3
    d = {k: [np.zeros((n,5))] for k in ["PelvisCOM", *probe.MARKERS]}
    d.update(FRAME_RATE=[100], ANALOG_VIDEO_FRAME_RATIO=[10])
    for j in range(1,9):
        d[f"GRFz{j}"] = [np.full(n*10,-100.)]
        d[f"COP{j}"] = [np.zeros((n*10,3))]
    d["GRF1"] = [np.column_stack((np.zeros((n*10,2)),np.full(n*10,100.)))]
    return d, [k for k in d if k != "GRF1"], ["GRF1","GRF2"]


def test_source_contract_catches_missing_field_before_geometry():
    d, required, optional = source_fixture()
    del d["GRFz5"]
    with pytest.raises(ValueError, match="missing source fields: GRFz5"):
        probe.validate_trials(d,required,optional)


def test_source_contract_distinguishes_optional_vectors_and_clock_extent():
    d, required, optional = source_fixture()
    trials, processed = probe.validate_trials(d,required,optional)
    assert processed == ["GRF1"]
    assert trials[0][4].shape == (30,8)
    d["COP8"] = [np.zeros((29,3))]
    with pytest.raises(ValueError):
        probe.validate_trials(d,required,optional)


def test_source_contract_rejects_wrong_force_sign_and_rates():
    d, required, optional = source_fixture()
    d["GRFz1"][0] *= -1
    with pytest.raises(ValueError, match="vertical force sign"):
        probe.validate_trials(d,required,optional)
    d["GRFz1"][0] *= -1
    d["FRAME_RATE"] = [120]
    with pytest.raises(ValueError, match="native rates"):
        probe.validate_trials(d,required,optional)


def test_source_inspection_has_no_scoring_or_scene_access(tmp_path, monkeypatch):
    d, required, optional = source_fixture()
    source = tmp_path/"source.mat"
    source.write_bytes(b"fixture")
    monkeypatch.setattr(probe,"read_trials",lambda _:probe.validate_trials(d,required,optional))
    def forbidden(*args,**kwargs):
        raise AssertionError("source-only inspection must not open scores or scene")
    monkeypatch.setattr(probe,"screen",forbidden)
    monkeypatch.setattr(probe,"reference_classroom",forbidden)
    result = probe.inspect_source(source)
    assert result["trials"][0]["force_samples"] == 30
    assert result["processed_force_fields"] == ["GRF1"]
    assert not {"rows","selected","decision","score"} & result.keys()
