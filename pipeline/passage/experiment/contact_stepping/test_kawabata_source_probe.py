import numpy as np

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
