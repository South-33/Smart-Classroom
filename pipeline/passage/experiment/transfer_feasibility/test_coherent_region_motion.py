import numpy as np

from pipeline.passage.experiment.transfer_feasibility.coherent_region_motion import fit
from pipeline.passage.experiment.transfer_feasibility.ground_region_capacity import NORMALS


def test_reconcile_drift_without_relaxing_speed_or_regions():
    # Three overlapping regions, motion requests a displacement above speed.
    centers=np.array([[0.,1.],[0.,1.1],[0.,1.2]])
    b=centers@NORMALS.T+.04
    p,r=fit(b,['inside']*3,np.array([[0.,.25],[0.,.25]]),
            np.array([True,True]),np.array([.125,.125]))
    assert p is not None and r['primal']<=1e-6
    d=np.diff(p,axis=0)
    assert np.all(np.linalg.norm(d,axis=1)<=.125)
    assert np.all(p@NORMALS.T<=b)
    assert np.allclose(d[:,1],.125,atol=2e-5)


def test_missing_measurement_does_not_penalize_motion():
    centers=np.array([[0.,1.],[0.,1.1],[0.,1.2]])
    b=centers@NORMALS.T+.01
    p,r=fit(b,['inside']*3,np.array([[0.,.1],[100.,100.]]),
            np.array([True,False]),np.array([.125,.125]))
    assert p is not None and r['objective']<1e-9
    assert np.all(p@NORMALS.T<=b)
    assert np.all(np.linalg.norm(np.diff(p,axis=0),axis=1)<=.125)


def test_impossible_run_is_not_silently_relaxed():
    centers=np.array([[0.,1.],[0.,2.]])
    b=centers@NORMALS.T+.01
    p,_=fit(b,['inside']*2,np.zeros((1,2)),np.array([False]),np.array([.125]))
    assert p is None
