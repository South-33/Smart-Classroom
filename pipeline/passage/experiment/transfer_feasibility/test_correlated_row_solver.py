import numpy as np
import pytest

from pipeline.passage.experiment.transfer_feasibility import correlated_row_solver as solver
from pipeline.passage.experiment.transfer_feasibility.correlated_row_solver import fit
from pipeline.passage.experiment.transfer_feasibility.correlated_row_motion import fit as original
from pipeline.passage.experiment.transfer_feasibility.full_row_continuity import row_geometry
from pipeline.passage.experiment.transfer_feasibility.ground_region_capacity import NORMALS


def test_same_quadratic_cost_and_physical_bounds():
    points=np.array([[0.,.2],[.2,.2],[.4,.2]])
    geometry=row_geometry(points@NORMALS.T+.02,['inside']*3)
    target=np.array([[.1,0.],[.1,0.]])
    args=(geometry,target,np.full(2,100.),np.full(2,.25),np.full((2,1),.1),.1)
    prior=original(*args);r=fit(*args)
    assert prior['strict'] and r['strict']
    assert r['motion_lower']<=prior['motion_cost']+1e-7
    assert prior['motion_lower']<=r['motion_cost']+1e-7
    assert r['bound_gap']<=.001 and r['violation']<=1e-8


def test_missing_observation_and_unreachable_path():
    geometry=row_geometry(np.array([[0.,.2],[.1,.2]])@NORMALS.T+.01,['inside']*2)
    r=fit(geometry,np.zeros((1,2)),np.zeros(1),np.array([.2]),np.zeros((1,1)),.1)
    assert r['strict'] and r['motion_cost']==r['motion_lower']==0.
    r=fit(geometry,np.zeros((1,2)),np.zeros(1),np.array([.01]),np.zeros((1,1)),.1)
    assert r['reason']=='outer_empty'


@pytest.mark.parametrize('scored,margin,refined',[
    (True,.1,False),(True,None,False),(True,-.01,True),(False,None,True),
])
def test_certificate_not_truth_selects_refinement(monkeypatch,scored,margin,refined):
    calls=[]
    def evaluate(item,scale,coupled,*,bound_gap=solver.BOUND_GAP):
        calls.append(bound_gap)
        return dict(unresolved_paths=0 if scored or len(calls)>1 else 1,
                    paths=[dict(iterations=10)])
    def settle(result,cal,e):
        # Deliberately incorrect truth partition: a certified wrong result is
        # still a valid scientific rejection, never grounds for a retry.
        return dict(scored=scored or len(calls)>1,margin=margin if len(calls)==1 else .2,
                    exact_partition=False)
    monkeypatch.setattr(solver,'evaluate',evaluate)
    monkeypatch.setattr(solver.pc,'settle',settle)
    _,score,info=solver.settle_certified(dict(e={}),{}, {},False)
    assert info['refined']==refined
    assert calls==([.05,solver.BOUND_GAP] if refined else [.05])
    assert not score['exact_partition']
