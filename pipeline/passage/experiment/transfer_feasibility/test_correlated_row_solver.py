import numpy as np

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
