import numpy as np

from pipeline.passage.experiment.transfer_feasibility.correlated_row_motion import MotionLoss, fit
from pipeline.passage.experiment.transfer_feasibility.full_row_continuity import row_geometry
from pipeline.passage.experiment.transfer_feasibility.ground_region_capacity import NORMALS


def test_prox_matches_eliminated_objective_gradient():
    target=np.array([[.1,0.],[.2,.1],[0.,0.]])
    weights=np.array([4.,8.,0.])
    design=np.array([[.1,0.],[.05,.05],[0.,0.]])
    loss=MotionLoss(target,weights,design,.2)
    v=np.array([[.2,.3],[.1,.2],[.4,.5]])
    q=loss.prox(v)
    value,g=loss.value_gradient(q)
    assert value>=0.
    assert np.allclose(g+loss.scale*(q-v),0.,atol=1e-12)
    assert np.array_equal(q[-1],v[-1])


def test_shared_bias_discounts_repeated_coherent_error():
    n=20;target=np.tile([.1,0.],(n,1));q=np.zeros_like(target)
    loss=MotionLoss(target,np.full(n,100.),np.full((n,1),.1),1.)
    independent=MotionLoss(target,np.full(n,100.),np.zeros((n,1)),1.)
    assert loss.value_gradient(q)[0]<independent.value_gradient(q)[0]/10


def test_joint_fit_feasible_upper_and_dual_lower():
    points=np.array([[0.,.2],[.2,.2],[.4,.2]])
    geometry=row_geometry(points@NORMALS.T+.02,['inside']*3)
    target=np.array([[.1,0.],[.1,0.]])
    r=fit(geometry,target,np.full(2,100.),np.full(2,.25),np.full((2,1),.1),.1)
    assert r['strict']
    assert 0.<r['motion_lower']<=r['motion_cost']
    assert r['motion_cost']-r['motion_lower']<1e-3
