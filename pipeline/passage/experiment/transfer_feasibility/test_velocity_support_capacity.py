import numpy as np

from pipeline.passage.experiment.transfer_feasibility import joint_state_dynamics as dynamics
from pipeline.passage.experiment.transfer_feasibility.velocity_support_capacity import masked_velocity


def test_masked_velocity_retains_prior_support_at_singleton_endpoint():
    rows=[dict(frame_index=i) for i in range(5)]
    v=np.array([.1,0.])
    lookup={(0,1):v,(1,2):v,(2,3):None,(3,4):None}
    assert np.allclose(masked_velocity(list(range(5)),lookup,rows,100.,4,True,True),[1.,0.])
    assert masked_velocity(list(range(5)),lookup,rows,100.,4,False,True) is None


def test_overspeed_edge_is_missing_not_clipped_or_filled():
    rows=[dict(frame_index=i) for i in range(4)]
    lookup={(0,1):np.array([.1,0.]),(1,2):np.array([.5,0.]),(2,3):np.array([.1,0.])}
    g=list(range(4))
    assert np.allclose(masked_velocity(g,lookup,rows,100.,3,True,True),[1.,0.])
    assert masked_velocity(g,lookup,rows,100.,3,True,False)[0]>2.
    p={i:np.array([x,0.]) for i,x in enumerate((0.,.1,.6,.7))}
    assert np.allclose(masked_velocity(g,lookup,rows,100.,3,True,False),
                       dynamics.velocity(g,rows,p,100.,True))
