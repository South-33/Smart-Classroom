import numpy as np

from pipeline.passage.experiment.transfer_feasibility.mask_phase_estimation import local_pairs,fit,predict,describe


def test_pairs_require_intermediate_link_and_same_camera():
    frames=[('inside',0),('inside',2),('inside',4),('outside',2),('outside',4),('inside',8)]
    boxes=[[0,0,10,10]]*len(frames)
    assert list(local_pairs(frames,boxes))==[(0,2,[(0,1,2)])]


def test_fixed_ridge_and_retreat_phase_audit():
    x=np.repeat(np.eye(4),3,axis=0); y=np.repeat(np.arange(4),3)
    assert np.array_equal(predict(fit(x,y),x),y)
    a=dict(pivot_ms=1000,sign=1,retreat=True)
    assert describe([(2,1),(8,-1)],a)==dict(expected=True,ambiguous=False,same_direction=False)
    assert describe([(2,1),(8,1)],a)['same_direction']
