import numpy as np
import pytest

from pipeline.passage.experiment.transfer_feasibility.observable_clearance import samples,endpoints


def test_clearance_target_is_role_relative_and_absent_rows_are_excluded():
    x=np.zeros((1,3,2,39),np.float32); x[0,0,:,0]=1; x[0,1,1,0]=1
    features,target,indices,signed=samples(x,np.array([[.3,-.1,-1.]]))
    assert features.shape==(3,39)
    assert features[:,-1].tolist()==[0,1,1]
    assert target.tolist()==[True,False,False]
    assert signed.tolist()==[.3,-.3,.1]
    assert indices[1].tolist()==[0,0,1]


def test_endpoints_require_same_visible_support_and_clipping():
    x=np.zeros((1,3,2,39),np.float32); x[0,0,1,0]=1; x[0,2,0,0]=1
    scene=dict(x=x,actors=['a']); records=[[[1,0,0],'a',0],[[0,2,2],'a',1]]
    history=[dict(predicted=[[0.,0.,0.,1.,0.,False]]),dict(predicted=[[.25,0.,0.,1.,0.,False]])]
    assert endpoints(scene,records,history,[(0,1)])=={(0,0):(0,0,1),(1,-1):(0,2,0)}
    x[0,2,0,-4]=1
    with pytest.raises(ValueError,match='clipping'):
        endpoints(scene,records,history,[(0,1)])
