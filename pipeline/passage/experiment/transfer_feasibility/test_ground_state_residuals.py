import numpy as np

from pipeline.passage.experiment.transfer_feasibility.ground_state_residuals import decompose, displacement


def test_bias_and_displacement_controls():
    ids=[0,1,2,3]
    rows=[dict(frame_index=i,camera_role='inside' if i<3 else 'outside') for i in ids]
    credits=[('a',1.)]*4
    exact={i:np.asarray([i*.05,1.]) for i in ids}
    pred=np.stack([exact[i]+[.3,.1] for i in ids])
    pred[1,0]+=.3
    pred[3,0]-=.4
    bias,centered,e=decompose(ids,rows,credits,exact,pred)
    assert np.isclose(e['total'],e['bias']+e['centered'])
    assert np.allclose(bias[0]-exact[0],[.4,.1])
    assert np.allclose(centered[3],exact[3])
    d=displacement(ids,rows,credits,exact,pred,62.5)
    assert d['same_view']['pairs']==2 and d['same_view']['speed_rejected']==2
    assert d['cross_view']['pairs']==1 and d['cross_view']['speed_rejected']==1
