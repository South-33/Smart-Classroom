import numpy as np

from pipeline.passage.experiment.transfer_feasibility.trajectory_alignment import align


def test_alignment_uses_all_absolute_observations_without_changing_motion():
    groups=[[0,1,2],[3]]
    exact={i:np.array([float(i),0.]) for i in range(4)}
    pred=np.array([[9.,0.],[1.,1.],[2.,1.],[4.,4.]])
    measured={(0,1):np.array([1.,0.]),(1,2):np.array([1.,0.])}
    median,n=align(groups,exact,pred,measured,'median')
    mean,_=align(groups,exact,pred,measured,'mean')
    assert n==0
    assert np.allclose(median[0],[0.,1.])
    assert np.allclose(mean[0],[3.,2/3])
    for p in (mean,median):
        assert np.allclose(p[2]-p[0],[2.,0.])
        assert np.allclose(p[3],pred[3])
