import numpy as np

from pipeline.passage.experiment.bearing_history.probe import assign, fit_path


def history(times, origin, x, speed, clipped=False):
    result=[]
    for t in times:
        d=np.array([x-origin[0],speed*t-origin[1]])
        d=d/np.linalg.norm(d)
        result.append((t,*origin,*d,clipped))
    return result


def test_shared_path_recovery_and_clipping():
    a=history([-1.,-.75,-.5],(3.,.1),2.,1.2)
    b=history([.5,.75,1.],(3.01,.2),2.,1.2)
    wrong=history([.5,.75,1.],(3.01,.2),2.7,.9)
    result=fit_path(a,b,(1.8,2.8),True)
    assert result['rms_m']<1e-10
    assert abs(result['x_m']-2.)<1e-8
    assert fit_path(a,wrong,(1.8,2.8),True)['rms_m']>result['rms_m']
    assert fit_path(a,history([.5,.75,1.],(3.01,.2),2.,1.2,True),(1.8,2.8),True) is None


def test_assignment_preserves_cardinality():
    assert assign(4,{(0,2):.01,(0,3):.4,(1,2):.3})=={(0,3),(1,2)}
