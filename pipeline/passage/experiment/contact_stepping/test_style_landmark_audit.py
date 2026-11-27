import numpy as np

from pipeline.passage.experiment.contact_stepping.style_landmark_audit import compare, multiply, rotate


def test_rotation_composition():
    q=np.array([0.,0.,2**-.5,2**-.5]);v=np.array([1.,0.,0.])
    assert np.allclose(rotate(q,v),[0,1,0])
    assert np.allclose(rotate(multiply(q,q),v),[-1,0,0])


def test_landmark_motion_ignores_constant_height_difference():
    t=np.arange(4)/60;a=np.zeros((4,3));b=a+np.array([0,0,.05])
    r=compare(a,b,t,1.)
    assert r['source_stationary_intervals']==3
    assert r['target_fast_on_source_stationary']==0
    b[:,0]=t*.3
    assert compare(a,b,t,1.)['target_fast_on_source_stationary']==3
