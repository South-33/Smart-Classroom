import json

import numpy as np
import pytest

from pipeline.passage.experiment.contact_stepping.style_source_screen import (
    heading, pair_distance, return_candidates, scaled_path, walk_candidates, yaw_matrix,
)
from pipeline.passage.training.classroom_scene import reference_classroom


def test_native_scale_checks_shape_not_just_endpoints():
    source=np.array([[0.,0.],[.3,.4],[.5,1.]])
    target=source*.92+[2.,-1.]
    fit=scaled_path(source,target)
    assert fit['scale']==pytest.approx(.92)
    assert fit['max_error_m']<1e-12
    target[1,0]+=.1
    assert scaled_path(source,target)['max_error_m']>.01
    stationary=np.zeros((3,2))
    with pytest.raises(ValueError):
        scaled_path(stationary,stationary)
    assert scaled_path(stationary,stationary+3,.92)['max_error_m']==0


def test_rigid_heading_and_swept_pair_distance():
    assert np.allclose(np.array([1.,0.])@yaw_matrix(90),[0.,1.])
    h=heading(np.array([[0.,0.,0.,1.],[0.,1.,0.,0.]]))
    assert np.allclose(h[0],-h[1])
    assert pair_distance(np.array([[-1.,0.],[1.,0.]]),np.array([[1.,0.],[-1.,0.]]))==0


def test_matched_return_requires_actual_body_reversal():
    scene,_=reference_classroom()
    t=np.linspace(-1.5,1.5,181)
    path=np.c_[.25*t,.95*t*t/1.5]
    heads=np.c_[np.zeros(len(t)),np.where(t<0,-1.,1.)]
    rows=return_candidates(path,heads,scene)
    json.dumps(rows,allow_nan=False)
    passed=[r for r in rows if r['passed']]
    assert passed
    assert [len(a['events']) for a in passed[0]['arms']]==[2,2,0]
    assert not any(r['passed'] for r in return_candidates(path,np.tile([0.,1.],(len(t),1)),scene))


def test_close_walkers_and_counterflow_share_disjoint_crops():
    scene,_=reference_classroom()
    root=np.c_[np.zeros(421),np.arange(421)*.75/60]
    result=walk_candidates(root,scene)['selected']
    assert result['first'][1]<result['second'][0]
    close=result['arms']['close']; opposite=result['arms']['counterflow']
    assert close['pair_clearance_m']>=.4 and opposite['pair_clearance_m']>=.4
    events=[a['events'][0] for a in close['actors']]
    assert events[1]['time_s']-events[0]['time_s']==pytest.approx(.25)
    assert [a['events'][0]['direction'] for a in opposite['actors']]==['entry','exit']
