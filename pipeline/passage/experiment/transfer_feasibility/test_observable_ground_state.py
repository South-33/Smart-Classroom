import numpy as np

from pipeline.passage.benchmark.mask_observations import pack
from pipeline.passage.experiment.transfer_feasibility.observable_ground_state import (
    describe, temporal_features, exact_admission, measurement,
)


def test_mask_features_require_only_observed_geometry():
    m=np.zeros((24,32),bool)
    m[2:20,5:16]=True
    data=dict(shape=m.shape,masks=np.stack([pack(m)]),
              boxes=np.array([[5,2,16,20]],np.float32),confidence=np.array([.8]))
    rows=[dict(index=0,camera_role='inside',frame_index=0)]
    cameras={'inside':dict(origin=[1,2,3],forward=[0,1,0],hfov_deg=100)}
    x=describe(data,rows,cameras)
    assert x.shape==(1,289)
    assert np.isfinite(x).all()
    assert np.isclose(x[0,-64:].mean(),1.)
    assert np.isclose(x[0,-256:-64].mean(),m.mean())


def test_temporal_context_never_links_unrelated_resources():
    x=np.arange(12,dtype=np.float32).reshape(6,2)
    rows=[dict(frame_index=t) for t in (0,1,2,3,4,20)]
    f=temporal_features(x,rows,[[0,1,2,3,4],[5]])
    assert np.array_equal(f[:,:2],x)
    assert np.array_equal(f[0,-3:-1],x[4])
    assert f[0,-1]==.5
    assert not f[5,2:].any()


def test_admission_and_measurement_errors_are_distinct():
    rows=[dict(frame_index=t) for t in (0,0,1,2)]
    y=np.array([[1,1],[1,1],[1,-1],[0,0]],np.float32)
    admit=np.array([True,True,True,False])
    assert exact_admission(rows,y,admit)==[0,2]
    p=y.copy();p[2,1]=1
    m=measurement(p,y,admit,np.array([True,False,True,True]))
    assert m['side_errors']==1
    assert (m['admission_tp'],m['admission_fp'],m['admission_fn'])==(2,1,1)
