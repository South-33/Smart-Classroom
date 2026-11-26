import json
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline.passage.experiment.transfer_feasibility import (
    flow_scale_cache as cache, relative_ground_motion as relative,
)


def test_unit_fit_matches_depth_scaled_fit():
    cal=relative.basis(dict(origin=[0,0,1.6],forward=[.1,1.,-.05],hfov_deg=100.),(100,160))
    rng=np.random.default_rng(42)
    p=rng.uniform([20,20],[100,70],(80,2))
    q=p+rng.normal([2.,-1.],.4,p.shape)
    a=np.ones((10,10),bool);b=a.copy()
    f=(p,q);g=(q,p)
    fraction,unit=cache.unit_measurement(a,b,f,g,cal)
    assert fraction==[.8,.8]
    for da,db in ((.1,.2),(1.,1.),(3.,8.),(16.,.01)):
        expected=relative.bidirectional(a,b,f,g,cal,da,db)
        actual=cache.scale_value(unit,da,db,cal[-1])
        assert expected['support']==actual['support']
        assert np.allclose(expected['delta'],actual['delta'],rtol=0,atol=1e-12)
        assert np.allclose([expected['condition'],expected['cycle_m']],
                           [actual['condition'],actual['cycle_m']],rtol=0,atol=1e-12)


def test_missing_and_out_of_domain_depth():
    assert cache.scale_value(None,1.,1.,100.) is None
    unit=dict(forward=[0,1],backward=[0,-1],condition=1.,support=[20,20])
    assert cache.scale_value(unit,0.,1.,100.) is None
    with pytest.raises(ValueError,match='domain'):cache.scale_value(unit,1e-14,1.,100.)


def test_context_json_roundtrip():
    scene=SimpleNamespace(source=SimpleNamespace(source_sha256='source'))
    data=dict(binding='observations',shape=np.array([100,160],dtype=np.int64))
    rows=[dict(index=0,camera_role='inside',frame_index=0)]
    context=cache.context(scene,data,rows,{},62.5)
    assert json.loads(json.dumps(context))==context
