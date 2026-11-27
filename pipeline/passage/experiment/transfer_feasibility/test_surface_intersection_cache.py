import numpy as np
import pytest

from pipeline.passage.experiment.transfer_feasibility import surface_intersection_cache as c
from pipeline.passage.training.source_binding import sha256_file


def test_bound_cache_roundtrip_and_context_guard(tmp_path):
    p=tmp_path/'cache.npz';b=dict(shape=[2,4],rows=2,scope='privileged')
    arrays=(np.array([0,2,2],np.int64),np.array([3,0],np.int32),np.array([1,4],np.int32),np.ones((2,3),np.float32))
    c.write(p,b,arrays);h=sha256_file(p)
    assert all(np.array_equal(a,z) for a,z in zip(arrays,c.read(p,h,b),strict=True))
    with pytest.raises(ValueError,match='context'):
        c.read(p,h,dict(b,scope='observable'))
    with pytest.raises(ValueError,match='digest'):
        c.read(p,'wrong',b)


def test_cache_rejects_duplicate_pixels_and_changed_geometry(tmp_path):
    p=tmp_path/'cache.npz';b=dict(shape=[2,4],rows=1)
    c.write(p,b,(np.array([0,2],np.int64),np.array([2],np.int32),np.array([1,1],np.int32),np.ones((2,3),np.float32)))
    with pytest.raises(ValueError,match='pixel order'):
        c.read(p,sha256_file(p),b)
    with pytest.raises(ValueError,match='replay differs'):
        c.compare([dict(row=0,hits=1)],[dict(row=0,hits=2)])


def test_historical_geometry_excludes_only_later_audit_fields():
    r=dict(row=0,pixels=3,hits=2,bounds=[1.],area=.5,nonempty=True)
    assert c.historical_geometry([dict(r,credit=.9,side='inside')])==[r]
    with pytest.raises(KeyError):
        c.historical_geometry([dict(row=0)])


def test_invalid_metadata_cannot_publish_a_partial_cache(tmp_path):
    p=tmp_path/'cache.npz';arrays=(np.array([0],np.int64),np.empty(0,np.int32),np.empty(0,np.int32),np.empty((0,3),np.float32))
    with pytest.raises(TypeError):
        c.write(p,dict(shape=[np.int64(2),4]),arrays)
    assert not list(tmp_path.iterdir())
