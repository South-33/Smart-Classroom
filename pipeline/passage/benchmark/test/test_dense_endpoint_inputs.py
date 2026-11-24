import numpy as np
import pytest
import torch

from pipeline.passage.benchmark.dense_endpoint_inputs import frame_inputs, frame_targets, pad_camera
from pipeline.passage.benchmark.mask_observations import pack


def sample():
    mask=pack(np.ones((4,4),dtype=bool))
    return dict(rows=[dict(role="inside",source_frame=i,timestamp_ms=i*125) for i in range(3)]
                     +[dict(role="outside",source_frame=0,timestamp_ms=0)],
                offsets=np.array([0,3,3,4,5]),shape=np.array([4,4]),masks=np.stack([mask]*5),
                boxes=np.zeros((5,4),np.float32),confidence=np.arange(5,dtype=np.float32)/5)


def endpoint(actor, indices, label=1, time=0):
    return dict(role="inside",actor=actor,label=label,time=time,owner_index=indices[0],indices=indices)


def test_frame_inputs_keep_empty_frames_and_duplicate_mass():
    x=frame_inputs(sample())
    assert set(x)=={"features","offsets","timestamps_ms","roles"}
    assert x["features"].shape==(5,19)
    assert x["offsets"].tolist()==[0,3,3,4,5]
    p,v,t=pad_camera(x,"inside")
    assert p.shape==(3,3,19)
    assert v.sum(1).tolist()==[3,0,1]
    assert torch.equal(p[v],x["features"][:4])
    assert t.tolist()==[0,125,250]
    # Two simultaneous distinct endpoints, with duplicate masks for one.
    y=frame_targets(x,dict(targets=[endpoint("a",[0,1]),endpoint("b",[2])]))
    assert y.tolist()==[[2,0],[0,0],[0,0],[0,0]]


@pytest.mark.parametrize("targets",[
    [endpoint("a",[0,3])],
    [endpoint("a",[0,0])],
    [endpoint("a",[0]),endpoint("a",[1])],
    [endpoint("a",[0]),endpoint("b",[0])],
    [endpoint("a",[0],time=125)],
    [endpoint("a",[9])],
])
def test_reject_inconsistent_target_indices(targets):
    with pytest.raises(ValueError):
        frame_targets(frame_inputs(sample()),dict(targets=targets))


def test_empty_camera_has_no_fake_observations():
    d=sample()
    d["rows"]=d["rows"][:1]
    d["offsets"]=np.array([0,0])
    for k in ("masks","boxes","confidence"):d[k]=d[k][:0]
    x=frame_inputs(d)
    p,v,t=pad_camera(x,"inside")
    assert p.shape==(1,0,19) and v.shape==(1,0)
    assert t.tolist()==[0]
    assert frame_targets(x,dict(targets=[])).tolist()==[[0,0]]
