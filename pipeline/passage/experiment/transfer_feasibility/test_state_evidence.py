import pytest
import numpy as np

from pipeline.passage.experiment.transfer_feasibility.state_evidence import (
    observation, supervision, read, write,
)


def example():
    b=dict(key=['test','negative'],fps=16,frames=4)
    o=dict(schema=1,binding=b,rows=[dict(index=0,camera_role='inside',frame_index=1)],
           positions=[[.2,.1]],selected=[True])
    a=dict(schema=1,binding=dict(b),credits=[['a',1.]],targets=[[.3,-.1]],
           canonical=[True],ids=[0],exact=[[.3,-.1]],truth=[])
    return o,a


def test_separate_state_and_supervision(tmp_path):
    o,a=example()
    p=tmp_path/'observed.json';q=tmp_path/'supervision.json'
    h=write(p,o);g=write(q,a)
    assert read(p,h)==o and read(q,g)==a
    assert 'credits' not in o and 'truth' not in o
    rows,pos,selected,dt=observation(o)
    assert len(rows)==1 and np.array_equal(pos,[[.2,.1]]) and selected[0] and dt==62.5
    ids,exact,side,*_=supervision(o,a)
    assert ids==[0] and np.array_equal(exact[0],[.3,-.1]) and side==['outside']
    with pytest.raises(FileExistsError):write(p,o)
    p.write_bytes(p.read_bytes()+b' ')
    with pytest.raises(ValueError,match='digest'):read(p,h)


def test_misaligned_supervision_fails():
    o,a=example();a['binding']['key']=['another','negative']
    with pytest.raises(ValueError,match='binding'):supervision(o,a)
    o,a=example();a['exact']=[[.2,.3]]
    with pytest.raises(ValueError,match='extent'):supervision(o,a)
    o,a=example();o['rows'][0]['frame_index']=2
    with pytest.raises(ValueError,match='extent'):observation(o)
