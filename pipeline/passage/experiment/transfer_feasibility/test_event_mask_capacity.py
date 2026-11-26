import numpy as np
import pytest

from pipeline.passage.experiment.transfer_feasibility.event_mask_capacity import (
    alternatives, augmented, gap_audit,
)


def test_alternatives_keep_credited_resources_and_exclusive_assignment():
    record = dict(targets=[1,2,3], existing={'1':[7], '2':[7,8], '3':[8,9]},
                  witness={'1':[7,10], '2':[7,8], '3':[8,9,10]},
                  selected_ids=[7,8,10], raw_ids=[7,8,9,10])
    out = alternatives(record, ['a','b','c','d'], {7:'a',11:'b'})
    for a in out.values():
        assert 1 not in a and 7 not in a.values()
        assert len(a)==len(set(a.values()))
    assert out['raw_stock']=={2:8,3:9}
    assert out['selected_fit']=={2:8,3:10}


def test_augmentation_keeps_old_credit_and_replaces_only_null():
    data = dict(rows=[{},{}],offsets=np.array([0,2,2]),masks=np.zeros((2,9600),np.uint8),
                boxes=np.zeros((2,4),np.float32),confidence=np.array([.9,.5]))
    credits = [('a',.8),(None,0)]
    a=dict(mask=np.ones(9600,np.uint8),box=np.ones(4),confidence=.1,credit=('b',.9),replace=1)
    b=dict(a,replace=None,credit=('c',.9))
    new,c=augmented(data,credits,{0:[a],1:[b]})
    assert new['offsets'].tolist()==[0,2,3]
    assert c==[('a',.8),('b',.9),('c',.9)]
    assert np.array_equal(new['masks'][0],data['masks'][0])
    with pytest.raises(ValueError,match='protected'):
        augmented(data,credits,{0:[dict(a,replace=0)]})


def test_gap_clock_and_geometry_are_independent():
    rows=[dict(index=i,camera_role='inside',frame_index=t) for i,t in enumerate([5,7,9])]
    credits=[('a',.9)]*3
    gap=dict(role='inside',owner='a',break_=dict(ticks=[5,9]))
    g=gap_audit(rows,[[0,1,2]],credits,[[0],[1,2]],gap,62.5)
    assert g['max_gap_ms']==125 and g['short_connected'] and not g['geometry_connected']
