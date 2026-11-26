import numpy as np
import pytest

from pipeline.passage.experiment.transfer_feasibility.material_map_capacity import (
    supports, qualified, read_maps,
)


def test_projection_aliased_occluder_and_nulls_are_not_material():
    a=np.ones(50,bool);b=np.ones(50,bool)
    m=np.array([[i,i,1 if i<8 else 2 if i<30 else 4] for i in range(50)],np.int32)
    r=supports(a,b,m,m)
    assert r['projection']==[(50,50),(50,50)]
    assert r['material']==[(8,50),(8,50)]
    assert qualified(r['projection']) and not qualified(r['material'])
    m[:10,2]=1
    assert qualified(supports(a,b,m,m)['material'])
    # An unmatched source pixel is not removed from the denominator.
    m[9,1:]=[-1,0]
    assert not qualified(supports(a,b,m,m)['material'])


def test_map_clock_and_invalid_projection(tmp_path):
    p=tmp_path/'map.npz'
    keys=np.array([[0,1],[1,0]],np.int32)
    offsets=np.array([0,2,3],np.int64)
    maps=np.array([[0,1,1],[2,-1,0],[1,0,1]],np.int32)
    np.savez(p,keys=keys,offsets=offsets,maps=maps)
    assert read_maps(p,2,3)[0,1].tolist()==maps[:2].tolist()
    maps[1,1]=2
    np.savez(p,keys=keys,offsets=offsets,maps=maps)
    with pytest.raises(ValueError,match='invalid directed map'):
        read_maps(p,2,3)
