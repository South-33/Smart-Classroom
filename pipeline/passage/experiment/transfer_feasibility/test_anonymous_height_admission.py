import numpy as np
import pytest

from pipeline.passage.experiment.transfer_feasibility import (
    anonymous_height_admission as admission, ground_region_capacity as region,
)


def test_union_has_no_owner_order_or_duplicate_pixels():
    a=np.array([2,4]);b=np.array([1,3]);z=np.zeros((2,3))
    hits={('inside',0,'a'):(a,z),('inside',0,'b'):(b,z+1)}
    p,h=admission.union_hits(hits)['inside',0]
    assert p.tolist()==[1,2,3,4]
    assert h[:,2].tolist()==[1,0,1,0]
    hits['inside',0,'b']=(a,z)
    with pytest.raises(ValueError,match='overlap'):admission.union_hits(hits)


def test_simultaneous_overlap_is_compatible_with_distinct_owners():
    rows=[dict(index=i,frame_index=0,camera_role='inside') for i in range(3)]
    bounds=np.array([[0,0],[.1,0],[2,0]])@region.NORMALS.T+.1
    records=[dict(bounds=b,nonempty=True) for b in bounds]
    report,_=admission.duplicate_audit(rows,records,[('a',1),('b',1),('a',1)])
    assert report['same_view_distinct']['possible']==1
    assert report['same_view_same_owner']['possible']==0
