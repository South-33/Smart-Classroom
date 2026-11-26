import numpy as np

from pipeline.passage.experiment.transfer_feasibility import (
    ground_region_capacity as region, local_link_evidence as local,
)


def test_geometry_keeps_close_and_excludes_far():
    rows=[dict(index=i,camera_role='outside',frame_index=t) for i,t in enumerate([0,1,1])]
    bounds=np.array([[0.,0.],[.1,0.],[2.,0.]])@region.NORMALS.T+.02
    short,possible=local.candidates([0,1,2],rows,bounds,62.5)
    assert set(short)=={(0,1),(0,2)}
    assert set(possible)=={(0,1)}


def test_missing_competitor_and_earlier_slot_not_silently_skipped():
    def r(i,j,t,f,valid=True):
        return dict(edge=[i,j],gap_ms=t,fraction=[f,f],value={} if valid else None)
    a=[r(0,1,62.5,.9),r(0,2,62.5,.1,False),r(0,3,125.,1.)]
    assert local.reciprocal(a,'flow')==[]
    a[1]['value']={}
    assert local.reciprocal(a,'flow')==[(0,1)]
    assert local.reciprocal(a,'geometry')==[]
