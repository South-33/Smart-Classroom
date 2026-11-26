import numpy as np
import pytest

from pipeline.passage.benchmark.mask_observations import pack, unpack
from pipeline.passage.experiment.transfer_feasibility.motion_groups import cost
from pipeline.passage.experiment.transfer_feasibility.native_continuation_graph import temporal_graph
from pipeline.passage.experiment.transfer_feasibility.short_mask_graph import packed_costs, histories


@pytest.mark.parametrize('shape', [(8,8),(9,13),(240,320)])
def test_exact_short_costs_include_ties_rejections_and_camera_boundaries(shape):
    rng=np.random.default_rng(9)
    rows=[dict(index=i,camera_role=r,frame_index=t) for i,(r,t) in enumerate(
        [('inside',0),('inside',0),('inside',1),('inside',2),
         ('inside',3),('inside',5),('inside',5),('outside',0),('outside',1)])]
    masks=rng.random((len(rows),*shape))>.6
    masks[1]=masks[0]
    masks[2]=masks[0]
    boxes=np.array([[.1,0,6,7],[.1,0,6,7],[.1,0,6,7],[0,1,7,8],
                    [40,40,50,50],[2,2,3,3],[0,1,7,8],[0,0,7,7],[0,0,7,7]],
                   dtype=np.float32)
    data=dict(masks=np.stack([pack(m) for m in masks]),boxes=boxes,shape=shape)
    expected={(i,j):(g,cost([(i,0)],j,0,[[b] for b in boxes],
                            [[unpack(m,shape)] for m in data['masks']],
                            [r['frame_index']*62.5 for r in rows]))
              for (i,j),g in temporal_graph(rows,62.5).items() if g<=300}
    actual=packed_costs(data,rows,62.5)
    assert actual==expected
    assert (0,1) not in actual and (0,7) not in actual and (0,5) not in actual
    assert actual[0,2][1]==actual[1,2][1]
    assert actual[3,4][1]==1000.
    assert histories(rows,actual,[[i] for i in range(len(rows))])==histories(
        rows,expected,[[i] for i in range(len(rows))])


def test_reject_wrong_padding_and_nonmonotone_clock():
    rows=[dict(index=i,camera_role='inside',frame_index=i) for i in range(2)]
    data=dict(masks=np.array([[1,128],[1,0]],np.uint8),boxes=np.zeros((2,4),np.float32),shape=(3,3))
    with pytest.raises(ValueError,match='padding'):
        packed_costs(data,rows,62.5)
    data['masks'][0,-1]=0
    rows[0]['frame_index']=2
    with pytest.raises(ValueError,match='nonmonotone'):
        packed_costs(data,rows,62.5)
