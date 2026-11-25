import numpy as np
import pytest

from pipeline.passage.experiment.transfer_feasibility.edge_visibility_preflight import mask_stats, support


def test_visible_mask_counts_only_horizontal_edges():
    a=np.zeros((4,5),np.uint8); a[0,2]=255; a[1:3,0]=255
    assert mask_stats(a)=={'area':3,'left':2,'right':0}
    a[0,0]=7
    with pytest.raises(ValueError,match='binary'):
        mask_stats(a)


def test_motion_support_requires_same_role_same_edge_adjacent_in_band():
    rows=[dict(tick=t,role=role,in_band=True,area=1,left=int(t==1),right=int(t==2))
          for t in (1,2) for role in ('inside','outside')]
    assert not support(rows,[1,2])['adjacent_same_edge']
    rows[2]['left']=1
    assert support(rows,[1,2])['adjacent_same_edge']
    rows[2]['in_band']=False; rows[3]['in_band']=False
    assert not support(rows,[1,2])['adjacent_same_edge']
    with pytest.raises(ValueError,match='incomplete'):
        support(rows[:-1],[1,2])
