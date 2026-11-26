import numpy as np
import torch
from ultralytics.utils.tal import TaskAlignedAssigner

from pipeline.passage.experiment.transfer_feasibility.crowded_assignment import grid, reserve, stock


def test_grid_matches_native_rectangular_head_order():
    p=grid()
    assert p.shape==(6300,2)
    assert p[0].tolist()==[4.,4.]
    assert p[79].tolist()==[636.,4.]
    assert p[4800].tolist()==[8.,8.]
    assert p[6000].tolist()==[16.,16.]


def test_reservation_uses_augmenting_paths_and_keeps_null_legal():
    eligible=np.array([[1,1,0],[1,0,1],[1,0,1],[0,0,0]],bool)
    owned=np.array([[1,0,0],[1,0,0],[0,0,1],[0,0,0]],bool)
    metric=np.array([[.9,.1,0],[.9,0,.2],[.5,0,.8],[0,0,0]])
    out=reserve(eligible,owned,metric)
    assert len(out)==len(set(out.values()))==3
    assert all(eligible[i,j] for i,j in out.items())
    assert 3 not in out


def test_stock_assignment_matches_distinct_boxes_and_reports_precompetition():
    masks=np.zeros((2,16,16),bool)
    masks[0,0:6,0:6]=True
    masks[1,10:16,10:16]=True
    points=torch.tensor([[4.,4.],[12.,12.],[24.,24.],[28.,28.]])
    c=np.array([[6,6,12,12,.9,0],[6,6,12,12,.8,0],
                [26,26,12,12,.9,0],[26,26,12,12,.8,0]],np.float32)
    a=TaskAlignedAssigner(topk=2,num_classes=1,alpha=.5,beta=6.,stride=[8,16,32])
    r=stock(c,masks,points,a)
    assert all(len(x)>0 for x in r['assigned'])
    assert not set(r['assigned'][0])&set(r['assigned'][1])
    assert all(r['weights'][x].max()>.1 for x in r['assigned'])
    assert r['pre'].shape==(2,4)
