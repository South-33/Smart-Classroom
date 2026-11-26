import numpy as np
import torch

from pipeline.passage.experiment.transfer_feasibility.spatial_ownership import (
    ARMS, LEVELS, PIXEL, QUERY, SAMPLES, OwnershipHead, group_sample,
    query_vectors, native_field, pixel_vectors, loss_for, irreversible,
)


def test_pixel_groups_balance_owner_competitor_background():
    truth = np.zeros((2,10,10),bool)
    truth[0,2:4,2:4] = True
    truth[1,4:6,2:4] = True
    xy,label,w = group_sample(truth,0,(0,0,10,10),np.random.default_rng(3))
    assert len(xy)==SAMPLES
    assert np.isclose(w[label==1].sum(),.5)
    assert np.isclose(w[32:64].sum(),.25)
    assert np.isclose(w[64:].sum(),.25)
    assert (truth[0,xy[label==1,1],xy[label==1,0]]).all()
    assert np.all(w[4:32]==0)
    _,label,w = group_sample(truth,None,(7,7,10,10),np.random.default_rng(4))
    assert not label.any() and np.isclose(w.sum(),1)


def test_query_geometry_and_pixel_features():
    feats = [torch.randn(c,h,w) for c,h,w,_ in LEVELS]
    raw = torch.zeros(6300,37)
    raw[:,:4] = torch.tensor([80.,100.,40.,50.])
    raw[:,4:] = torch.randn(6300,33)
    ids = torch.tensor([0,4800,6000])
    q,a,s = query_vectors(feats,raw,ids)
    assert q.shape==(3,QUERY)
    assert a.tolist()==[[4.,4.],[8.,8.],[16.,16.]]
    proto = torch.randn(32,120,160)
    field = native_field(proto)
    xy = torch.tensor([[40,50],[41,51]])
    p = pixel_vectors(field,xy,raw[0],a[0],s[0])
    assert p.shape==(2,PIXEL)
    assert torch.equal(p[0,:64],field[:,50,40])
    assert torch.equal(p[0,64:66],torch.zeros(2))


def test_both_heads_zero_residual_then_conditioned_gradient():
    torch.manual_seed(7)
    b = dict(query=torch.randn(2,QUERY),pixel=torch.randn(2,SAMPLES,PIXEL),
             base=torch.randn(2,SAMPLES),label=torch.zeros(2,SAMPLES),
             weight=torch.full((2,SAMPLES),1/SAMPLES),target_weight=torch.ones(2))
    b['label'][:,:10]=1
    for arm in ARMS:
        h = OwnershipHead(arm)
        assert torch.equal(h(b['query'],b['pixel'],b['base']),b['base'])
        opt = torch.optim.AdamW(h.parameters(),lr=.001)
        loss_for(h,b).backward()
        opt.step(); opt.zero_grad(set_to_none=True)
        loss_for(h,b).backward()
        assert h.query[0].weight.grad.abs().sum()>0
        if arm=='spatial':
            assert h.pixel.weight.grad.abs().sum()>0


def test_irreversible_counts_use_full_fold_limits():
    summary = {'spatial':dict(counts=dict(unmatched=11,merges=3),negative=dict(unmatched=4))}
    limits = dict(unmatched=10,duplicates=1,merges=3,empty_fp=0)
    failed = irreversible(summary,'spatial',limits,4)
    assert failed==dict(unmatched=True,duplicates=False,merges=False,empty_fp=False,dense_negative=False)
