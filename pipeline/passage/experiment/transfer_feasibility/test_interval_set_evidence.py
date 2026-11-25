from types import SimpleNamespace
from itertools import combinations
import pytest
import torch

from pipeline.passage.experiment.transfer_feasibility.interval_set_evidence import (
    ConflictRecurrence, LogPartition, positive_sets, padded, set_scores, features,
)
from pipeline.passage.experiment.transfer_feasibility.interval_path_capacity import LocalPath, candidates


def test_exact_sets_null_conflicts_and_latent_assignment_dedup():
    p=[SimpleNamespace(capacity=frozenset(x)) for x in ((1,),(1,2),(3,))]
    graph=ConflictRecurrence(p)
    assert graph.count==6 and graph.max_events==2
    assert graph.map(torch.zeros(3).numpy())==()
    assert positive_sets({0:[0,1,2],1:[0,1,2]},p)==({(0,2),(1,2)},2)
    assert positive_sets({},p)==({()},0)
    with pytest.raises(OverflowError):
        ConflictRecurrence(p,limit=2)


def test_exact_partition_and_gradient():
    z=torch.tensor([1.,-2.,3.],requires_grad=True)
    sets=[(),(0,),(1,),(0,2)]
    scores=set_scores(z,padded(sets,3))
    assert scores.tolist()==[0.,1.,-2.,4.]
    loss=torch.logsumexp(scores,0)-torch.logsumexp(scores[2:],0)
    loss.backward()
    assert torch.isfinite(z.grad).all()


def test_recurrence_matches_enumerated_partition_gradient_and_map():
    p=[SimpleNamespace(capacity=frozenset(x)) for x in ((1,),(1,2),(3,),(2,3),(4,),(5,))]
    sets=[s for k in range(len(p)+1) for s in combinations(range(len(p)),k)
          if all(p[i].capacity.isdisjoint(p[j].capacity) for i,j in combinations(s,2))]
    graph=ConflictRecurrence(p)
    assert graph.count==len(sets) and graph.max_events==max(map(len,sets))
    z=torch.tensor([1.,-2.,.3,2.,.7,-.4],dtype=torch.float64,requires_grad=True)
    scores=set_scores(z,padded(sets,len(p)))
    expected=torch.logsumexp(scores,0); actual=LogPartition.apply(z,graph)
    assert torch.allclose(actual,expected,atol=1e-12)
    assert torch.allclose(torch.autograd.grad(actual,z)[0],torch.autograd.grad(expected,z)[0],atol=1e-12)
    assert graph.map(z.detach().numpy())==sets[int(scores.argmax())]
    empty=ConflictRecurrence([])
    assert empty.count==1 and empty.map([])==()
    v=torch.empty(0,requires_grad=True)
    LogPartition.apply(v,empty).backward(); assert v.grad.numel()==0


def test_features_anonymous_shape_and_missing_rows():
    a=LocalPath('outside','track',({'frame_index':0,'bbox':[0,0,10,10],'detection_confidence':.4},),(0,))
    b=LocalPath('inside','detector',({'frame_index':3,'bbox':[0,0,10,10],'confidence':.1},),(1,))
    x=features((a,b),candidates((a,b)),{'outside':(320,240),'inside':(320,240)})
    assert x.shape==(1,148)
    assert features((),[],{}).shape==(0,148)
