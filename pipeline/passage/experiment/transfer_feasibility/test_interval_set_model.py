from types import SimpleNamespace
import pytest
import torch

from pipeline.passage.experiment.transfer_feasibility.interval_set_model import (
    feasible_sets, positive_sets, padded, set_scores, features,
)
from pipeline.passage.experiment.transfer_feasibility.interval_path_capacity import LocalPath, candidates


def test_exact_sets_null_conflicts_and_latent_assignment_dedup():
    p=[SimpleNamespace(capacity=frozenset(x)) for x in ((1,),(1,2),(3,))]
    sets=feasible_sets(p)
    assert set(sets)=={(),(0,),(1,),(2,),(0,2),(1,2)}
    assert positive_sets({0:[0,1,2],1:[0,1,2]},p)==({(0,2),(1,2)},2)
    assert positive_sets({},p)==({()},0)
    with pytest.raises(OverflowError):
        feasible_sets(p,limit=5)


def test_exact_partition_and_gradient():
    z=torch.tensor([1.,-2.,3.],requires_grad=True)
    sets=[(),(0,),(1,),(0,2)]
    scores=set_scores(z,padded(sets,3))
    assert scores.tolist()==[0.,1.,-2.,4.]
    loss=torch.logsumexp(scores,0)-torch.logsumexp(scores[2:],0)
    loss.backward()
    assert torch.isfinite(z.grad).all()


def test_features_anonymous_shape_and_missing_rows():
    a=LocalPath('outside','track',({'frame_index':0,'bbox':[0,0,10,10],'detection_confidence':.4},),(0,))
    b=LocalPath('inside','detector',({'frame_index':3,'bbox':[0,0,10,10],'confidence':.1},),(1,))
    x=features((a,b),candidates((a,b)),{'outside':(320,240),'inside':(320,240)})
    assert x.shape==(1,148)
    assert features((),[],{}).shape==(0,148)
