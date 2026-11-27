import numpy as np
import pytest
import torch

from pipeline.passage.experiment.transfer_feasibility.cover_index import CoverIndex, tensor_scores


def test_order_scores_and_gradients():
    paths=[(0,),(1,),(2,),(0,1),(1,2),(0,1,2)]
    c=CoverIndex.build(3,paths,limit=10)
    expected=[((0,),(1,),(2,)),((0,),(1,2)),((0,1),(2,)),((0,1,2),)]
    assert [c.cover(i) for i in range(len(c.ids))]==expected
    v=torch.arange(6,dtype=torch.float64,requires_grad=True);idx,valid=c.tensors('cpu')
    actual=tensor_scores(v,idx,valid);reference=torch.stack([sum(v[paths.index(p)] for p in q) for q in expected])
    assert torch.equal(actual,reference) and np.array_equal(c.scores(v.detach().numpy()),reference.detach().numpy())
    assert torch.allclose(torch.autograd.grad(torch.logsumexp(actual,0),v)[0],torch.autograd.grad(torch.logsumexp(reference,0),v)[0])


def test_cap_and_missing_resources_fail_closed():
    with pytest.raises(ValueError,match='limit'):CoverIndex.build(2,[(0,),(1,),(0,1)],limit=1)
    with pytest.raises(ValueError,match='no complete'):CoverIndex.build(2,[(0,)],limit=4)
    with pytest.raises(ValueError,match='invalid'):CoverIndex.build(2,[(0,),(0,)],limit=4)
    with pytest.raises(ValueError,match='invalid'):CoverIndex.build(2,[(0,2)],limit=4)
