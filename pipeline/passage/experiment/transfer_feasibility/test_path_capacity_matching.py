from types import SimpleNamespace
import random

import pytest

from pipeline.passage.experiment.transfer_feasibility.path_capacity_matching import maximum_path_capacity
from pipeline.passage.experiment.transfer_feasibility.interval_set_evidence import ConflictRecurrence


def proposal(a,b,x,y):
    lo=[2*a,2*a+1];hi=[2*b,2*b+1]
    return SimpleNamespace(source=a,destination=b,anchors=(lo[x],hi[y]),
                           capacity=frozenset([('loss',r) for r in lo]+
                                              [('birth',r) for r in hi]+
                                              [('anchor',lo[x]),('anchor',hi[y])]))


def test_exact_matching_matches_recurrence_with_anchor_conflicts():
    rng=random.Random(20261126)
    for n in range(16):
        for _ in range(8):
            ps=[]
            for j in range(n):
                a,b=rng.sample(range(6),2)
                ps.append(proposal(a,b,rng.randrange(2),rng.randrange(2)))
            assert maximum_path_capacity(ps)['maximum']==ConflictRecurrence(ps).max_events


def test_same_anchor_cannot_be_used_for_return():
    p=[proposal(0,1,0,0),proposal(1,0,0,0)]
    assert maximum_path_capacity(p)['maximum']==1
    p.append(proposal(1,0,1,1))
    assert maximum_path_capacity(p)['maximum']==2
    with pytest.raises(OverflowError,match='budget'):
        maximum_path_capacity(p[:2],limit=1)
