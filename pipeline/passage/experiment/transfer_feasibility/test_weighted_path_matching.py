from types import SimpleNamespace
import random

import numpy as np
import pytest

from pipeline.passage.experiment.transfer_feasibility.interval_set_evidence import ConflictRecurrence
from pipeline.passage.experiment.transfer_feasibility.weighted_path_matching import settle, cardinality_ambiguity


def proposal(a,b,x,y):
    lo=[2*a,2*a+1];hi=[2*b,2*b+1]
    return SimpleNamespace(source=a,destination=b,anchors=(lo[x],hi[y]),
                           capacity=frozenset([('loss',r) for r in lo]+
                                              [('birth',r) for r in hi]+
                                              [('anchor',lo[x]),('anchor',hi[y])]))


def test_weighted_exact_objective_and_ambiguity_match_recurrence():
    rng=random.Random(20261126)
    for n in range(16):
        for _ in range(8):
            ps=[]
            for j in range(n):
                a,b=rng.sample(range(6),2)
                ps.append(proposal(a,b,rng.randrange(2),rng.randrange(2)))
            graph=ConflictRecurrence(ps)
            w=[rng.randrange(-8,12) for _ in ps]
            assert settle(ps,w)['weight']==sum(w[i] for i in graph.map(np.array(w)))
            bad=[rng.randrange(2) for _ in ps]
            a=cardinality_ambiguity(ps,bad)
            assert a['maximum']==graph.max_events
            for key,sign in [('minimum_ineligible',-1),('maximum_ineligible',1)]:
                ids=graph.map(np.asarray([n+1+sign*x for x in bad]))
                assert a[key]==sum(bad[i] for i in ids)


def test_null_and_shared_anchor_compete():
    ps=[proposal(0,1,0,0),proposal(1,0,0,0),proposal(1,0,1,1)]
    assert settle(ps,[9,10,8])['witness']==[0,2]
    assert settle(ps,[9,-1,-2])['witness']==[0]
    assert settle(ps,[-9,-1,0])['witness']==[]
    with pytest.raises(OverflowError,match='budget'):
        settle(ps[:2],[9,10],limit=1)
    with pytest.raises(ValueError,match='integer'):
        settle(ps,[1.5,2,3])
