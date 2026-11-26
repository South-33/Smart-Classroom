from types import SimpleNamespace
import random

import pytest

from pipeline.passage.experiment.transfer_feasibility.capacity_cardinality import maximum_compatible
from pipeline.passage.experiment.transfer_feasibility.interval_set_evidence import ConflictRecurrence


def test_exact_capacity_matches_full_recurrence():
    rng=random.Random(20261126)
    for n in range(18):
        for _ in range(8):
            p=[SimpleNamespace(capacity=frozenset(rng.sample(range(13),rng.randrange(0,5))))
               for i in range(n)]
            result=maximum_compatible(p)
            assert result['maximum']==ConflictRecurrence(p).max_events
            assert result['maximum']==len(result['witness'])


def test_many_competing_alternatives_and_budget():
    p=[SimpleNamespace(capacity=frozenset({('source',i),('destination',j)}))
       for i in range(16) for j in range(16)]
    assert maximum_compatible(p)['maximum']==16
    with pytest.raises(OverflowError,match='budget'):
        maximum_compatible(p,limit=1)
