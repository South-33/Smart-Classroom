import pytest

from pipeline.passage.experiment.transfer_feasibility.anonymous_capacity import evaluate, graph, split_credit


def test_finite_capacity_and_clearance_on_fragment_partition():
    rows=[dict(role='outside',source_frame=0),dict(role='outside',source_frame=1),
          dict(role='inside',source_frame=3),dict(role='inside',source_frame=4)]
    groups=[[0],[1],[2,3]]; owners=['a','a','a','a']
    result=evaluate(rows,groups,owners,[False,True,True,True],[-1,1,1,1],[dict(direction='entry',timestamp_ms=250)])
    assert result['results']['role']['score']['tp']==1
    assert result['results']['root']['selected']==[(1,2)]
    assert result['results']['mlp']['score']['fp']==0
    with pytest.raises(ValueError,match='coverage'):
        graph(rows,[[0],[1],[2]])


def test_credit_split_does_not_merge_fragments_or_drop_unknowns():
    assert split_credit([[0,1,2],[3]],['a','b',None,'a'])==[[0],[1],[2],[3]]
