from pipeline.passage.experiment.transfer_feasibility.ordered_overlap import edges,evaluate


def test_ordered_overlap_not_identical_occupancy_or_reverse_link():
    records=[[[1,0,10],None,0],[[0,9,20],None,0],[[0,0,10],None,0]]
    assert edges(records)==[(0,1)]
    obs=[dict(owner='a',root_clear=True,logit=1.)]*3
    result=evaluate(dict(records=records,groups=[[0],[1],[2]]),obs,[dict(direction='entry',timestamp_ms=1187.5)])
    assert result['root']['score']['tp']==1 and result['root']['score']['fp']==0
