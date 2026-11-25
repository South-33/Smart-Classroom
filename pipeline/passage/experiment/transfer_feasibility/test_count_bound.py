from pipeline.passage.experiment.transfer_feasibility.count_bound import assignment, evaluate


def test_finite_capacity_and_nontransfer_abstention():
    records=[[[1,0,2],'a',0],[[1,0,3],'b',0],[[0,4,9],'a',1]]
    assert assignment(records,[(0,2),(1,2)])==[(1,2)]
    edges=[dict(edge=[0,2],desired_witness=True,no_cross_witness=False),
           dict(edge=[1,2],desired_witness=True,no_cross_witness=True)]
    result=evaluate(records,edges,{(0,2)},[dict(timestamp_ms=375,direction='entry')])
    assert result['selected']==[(0,2)] and result['score']['tp']==1
    assert result['score']['wrong_links']==result['score']['fp']==0
