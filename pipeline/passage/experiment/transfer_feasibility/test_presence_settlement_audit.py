from pipeline.passage.experiment.transfer_feasibility.presence_settlement_audit import count_ranges, time_graph


def test_count_range_preserves_maximum_cardinality():
    records=[((1,0,1),None,0),((0,2,3),None,0),((1,2,3),None,0)]
    costs={(0,1):1,(0,2):1}
    assert count_ranges(records,costs,{(0,1)})=={'cardinality':1,'counts':{'entry':[0,1],'exit':[0,0]}}


def test_time_graph_has_no_credit_or_root_dependency():
    records=[((1,0,1),None,0),((0,2,3),None,0),((1,2,3),None,0)]
    obs=[{'logit':1.},{'logit':-1.},{'logit':1.}]
    cross,costs=time_graph([[0],[1],[2]],records,obs)
    assert cross==set()
    assert costs=={(0,2):1}
