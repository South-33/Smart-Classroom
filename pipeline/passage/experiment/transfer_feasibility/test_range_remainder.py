from pipeline.passage.experiment.transfer_feasibility.range_remainder import gate_possible, totals


def test_remainder_gate_spends_only_remaining_error_budget():
    assert gate_possible({'fp':0,'fn':2})
    assert not gate_possible({'fp':1,'fn':0})
    assert not gate_possible({'fp':0,'fn':3})


def test_totals_are_prefix_counts_not_extrapolated():
    score=dict(tp=2,fp=0,fn=1,correct_links=1,wrong_links=1,count_exact=False)
    assert totals([{'range_anchor':{'score':score}}]*2)==dict(tp=4,fp=0,fn=2,correct_links=2,wrong_links=2,count_exact=0)
