import numpy as np

from pipeline.passage.experiment.transfer_feasibility.coefficient_candidate_audit import (
    measure, summarize, decision,
)


def test_actual_cutoff_and_fixed_candidate_scopes():
    m = measure(np.array([.7,.8,.7,.4,.8]),np.array([.9,.7,.9,.9,.9]),
                np.array([.24,.9,.25,.9,.26]),np.array([1,1,1,1,0],bool),
                np.array([0,0,1,1,1],bool))
    assert m['assigned_qualifying']==2
    assert m['assigned_above']==0
    assert m['assigned_bad_above']==2
    assert m['scope_qualifying']==2
    assert m['scope_above']==1


def test_raw_gain_gate_penalizes_lost_target():
    def entry(good):
        return dict(selected=False,assigned_qualifying=good,assigned_above=0,assigned_bad_above=0,
                    scope_qualifying=good,scope_above=0,any_qualifying=good,any_above=0)
    rows = [dict(arms={'control':entry(i<10),'stock':entry(i<13),'balanced':entry(i<18)})
            for i in range(40)]
    s = summarize([dict(targets=rows)])
    assert decision(s)[0]=='raw_coefficient_gain_ranking_limited'
    rows[0]['arms']['balanced']=entry(False)
    rows[18]['arms']['balanced']=entry(True)
    s = summarize([dict(targets=rows)])
    assert s['balanced']['any_qualifying_lost']==1
    assert decision(s)[0]=='change_query_conditioned_coefficients'
