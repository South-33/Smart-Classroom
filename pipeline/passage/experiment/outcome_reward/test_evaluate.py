from pipeline.passage.experiment.outcome_reward.evaluate import gate_impossible, metrics, qualifies


def test_fresh_gate_requires_gain_precision_negatives_and_returns():
    baseline=dict(tp=12,fp=1,fn=16);better=dict(tp=15,fp=1,fn=13)
    assert qualifies(baseline,better,0,3,3)
    assert not qualifies(baseline,dict(tp=14,fp=1,fn=14),0,3,3)
    assert not qualifies(baseline,dict(tp=20,fp=2,fn=8),0,3,3)
    assert not qualifies(baseline,better,1,3,3)
    assert not qualifies(baseline,better,0,3,2)
    assert qualifies(dict(tp=27,fp=0,fn=1),dict(tp=28,fp=0,fn=0),0,8,8)


def test_opposing_truths_cannot_cancel_into_zero_occupancy():
    truth=[dict(actor_id='a',direction='entry',timestamp_ms=1000),
           dict(actor_id='b',direction='exit',timestamp_ms=1000)]
    assert metrics({'events':[]},truth,'new/counterflow',3000)==dict(tp=0,fp=0,fn=2)


def test_early_stop_requires_an_unrecoverable_physical_gate():
    case=dict(key=['family','return'],scores={
        'p065':dict(canonical=dict(tp=2,fp=0,fn=0)),
        'candidate':dict(canonical=dict(tp=0,fp=0,fn=2))})
    assert gate_impossible([case],[dict(arm='return',events=[{},{}])]) is not None
    assert gate_impossible([case],[dict(arm='return',events=[{}]*5)]) is None
    assert gate_impossible([case],[dict(arm='positive',events=[{}]*30)]) == 'return preservation is unreachable'
