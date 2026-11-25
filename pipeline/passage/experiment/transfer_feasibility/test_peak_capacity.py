from pipeline.passage.experiment.transfer_feasibility.peak_capacity import audit,overflow_bound


def test_prominence_relaxation_keeps_both_above_threshold_peaks():
    scores=[dict(timestamp_ms=i*125,probabilities=[[v,0.],[0.,0.]])
            for i,v in enumerate([.1,.6,.5,.65,.1])]
    trace=dict(scores=scores,thresholds=[[.45,.45],[.55,.35]],peak_prominence=.25,
               proposals=[dict(lane="primary",observed_at_ms=250,direction="entry",
                  evidence_timestamp_ms=-575.,decision_timestamp_ms=250.,confidence=.6)])
    truth=[dict(direction="entry",timestamp_ms=t) for t in (-575.,-325.)]
    r=audit(trace,truth)
    assert r["native"]["500"]["tp"]==1
    assert r["no_peak_suppression"]["500"]["tp"]==2


def test_overflow_bound_does_not_treat_counterflow_as_second_same_direction():
    def case(name,n,m,v):
        return dict(key=[name,"test"],truth=[dict(direction="entry")]*n+[dict(direction="exit")]*m,
                    close_witness=n==2,all_peaks=[dict(direction=d,lane="overflow",confidence=v) for d in ("entry","exit")])
    r=overflow_bound([case("positive-entry",2,0,.4),case("positive-exit",0,2,.6),
                      case("counterflow",1,1,.5)])
    assert r["entry"]["separable_positives"]==0
    assert r["exit"]["separable_positives"]==1
