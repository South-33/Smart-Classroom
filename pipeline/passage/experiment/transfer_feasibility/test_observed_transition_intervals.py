from pipeline.passage.experiment.transfer_feasibility.observed_transition_intervals import intervals,compare,gate_counts,eligible


def test_interval_ignores_dual_empty_but_preserves_reversal_and_distinct_counts():
    rows=intervals({0:{"outside"},1:{"outside","inside"},2:set(),3:{"inside"},4:{"outside"}})
    assert [(r["direction"],r["lo_ms"],r["hi_ms"]) for r in rows]==[("entry",0,375),("exit",375,500)]
    assert rows[0]["following_exclusive_count"]==1
    truth=[dict(direction="entry",timestamp_ms=200)]*2
    assert compare(truth,rows)["tp"]==1
    assert compare(truth,rows)["fp"]==1
    assert compare(truth,rows)["fn"]==1


def test_gate_is_same_sided_eligibility_and_not_any_visible_frame():
    e=dict(direction="entry",timestamp_ms=500)
    assert eligible(gate_counts([4,5,6],e,"inside"))
    assert not eligible(gate_counts([0,1,2],e,"inside"))
    assert not eligible(gate_counts([17,18,19],e,"inside"))
