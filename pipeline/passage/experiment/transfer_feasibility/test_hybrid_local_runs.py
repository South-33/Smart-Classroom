from pipeline.passage.experiment.transfer_feasibility.hybrid_local_runs import links


def edge(i,j,gap,measured=False,f=.8):
    return dict(edge=[i,j],gap_ms=gap,value={} if measured else None,fraction=[f,f])


def test_geometry_fallback_and_positive_flow():
    assert links([edge(0,1,62.5)])==[(0,1)]
    assert links([edge(0,1,62.5),edge(0,2,62.5,True)])==[(0,2)]
    assert links([edge(0,1,62.5),edge(0,2,62.5)])==[]


def test_do_not_skip_earliest_slot_or_break_ties():
    assert links([edge(0,1,62.5),edge(0,2,125.,True)])==[(0,1)]
    assert links([edge(0,1,62.5,True),edge(0,2,62.5,True)])==[]


def test_reciprocity_prevents_conflicting_destinations():
    assert links([edge(0,2,62.5,True,.9),edge(1,2,62.5,True,.8)])==[(0,2)]
