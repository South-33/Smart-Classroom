from shapely.geometry import box

from pipeline.passage.experiment.transfer_feasibility.gap_consistency import covers,paths,chain_samples,feasible


def test_enumeration_preserves_both_counterflow_explanations():
    matches=list(covers(4,[(0,2),(0,3),(1,2),(1,3)]))
    assert matches[:2]==[((0,2),(1,3)),((0,3),(1,2))]
    assert paths(4,matches[0])==[[0,2],[1,3]]
    assert chain_samples([0,1],[{1:(0,0)},{1:(1,0)}]) is None


def test_occupied_gap_can_rule_out_a_speed_compatible_link():
    floor=box(-3,-3,3,3)
    path={0:(0,0),2:(.5,0)}
    assert feasible([path],floor) is None
    # Simultaneously distinct at t=0; the other root blocks the only midpoint.
    other={0:(.25,.4),1:(.25,0)}
    # Keep the other trajectory within the same physical speed bound.
    other[0]=(.25,.2)
    assert feasible([path,other],floor)=='gap_occupied_or_unreachable'


def test_unproven_distinct_duplicate_view_does_not_exclude_gap():
    assert feasible([{0:(0,0),2:(.5,0)},{1:(.25,0)}],box(-3,-3,3,3)) is None
