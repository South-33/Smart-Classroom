import pytest

from pipeline.passage.experiment.transfer_feasibility.paired_retreat_preflight import lower_bound


def test_exact_visible_sample_conflict_and_speed_bound():
    a=[(0,[0.,-.5]),(1000,[0.,-.5])]
    b=[(1000,[1.,-.5]),(2000,[1.,-.5])]
    result=lower_bound(a,b)
    assert result['decision']=='incompatible' and result['simultaneous_ticks']==1
    assert result['min_displacement_m']==.5
    assert lower_bound([(0,[0.,-.5])],[(250,[1.,-.5])])['min_displacement_m']==.25
    assert lower_bound([(0,[0.,-.5])],[(500,[1.,-.5])])['decision']=='not_excluded'


def test_all_cross_segment_pairs_and_unknown_endpoints():
    result=lower_bound([(0,[0.,0.]),(1000,[0.,0.])],[(1500,[.5,0.]),(2000,[3.5,0.])])
    assert result['min_displacement_m']==pytest.approx(.75)
    assert result['witness']['departure_ms']==2000
    assert lower_bound([],[(0,[0.,0.])])['decision']=='missing_visible_endpoint'
