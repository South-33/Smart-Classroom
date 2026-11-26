from pipeline.passage.experiment.transfer_feasibility.adaptive_body_scale import dyadic_bins, spans


def test_dyadic_subdivision_preserves_every_possible_leaf():
    visits=[]
    def possible(lo,hi):
        visits.append((lo,hi))
        return any(lo<=i<hi for i in (2,3,6))
    assert dyadic_bins(possible,8)=={2,3,6}
    assert spans({2,3,6})==[(2,4),(6,7)]
    assert (0,1) not in visits


def test_spans_preserve_closed_height_range_cover():
    assert spans(set(range(5)))==[(0,5)]
    assert spans(set())==[]
