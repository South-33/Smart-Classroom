from pipeline.passage.experiment.transfer_feasibility.interval_path_capacity import LocalPath, Candidate
from pipeline.passage.experiment.transfer_feasibility.interval_set_evidence import Bridge
from pipeline.passage.experiment.transfer_feasibility.reciprocal_null_capacity import same_side,pairs


def test_two_sided_cover_requires_both_endpoints_and_order():
    local=tuple(LocalPath(role,'track',(),()) for role in ('inside','outside','inside','outside'))
    a=Candidate(0,1,'exit',125,500,(0,1),frozenset({0,1}))
    b=Candidate(1,0,'entry',125,500,(2,3),frozenset({2,3}))
    options=((Bridge('source',2,(0,1,2),(4,5,6)),Bridge('destination',3,(4,5,6),(0,1,2))),
             (Bridge('source',3,(0,1,2),(4,5,6)),Bridge('destination',2,(4,5,6),(0,1,2))))
    assert list(pairs(local,(a,b),options))==[(0,1,(2,),(3,))]
    assert same_side(local,a,b,options[0],(Bridge('destination',2,(0,1,2),(4,5,6)),))==()
    assert same_side(local,a,b,options[0],())==()
    conflict=Candidate(1,0,'entry',125,500,(2,3),frozenset({1,2}))
    assert not list(pairs(local,(a,conflict),options))
