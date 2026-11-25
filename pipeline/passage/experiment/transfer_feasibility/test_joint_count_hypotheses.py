from itertools import combinations

from pipeline.passage.experiment.transfer_feasibility import joint_count_hypotheses as h


def test_enumeration_matches_brute_force():
    edges={(0,2),(0,3),(1,2),(1,3),(2,3)}
    valid=[tuple(sorted(s)) for k in range(len(edges)+1)
           for s in combinations(edges,k) if len({a for a,b in s})==len({b for a,b in s})==k]
    maximum=max(map(len,valid))
    assert set(h.covers(4,edges))=={s for s in valid if len(s)==maximum}
    assert list(h.covers(2,set()))==[()]


def test_joint_counts_do_not_form_cartesian_product():
    groups=[dict(role=r,start=t,end=t) for r,t in
            [('inside',0),('outside',0),('inside',2),('outside',2)]]
    _,hist,mode,choice=h.choose(groups,{(0,2),(0,3),(1,2),(1,3)})
    assert hist=={(0,0):1,(1,1):1}
    assert mode==(0,0)
    assert choice==((0,2),(1,3))


def test_count_mode_prefers_multiplicity_before_gap():
    groups=[dict(role=r,start=t,end=t) for r,t in
            [('outside',0),('outside',1),('inside',4),('inside',5),('outside',2)]]
    _,hist,mode,choice=h.choose(groups,{(0,2),(0,3),(1,2),(1,3),(0,4)})
    assert hist=={(2,0):2,(1,0):2}
    assert mode==(1,0)
    assert h.directional_counts(choice,groups)==mode
