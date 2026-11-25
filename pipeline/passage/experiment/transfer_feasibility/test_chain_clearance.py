from pipeline.passage.experiment.transfer_feasibility import chain_clearance as c


def group(role,start,end,a,b):
    return dict(role=role,start=start,end=end,start_clear=a,end_clear=b)


def test_late_clearance_for_fragment_chain():
    groups=[group('inside',0,4,True,False),group('outside',5,5,False,False),
            group('outside',6,10,False,True)]
    assert not c.chain_valid(groups,((0,1),))
    assert c.chain_valid(groups,((0,1),(1,2)))
    _,maximal,chosen=c.choose(groups,{(0,1),(0,2),(1,2)})
    assert maximal==[((0,1),(1,2))]
    assert chosen==((0,1),(1,2))


def test_return_requires_intermediate_run_both_clear():
    groups=[group('inside',0,4,True,False),group('outside',5,8,False,True),
            group('inside',9,12,False,True)]
    assert not c.chain_valid(groups,((0,1),(1,2)))
    groups[1]['start_clear']=True
    assert c.chain_valid(groups,((0,1),(1,2)))


def test_all_covers_includes_lower_cardinality_and_no_dummy_permutations():
    covers=list(c.all_covers(4,{(0,2),(0,3),(1,2),(1,3)}))
    assert len(covers)==7
    assert len(set(covers))==7
    assert sorted(map(len,covers))==[0,1,1,1,1,2,2]


def test_same_role_without_transfer_does_not_need_clearance():
    groups=[group('outside',0,1,False,False),group('outside',2,3,False,False)]
    assert c.chain_valid(groups,((0,1),))
