from pipeline.passage.experiment.transfer_feasibility.continuity_audit import deduplicate, repair


def test_dedup_keeps_other_people_and_unknowns():
    obs=[dict(owner=a,role='outside',tick=t) for a,t in [('a',0),('a',1),('a',1),('a',2),('b',1),(None,1),('a',6)]]
    groups,dropped=deduplicate([[0,1],[2,3],[4],[5],[6]],obs)
    assert groups==[[0,1],[3],[4],[5],[6]] and dropped==[2]
    assert sorted(repair(groups,obs,2))==[[0,1,3],[4],[5],[6]]
    assert sorted(repair(groups,obs,89))==[[0,1,3,6],[4],[5]]
