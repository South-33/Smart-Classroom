from pipeline.passage.experiment.transfer_feasibility.adaptive_body_scale_cohort import control_matches


def test_control_replay_accepts_only_numerical_drift():
    old=dict(scored=True,exact_partition=True,paths=[[0,1]],margin=.2,
             objective=-1.,events=[])
    score=dict(old,paths=((0,1),),margin=.2000000001)
    assert control_matches(score,old)
    assert not control_matches(dict(score,paths=((0,),(1,))),old)
    assert not control_matches(dict(score,objective=-1.001),old)
