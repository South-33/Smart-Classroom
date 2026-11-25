from pipeline.passage.experiment.transfer_feasibility.approach_contradiction import filter_cross, logit_progress
from pipeline.passage.experiment.transfer_feasibility.normal_motion import progress


def test_only_contradictory_cross_edges_are_removed():
    cross={(0,1),(0,2),(1,2)}; costs={e:1 for e in cross|{(2,3)}}
    progress=[(None,None),(-1,0),(0,None),(None,None)]
    remaining,eligible,rejected=filter_cross(cross,costs,progress)
    assert remaining=={(0,1),(0,2)} and rejected=={(1,2)} and (2,3) in eligible


def test_logit_progress_uses_only_observed_endpoint_window():
    obs=[dict(tick=0,logit=-5.),dict(tick=20,logit=2.),dict(tick=21,logit=1.)]
    assert logit_progress([0,1,2],obs,True)==1.
    assert logit_progress([0,1,2],obs,False) is None


def test_root_progress_uses_scalar_normal_positions():
    obs=[dict(tick=0,role='inside',owner='a'),dict(tick=1,role='inside',owner='a')]
    assert progress([0,1],obs,{'a':[2.,1.]},True)==1.
    assert progress([0,1],obs,{'a':[2.,1.]},False)==-1.
