import numpy as np

from pipeline.passage.experiment.role_run_conservation.probe import assign, evaluate, runs


def test_exclusive_runs_ignore_ambiguous_and_missing_ticks():
    visible = np.array([[1,0],[1,1],[0,0],[1,0],[0,1],[0,0],[0,1],[1,0]])
    assert runs(visible) == [(0,0,3),(1,4,6),(0,7,7)]


def test_assignment_preserves_return_and_capacity():
    episodes = [(0,0,2),(1,4,5),(0,7,9),(1,40,41)]
    candidates,selected,mutual = assign(episodes)
    assert candidates == selected == mutual == {(0,1),(1,2)}
    candidates,selected,mutual = assign([(0,0,2),(0,0,3),(1,4,5)])
    assert candidates == {(0,2),(1,2)}
    assert selected == {(1,2)} and not mutual


def test_false_link_can_match_crossing_time_but_not_ownership():
    x = np.zeros((2,8,2,1))
    x[0,:3,1,0] = 1
    x[0,6:,0,0] = 1
    x[1,3:5,1,0] = 1
    scene = dict(actors=['true','other'],x=x,group='test',arm='positive',
                 events=[dict(direction='entry',timestamp_ms=500)])
    score=evaluate(scene)['score']
    assert score['oracle']['tp']==score['assignment']['tp']==1
    assert score['assignment']['correct_links']==0
    assert score['assignment']['wrong_links']==1
    assert score['mutual']['fn']==1
