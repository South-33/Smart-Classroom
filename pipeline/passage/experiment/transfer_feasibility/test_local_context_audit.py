import numpy as np

from pipeline.passage.experiment.transfer_feasibility.local_context_audit import context, exact_retained, compare
from pipeline.passage.experiment.transfer_feasibility.local_pair_evidence import PairEvidence


def test_motion_context_and_exact_replacement():
    # Two trajectories at three ticks, with wrong selected middle-to-last edges.
    pairs = np.array([[i, j, g] for i in range(6) for j in range(i+1,6)
                      if (g := j//2-i//2) > 0])
    geom = np.tile(np.array([0., .5, .1, .2, .6, .02]+[0.]*12), (6,1))
    geom[:,0] = [.1,.8,.2,.7,.3,.6]
    x = np.zeros((len(pairs),42))
    for r,(i,j,g) in enumerate(pairs):
        x[r,:18], x[r,18:36] = geom[i], geom[j]
        x[r,36:38] = (geom[j,:2]-geom[i,:2])/.2
        x[r,41] = g
    y = np.array([int(i%2==j%2) for i,j,_ in pairs])
    scene = PairEvidence(('train-00','positive'),pairs,x,y,np.ones(6),[[0,2,5],[1,3,4]],[])
    values = context(scene)
    wrong, correct = scene.by_edge[2,5], scene.by_edge[2,4]
    assert values[correct]['before_raw'] < 1e-7
    assert values[wrong]['before_raw'] > 0
    assert values[correct]['after_raw'] is None
    assert compare(values[wrong],values[correct])['raw_residual']=='correct'
    assert exact_retained(scene)==[[0,2,4],[1,3,5]]
    scene.labels[:] = -1
    assert context(scene)==values
    assert exact_retained(scene)==[[i] for i in range(6)]
