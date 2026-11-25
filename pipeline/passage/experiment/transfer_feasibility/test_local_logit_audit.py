import numpy as np

from pipeline.passage.experiment.transfer_feasibility.local_context_model import edges, fixed_partition
from pipeline.passage.experiment.transfer_feasibility.local_logit_audit import maximum_logit_groups
from pipeline.passage.experiment.transfer_feasibility.local_pair_evidence import PairEvidence


def test_strong_link_can_outweigh_two_weak_links_without_reusing_capacity():
    pairs=np.array([[0,2,1],[0,3,1],[1,2,1]])
    scene=PairEvidence(('train-00','positive'),pairs,np.zeros((3,42)),np.array([1,0,0]),np.ones(4),[[0,3],[1,2]],[])
    obs=[dict(role='inside',tick=t) for t in (0,0,1,1)]
    logits=np.array([10.,1.,1.])
    assert edges(fixed_partition(scene,obs,logits))=={(0,3),(1,2)}
    assert edges(maximum_logit_groups(scene,logits))=={(0,2)}
    assert edges(maximum_logit_groups(scene,np.array([0.,-1.,-2.])))==set()
