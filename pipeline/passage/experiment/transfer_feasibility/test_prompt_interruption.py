import numpy as np

from pipeline.passage.experiment.transfer_feasibility.prompt_interruption import (
    recover_mask, scope, select, similarity,
)


def test_scope_includes_competing_masks_and_no_cross_camera():
    rows=[dict(index=i,camera_role=r,frame_index=t) for i,(r,t) in enumerate(
        [('inside',0),('inside',0),('inside',8),('inside',8),
         ('inside',17),('outside',8)])]
    ends,pairs=scope([[0],[1,3],[2],[4],[5]],rows)
    assert (0,2) in ends and (0,3) not in ends
    assert (0,3) in pairs and (1,3) in pairs
    assert (0,4) not in ends and all(5 not in p for p in pairs)


def test_strict_bidirectional_support_and_null():
    rows=[dict(frame_index=t) for t in (0,0,8,8)]
    scores={(0,2):.8,(0,3):.2,(1,2):.3,(1,3):.5}
    assert select(set(scores),scores,rows)=={(0,2)}
    scores[1,2]=.8
    assert select(set(scores),scores,rows)==set()
    assert similarity(1.,0.)==0.


def test_recovery_requires_agreement_and_no_existing_duplicate():
    a=np.array([[1,1],[1,0]],dtype=bool)
    b=np.array([[1,1],[1,1]],dtype=bool)
    assert np.array_equal(recover_mask(a,b,[]),a)
    assert recover_mask(a,b,[a]) is None
    assert recover_mask(a,~a,[]) is None
