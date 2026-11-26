import numpy as np
import pytest

from pipeline.passage.experiment.transfer_feasibility.detector_inspection import (
    FrameInspection, batch_indices, decode_selected, assert_observation_parity,
)


def test_batches_preserve_roles_and_short_tails():
    rows=[dict(role=role) for role in ('inside','outside') for _ in range(17)]
    assert batch_indices(rows)==[list(range(16)),[16],list(range(17,33)),[33]]
    with pytest.raises(ValueError,match='observation order'):
        batch_indices(rows[::-1])


def test_selected_decoder_and_exact_parity():
    proto=np.ones((1,2,2),np.float32)
    selected=np.array([[0,0,4,4,.9,0,1],[0,0,4,4,.8,0,-1]],np.float32)
    row={'role':'inside'}
    frame=FrameInspection(0,row,(4,4),(2,2),proto,np.empty((0,6),np.float32),
                          selected,np.array([[15]],np.uint8),
                          np.array([[0,0,2,2]],np.float32),np.array([.9],np.float32))
    assert np.array_equal(decode_selected(frame,device='cpu'),frame.masks)
    data=dict(rows=[row],shape=[2,2],offsets=[0,1],masks=frame.masks,
              boxes=frame.boxes,confidence=frame.confidence)
    assert_observation_parity(frame,data)
    with pytest.raises(ValueError,match='confidence differs'):
        assert_observation_parity(frame,{**data,'confidence':np.array([.8],np.float32)})
