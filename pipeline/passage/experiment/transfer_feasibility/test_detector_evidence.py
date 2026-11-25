import copy

import pytest

from pipeline.passage.experiment.transfer_feasibility.detector_evidence import align_frames
from pipeline.passage.training.runtime_tape import CameraSample, RuntimeTape


def example():
    tape = RuntimeTape((), camera_samples=(CameraSample("A", "inside", 0., 0),
                                          CameraSample("B", "outside", 0., 0)))
    hit = dict(bbox_px=[0, 0, 10, 10], confidence=.2, class_id=0, actor_id="ignored")
    timelines = dict(inside=[dict(frame_index=0, timestamp_ms=0., candidates=[hit, hit])],
                     outside=[dict(frame_index=0, timestamp_ms=0., candidates=[])])
    raw = [dict(camera_role="inside", frame_index=0, bbox=[0, 0, 10, 10], confidence=.2)] * 2
    return tape, timelines, raw


def test_exact_rows_keep_empty_ticks_and_distinct_equal_resources():
    tape, timelines, raw = example()
    inside, outside = align_frames(tape, timelines, raw)
    assert inside.sample == tape.camera_samples[0]
    assert inside.rows == tuple(raw) and inside.rows[0] is not inside.rows[1]
    assert outside.rows == () and outside.sample == tape.camera_samples[1]


def test_rejects_clock_and_row_loss():
    tape, timelines, raw = example()
    for change in ("missing", "duplicate", "timestamp", "row"):
        t = copy.deepcopy(timelines)
        if change == "missing":
            t["outside"].clear()
        elif change == "duplicate":
            t["inside"].append(t["inside"][0])
        elif change == "timestamp":
            t["outside"][0]["timestamp_ms"] = 125.
        else:
            t["inside"][0]["candidates"].pop()
        with pytest.raises(ValueError):
            align_frames(tape, t, raw)
