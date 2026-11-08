from pipeline.passage.experiment.anonymous_neural_orphan_rescue.destination_trial import (
    destination_orphans,
)
from pipeline.passage.scene_crossing import DecodedCrossing


def _peak(direction="entry"):
    return DecodedCrossing(direction=direction, evidence_timestamp_ms=2000,
                           decision_timestamp_ms=2700, confidence=.82)


def _step(role_index, kind, *, masked=False):
    return ((2200, ({"timestamp_ms": 2200, "role_index": role_index,
                    "kind": kind, "masked_replacement": masked},)),)


def test_anonymous_destination_arrival_is_required_for_neural_rescue():
    decoded = ((0, _peak()),)
    assert len(destination_orphans((), decoded, _step(0, "arrival"),
                                   stream_id="synthetic")) == 1
    assert not destination_orphans((), decoded, _step(1, "departure"),
                                   stream_id="synthetic")
    assert not destination_orphans((), decoded, _step(0, "arrival", masked=True),
                                   stream_id="synthetic")
    assert not destination_orphans((), decoded, (), stream_id="synthetic")


def test_exit_requires_outside_arrival_without_cross_camera_ownership():
    decoded = ((0, _peak("exit")),)
    assert len(destination_orphans((), decoded, _step(1, "arrival"),
                                   stream_id="synthetic")) == 1
    assert not destination_orphans((), decoded, _step(0, "arrival"),
                                   stream_id="synthetic")
