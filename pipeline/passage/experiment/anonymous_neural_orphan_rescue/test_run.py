from pipeline.passage.experiment.anonymous_neural_orphan_rescue.run import (
    MIN_CONFIDENCE,
    RESCUE_DELAY_MS,
    orphan_rescues,
)
from pipeline.passage.scene_crossing import DecodedCrossing
from pipeline.passage.settlement import SettledEvent


def _peak(direction, evidence, confidence):
    return DecodedCrossing(
        direction=direction, evidence_timestamp_ms=evidence,
        decision_timestamp_ms=evidence + 800, confidence=confidence,
    )


def _settled(direction, evidence):
    return SettledEvent("scene", direction, evidence + 1000,
                        ("baseline",), (evidence,), "single")


def test_only_very_strong_orphan_can_be_rescued_and_delays_until_support_expiry():
    decoded = ((0, _peak("exit", 2000, .75)),
               (1, _peak("entry", 4000, .52)))
    rows = orphan_rescues((), decoded, stream_id="scene")
    assert len(rows) == 1
    assert rows[0].direction == "exit"
    assert rows[0].evidence_timestamps_ms == (2000,)
    assert rows[0].emitted_at_ms == 2000 + RESCUE_DELAY_MS
    assert MIN_CONFIDENCE > .65


def test_confirmed_direction_peer_prevents_false_duplicate_orphan():
    base = (_settled("entry", 1500),)
    decoded = ((0, _peak("entry", 2400, .9)),
               (0, _peak("exit", 2400, .9)))
    rows = orphan_rescues(base, decoded, stream_id="scene")
    assert len(rows) == 1
    assert rows[0].direction == "exit"


def test_max_confidence_orphan_survives_same_direction_competition():
    decoded = ((0, _peak("exit", 2000, .65)),
               (1, _peak("exit", 2700, .8)),
               (0, _peak("exit", 6000, .7)))
    rows = orphan_rescues((), decoded, stream_id="scene")
    assert len(rows) == 2
    assert [row.evidence_timestamps_ms[0] for row in rows] == [2700, 6000]
