from pipeline.passage.experiment.anonymous_neural_orphan_rescue.role_edge_trial import (
    has_directional_role_edges,
    supported_orphans,
)
from pipeline.passage.scene_crossing import DecodedCrossing


def _steps(*edges):
    return tuple((timestamp, (dict(role_index=role, kind=kind,
                                   timestamp_ms=timestamp,
                                   masked_replacement=masked),))
                 for timestamp, role, kind, masked in edges)


def _peak(direction="entry", evidence=2000, confidence=.8):
    return DecodedCrossing(
        direction=direction, evidence_timestamp_ms=evidence,
        decision_timestamp_ms=evidence + 700, confidence=confidence,
    )


def test_both_directional_role_edges_are_required_without_ownership():
    arrival = (2300, 0, "arrival", False)
    source = (1700, 1, "departure", False)
    assert has_directional_role_edges(_peak(), _steps(source, arrival))
    assert not has_directional_role_edges(_peak(), _steps(source))
    assert not has_directional_role_edges(_peak(), _steps(arrival))
    assert not has_directional_role_edges(_peak("exit"), _steps(source, arrival))


def test_order_window_and_masked_churn_do_not_supply_two_role_evidence():
    arrival = (1800, 0, "arrival", False)
    source = (2100, 1, "departure", False)
    assert not has_directional_role_edges(_peak(), _steps(arrival, source))
    assert not has_directional_role_edges(_peak(), _steps(
        (100, 1, "departure", False), (5000, 0, "arrival", False)))
    assert not has_directional_role_edges(_peak(), _steps(
        (1500, 1, "departure", True), (2400, 0, "arrival", False)))


def test_neural_orphan_still_needs_confidence_and_independent_two_role_edges():
    support = _steps((1700, 1, "departure", False), (2300, 0, "arrival", False))
    decoded = ((0, _peak()),)
    accepted = supported_orphans((), decoded, support, stream_id="world")
    assert len(accepted) == 1
    assert accepted[0].evidence_timestamps_ms == (2000,)
    assert supported_orphans((), decoded, (), stream_id="world") == ()
    assert supported_orphans((), ((0, _peak(confidence=.6)),), support,
                             stream_id="world") == ()
