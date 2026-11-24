import json

import pytest

from pipeline.passage.benchmark.failure_pool_audit import audit, close_to_tp, endpoint_scope, expired_proposal, summarize


@pytest.mark.parametrize("source,destination,expected", [
    ([], [], "neither_recorded"),
    ([1], [], "no_recorded_destination"),
    ([], [1], "no_recorded_source"),
    ([2], [1], "recorded_edges_wrong_order"),
    ([1], [1], "ordered_edges_recorded_eligibility_unknown"),
])
def test_endpoint_scope(source, destination, expected):
    assert endpoint_scope({"source_departures": [{"timestamp_ms": t} for t in source],
                           "destination_arrivals": [{"timestamp_ms": t} for t in destination]}) == expected


def test_close_requires_same_direction_distinct_success():
    event = {"event_id": "a", "direction": "entry", "start_seconds": 0, "end_seconds": 1}
    peer = dict(event, event_id="b", start_seconds=3, end_seconds=4)
    assert close_to_tp(event, [event, peer], {"a", "b"})
    assert not close_to_tp(event, [event, dict(peer, direction="exit")], {"a", "b"})
    assert not close_to_tp(event, [event, peer], {"a"})
    assert not close_to_tp(event, [event, dict(peer, end_seconds=4.01)], {"b"})


def test_expiration_requires_same_proposal():
    d = {"direction": "entry", "lane": "primary", "evidence_timestamp_ms": 100,
         "decision_timestamp_ms": 800, "status": "deferred"}
    assert expired_proposal([d, dict(d, status="expired")])
    assert not expired_proposal([d, dict(d, status="expired", evidence_timestamp_ms=101)])


def test_empty_groups():
    assert all(v["n"] == 0 and v["primary_peak_median"] is None for v in summarize([]).values())


def test_truth_hash_drift_and_nonaggregate_exclusion(tmp_path):
    truth = tmp_path / "truth.json"
    truth.write_text('{"events":[]}', encoding="utf-8")
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"sessions": [{"aggregate_metrics": False}]}), encoding="utf-8")
    assert audit(report)["rows"] == []
    report.write_text(json.dumps({"sessions": [{"aggregate_metrics": True,
        "ground_truth": str(truth), "ground_truth_sha256": "wrong"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="changed truth file"):
        audit(report)
