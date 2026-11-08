from types import SimpleNamespace

from pipeline.passage.experiment.anonymous_neural_orphan_rescue.coverage_probe import (
    directional_edge_presence, summarize,
)


def _edge(timestamp_ms, role_index, kind, masked=False):
    return {"timestamp_ms": timestamp_ms, "role_index": role_index,
            "kind": kind, "masked_replacement": masked}


def test_only_direction_consistent_causal_edge_presence_is_recorded():
    peak = SimpleNamespace(direction="entry", evidence_timestamp_ms=2000)
    steps = ((1500, (_edge(1500, 1, "departure"),)),
             (2400, (_edge(2400, 0, "arrival"),)),
             (2500, (_edge(2500, 0, "departure"),)))
    assert directional_edge_presence(peak, steps) == {
        "source_departure": True, "destination_arrival": True,
    }
    assert directional_edge_presence(peak, ((2500, (_edge(2500, 1, "departure", True),)),
                                            (5100, (_edge(5100, 0, "arrival"),)))) == {
        "source_departure": False, "destination_arrival": False,
    }


def test_coverage_report_does_not_count_no_proposal_as_success():
    result = summarize([{
        "family": "control", "truth_count": 0, "baseline_tp": 0, "baseline_fp": 0,
        "new_truth_recovered": 0, "new_fp": 0, "existing_truth_lost": 0,
        "orphan_rows": [],
    }])
    assert result["counts"]["worlds"] == 1
    assert result["counts"].get("orphan_proposals", 0) == 0
    assert result["by_family"]["control"]["worlds"] == 1
