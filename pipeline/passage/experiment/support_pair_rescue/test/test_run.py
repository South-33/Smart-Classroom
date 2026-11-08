from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from pipeline.passage.experiment.support_pair_rescue import run
from pipeline.passage.training.scene_crossing import SceneCrossingExample
from pipeline.passage.training.train import TruthEvent


def _owner(*, birth_backed=True, source_backed=True):
    owner = run.PersonBackedExitRescue(
        run_id="unit", thresholds=((0.5, 0.5), (0.6, 0.6)),
        peak_prominence=0.1, delay_ms=800,
        min_source_span_ms=500, max_gap_ms=1600,
    )
    owner._support_departure_edges[0].append((1, 1000.0, 1))
    owner._support_arrival_edges[1].append((2, 1500.0, 1))
    if source_backed:
        owner._support_edge_lifecycle[1] = SimpleNamespace(slot_id="A", local_track_id=4)
        owner._support_edge_endpoint[1] = SimpleNamespace(observed_span_ms=1000.0)
    owner._support_edge_lifecycle[2] = SimpleNamespace(slot_id="B", local_track_id=7)
    if birth_backed:
        owner._birth_backed_arrival_edge_ids.add(2)
    return owner


def test_add_only_one_physical_exit_when_both_endpoints_are_person_backed():
    owner = _owner()
    owner._try_rescue(2299.0)
    assert owner.rescue_events == 0
    owner._try_rescue(2300.0)
    assert owner.rescue_events == 1
    assert len(owner._events) == 1
    event = owner._events[0]
    assert event["direction"] == "exit"
    assert event["source"]["track_id"] == 4
    assert event["arrival"]["track_id"] == 7
    owner._try_rescue(2600.0)
    assert owner.rescue_events == 1
    assert owner._consumed_support_edge_count[1][1] == 1
    assert owner._consumed_support_edge_count[1][2] == 1


@pytest.mark.parametrize("source_backed,birth_backed", [(False, True), (True, False)])
def test_no_proposal_without_both_physical_endpoint_lifecycles(source_backed, birth_backed):
    owner = _owner(source_backed=source_backed, birth_backed=birth_backed)
    owner._try_rescue(2400.0)
    assert not owner._events
    assert owner.rescue_events == 0


def test_multiple_eligible_sources_are_ambiguous_not_two_exits():
    owner = _owner()
    owner._support_departure_edges[0].append((3, 1200.0, 1))
    owner._support_edge_lifecycle[3] = SimpleNamespace(slot_id="A", local_track_id=8)
    owner._support_edge_endpoint[3] = SimpleNamespace(observed_span_ms=1000.0)
    owner._try_rescue(2400.0)
    assert owner.rescue_events == 0


def test_original_pending_p065_peak_gets_first_use_of_physical_support():
    owner = _owner()
    owner._pending_support_events.append((0, run.DecodedCrossing(
        direction="exit", evidence_timestamp_ms=1200,
        decision_timestamp_ms=1250, confidence=0.8,
    )))
    owner._try_rescue(2400.0)
    assert owner.rescue_events == 0


def test_no_reuse_of_p065_consumed_arrival():
    owner = _owner()
    owner._consumed_support_edge_count[1][2] = 1
    owner._try_rescue(2400.0)
    assert owner.rescue_events == 0


def test_arm_rekey_changes_only_scoring_family_not_truth_identity():
    truth = TruthEvent(world_id="w:echo_ghost", family="local_double_exit", actor_id="a",
                       direction="exit", timestamp_ms=1000.0)
    example = SceneCrossingExample(
        world_id="w:echo_ghost", family="echo_local_double_exit_ghost",
        timestamps_ms=torch.tensor([900.0, 1000.0], dtype=torch.float64),
        people=torch.zeros(2, 2, 8, 1),
        people_mask=torch.zeros(2, 2, 8, dtype=torch.bool),
        camera_meta=torch.zeros(2, 2, 4),
        event_labels=torch.zeros(2, 2, 2),
        event_supervision_mask=torch.ones(2, 2, 2),
        truth_events=(truth,), observable_event_keys=frozenset({truth.key}),
    )
    updated = run._arm_truth(example)
    assert updated.truth_events[0].family == example.family
    assert example.truth_events[0].family == "local_double_exit"
    assert updated.truth_events[0].key == truth.key
    assert updated.world_id == example.world_id


def test_event_gate_rejects_genuine_crossing_loss_and_spurious_rescue():
    def metric(tp, fp, fn):
        return {"confusion": {"tp": tp, "fp": fp, "fn": fn},
                "duplicates": fp, "wrong_direction": 0,
                "by_family": {"echo_local_double_exit_ghost": {"tp": tp, "fp": fp, "fn": fn}}}
    assert run._gate(metric(8, 2, 3), metric(10, 2, 1), minimum_tp_gain=2)["pass"]
    assert not run._gate(metric(8, 2, 3), metric(9, 2, 2), minimum_tp_gain=2)["pass"]
    assert not run._gate(metric(8, 2, 3), metric(10, 3, 1), minimum_tp_gain=2)["pass"]
