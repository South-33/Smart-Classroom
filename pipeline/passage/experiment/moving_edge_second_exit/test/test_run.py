from __future__ import annotations

from types import SimpleNamespace

import pytest

from pipeline.passage.experiment.moving_edge_second_exit import run


@pytest.mark.parametrize("cx,vx,expected", [
    (0.10, -0.4, True), (0.90, 0.4, True),
    (0.10, 0.4, False), (0.90, -0.4, False),
    (0.20, -0.35, True), (0.80, 0.35, True),
    (0.21, -0.8, False), (0.1, -0.34, False),
    (0.5, -0.7, False),
])
def test_outward_motion_is_fast_and_points_to_nearest_image_edge(cx, vx, expected):
    assert run.outward_edge_source(SimpleNamespace(cx=cx, vx_750=vx)) is expected


def _owner(*, cx=0.1, vx=-0.4, original_exit=True):
    owner = run.FastEdgeSecondExit(
        run_id="unit", thresholds=((0.5, 0.5), (0.6, 0.6)),
        peak_prominence=0.1,
        delay_ms=1500,
        min_source_span_ms=500,
        max_gap_ms=1600,
    )
    owner._support_departure_edges[0].append((1, 1000.0, 1))
    owner._support_arrival_edges[1].append((2, 1500.0, 1))
    owner._support_edge_lifecycle[1] = SimpleNamespace(slot_id="A", local_track_id=4)
    owner._support_edge_lifecycle[2] = SimpleNamespace(slot_id="B", local_track_id=7)
    owner._support_edge_endpoint[1] = SimpleNamespace(
        cx=cx, vx_750=vx, observed_span_ms=1000,
    )
    owner._birth_backed_arrival_edge_ids.add(2)
    if original_exit:
        owner._events.append({
            "event_id": "P065_original", "direction": "exit", "emitted_at_ms": 1700.0,
        })
    return owner


def test_true_fast_outward_second_exit_uses_different_person_birth():
    owner = _owner()
    owner._try_rescue(2999.0)
    assert owner.rescue_events == 0
    owner._try_rescue(3000.0)
    assert owner.rescue_events == 1
    assert len(owner._events) == 2
    assert owner._events[-1]["source"]["track_id"] == 4
    assert owner._events[-1]["arrival"]["track_id"] == 7
    assert owner._events[-1]["event_id"] in owner._sidecar_event_ids


def test_no_new_exit_without_prior_real_p065_exit():
    owner = _owner(original_exit=False)
    owner._try_rescue(3000.0)
    assert owner.rescue_events == 0


@pytest.mark.parametrize("cx,vx", [(0.3, -0.4), (0.1, -0.2), (0.1, 0.7)])
def test_ambiguous_movement_has_no_rescue_even_with_source_and_destination(cx, vx):
    owner = _owner(cx=cx, vx=vx)
    owner._try_rescue(3000.0)
    assert owner.rescue_events == 0


def test_original_p065_support_pair_method_not_changed_by_rescue_criterion():
    owner = _owner(cx=0.4, vx=0.0, original_exit=False)
    # This method also serves original P065 neural peaks, which must keep
    # their full existing pairing rights, independent of rescue rules.
    pair = owner._cross_camera_support_pair(
        direction="exit", evidence_timestamp_ms=1250.0,
        confidence=0.7, now_ms=1600.0,
    )
    assert pair is not None and pair[1] == 1 and pair[3] == 2
    owner._try_rescue(3000.0)
    assert owner.rescue_events == 0


def test_sidecar_generated_exit_does_not_bootstrap_a_second_sidecar():
    owner = _owner()
    owner._try_rescue(3000.0)
    assert owner.rescue_events == 1
    owner._events.popleft()  # Simulate an old P065 event aged out of bounded history.
    owner._support_departure_edges[0].append((3, 3100.0, 1))
    owner._support_arrival_edges[1].append((4, 3800.0, 1))
    owner._support_edge_lifecycle[3] = SimpleNamespace(slot_id="A", local_track_id=8)
    owner._support_edge_lifecycle[4] = SimpleNamespace(slot_id="B", local_track_id=9)
    owner._support_edge_endpoint[3] = SimpleNamespace(cx=0.1, vx_750=-0.4, observed_span_ms=900)
    owner._birth_backed_arrival_edge_ids.add(4)
    owner._try_rescue(5400.0)
    assert owner.rescue_events == 1
