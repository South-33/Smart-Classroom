from __future__ import annotations

import copy

import numpy as np
import torch

from pipeline.validation.experiments.passage_research.archive.rejected_learning.scene_temporal_passage import (
    CLASS_ENTRY,
    FEATURE_NAMES,
    MAX_DECISION_DELAY_MS,
    ScenePassageProposal,
    SceneTemporalPassage,
    _event_tick,
    build_snapshot,
    causal_identity_side_passages,
    collate_snapshots,
    explicit_tracklet_transfers,
    observation_features,
    pair_event_hypotheses,
    pair_passage_hypotheses_directionless,
    passage_proposal_loss,
    scene_set_loss,
    truth_observability,
)


def _observation(
    *,
    role: str,
    track_id: int,
    timestamp_ms: float,
    actor: str,
    cx: float,
) -> dict:
    return {
        "slot_id": "B" if role == "outside" else "A",
        "camera_role": role,
        "track_id": track_id,
        "raw_track_id": track_id,
        "timestamp_ms": timestamp_ms,
        "frame_index": int(timestamp_ms // 33),
        "bbox": [cx - 20.0, 100.0, cx + 20.0, 220.0],
        "frame_size": [640, 480],
        "detection_confidence": 0.84,
        "support_only": False,
        "association": {
            "stage": "high",
            "cost": 0.12,
            "margin": 0.4,
            "reciprocal": True,
        },
        "scorer_actor_id": actor,
    }


def _result() -> dict:
    truth_ms = 1_000.0
    observations = [
        _observation(role="outside", track_id=10, timestamp_ms=600.0, actor="alice", cx=450),
        _observation(role="outside", track_id=10, timestamp_ms=900.0, actor="alice", cx=410),
        _observation(role="inside", track_id=20, timestamp_ms=1_050.0, actor="alice", cx=300),
        _observation(role="inside", track_id=20, timestamp_ms=1_400.0, actor="alice", cx=330),
        _observation(role="outside", track_id=11, timestamp_ms=900.0, actor="bob", cx=250),
        _observation(role="inside", track_id=21, timestamp_ms=1_300.0, actor="bob", cx=260),
    ]
    return {
        "world": {
            "world_id": "test-world",
            "actors": [
                {"actor_id": "alice", "start_ms": 0.0, "end_ms": 2_000.0},
                {"actor_id": "bob", "start_ms": 0.0, "end_ms": 2_000.0},
            ],
        },
        "truth": [
            {
                "world_id": "test-world",
                "actor_id": "alice",
                "occurrence": 0,
                "direction": "entry",
                "timestamp_ms": truth_ms,
            }
        ],
        "observations": observations,
    }


def test_observation_features_do_not_depend_on_scorer_truth():
    observation = _observation(
        role="outside",
        track_id=10,
        timestamp_ms=900.0,
        actor="alice",
        cx=400,
    )
    changed = copy.deepcopy(observation)
    changed["scorer_actor_id"] = "completely-different-private-truth"
    left = observation_features(observation, cutoff_ms=1_500.0, previous_timestamp_ms=800.0)
    right = observation_features(changed, cutoff_ms=1_500.0, previous_timestamp_ms=800.0)
    assert left == right
    assert all("actor" not in name for name in FEATURE_NAMES)


def test_snapshot_is_causal_and_targets_one_bounded_emission_tick():
    result = _result()
    cutoff = _event_tick(1_000.0)
    assert cutoff - 1_000.0 <= MAX_DECISION_DELAY_MS
    result["observations"].append(
        _observation(
            role="inside",
            track_id=99,
            timestamp_ms=cutoff + 1.0,
            actor="alice",
            cx=500,
        )
    )
    snapshot = build_snapshot(result, cutoff)
    assert ("inside", 99) not in snapshot.track_keys
    assert len(snapshot.targets) == 1
    target = snapshot.targets[0]
    assert target.actor_id == "alice"
    assert target.class_index == CLASS_ENTRY
    assert snapshot.track_keys[target.source_index][0] == "outside"
    assert snapshot.track_keys[target.arrival_index][0] == "inside"


def test_truth_observability_keeps_missing_source_visible():
    result = _result()
    result["observations"] = [
        row
        for row in result["observations"]
        if not (
            row["camera_role"] == "outside"
            and row["scorer_actor_id"] == "alice"
        )
    ]
    row = truth_observability(result)[0]
    assert row.source_observations == 0
    assert row.arrival_observations > 0
    assert not row.pair_observable


def test_scene_model_forward_and_set_loss_are_finite():
    result = _result()
    snapshot = build_snapshot(result, _event_tick(1_000.0))
    batch = collate_snapshots([snapshot])
    model = SceneTemporalPassage(hidden_dim=32)
    prediction = model(
        batch["features"],
        batch["lengths"],
        batch["roles"],
        batch["meta"],
        batch["appearance"],
    )
    assert prediction["class_logits"].shape == (1, 4, 3)
    assert prediction["source_logits"].shape == (1, 4, 12)
    loss, parts = scene_set_loss(prediction, [snapshot])
    assert torch.isfinite(loss)
    assert parts["events"] == 1.0


def test_passage_proposal_training_does_not_require_endpoint_pointers():
    result = _result()
    cutoff = _event_tick(1_000.0)
    snapshot = build_snapshot(result, cutoff)
    assert snapshot.passage_target_times_ms == (1_000.0,)
    batch = collate_snapshots([snapshot])
    model = ScenePassageProposal(hidden_dim=32)
    prediction = model(
        batch["features"],
        batch["lengths"],
        batch["roles"],
        batch["meta"],
    )
    assert prediction["class_logits"].shape == (1, 4, 2)
    loss, parts = passage_proposal_loss(prediction, [snapshot])
    assert torch.isfinite(loss)
    assert parts["events"] == 1.0


def test_factorized_pairing_uses_appearance_not_scorer_identity():
    result = _result()
    snapshot = build_snapshot(result, 2700.0)
    assert len(snapshot.track_keys) >= 2

    source_role = "outside"
    arrival_role = "inside"
    source_index = next(i for i, key in enumerate(snapshot.track_keys) if key[0] == source_role)
    arrival_index = next(i for i, key in enumerate(snapshot.track_keys) if key[0] == arrival_role)
    matching = np.zeros(384, dtype=np.float32)
    matching[0] = 1.0
    galleries = list(snapshot.track_appearance_galleries)
    galleries[source_index] = (matching,)
    galleries[arrival_index] = (matching,)
    snapshot.track_appearance_galleries = tuple(galleries)

    # Scorer identities are intentionally made contradictory.  They are only
    # attached after the pair is chosen so this must not alter the track keys.
    actors = list(snapshot.track_actor_ids)
    actors[source_index] = "wrong-source-label"
    actors[arrival_index] = "wrong-arrival-label"
    snapshot.track_actor_ids = tuple(actors)
    paired = pair_event_hypotheses(
        snapshot,
        [{
            "direction": "entry",
            "timestamp_ms": 2200.0,
            "decision_timestamp_ms": 2700.0,
            "confidence": 0.9,
            "query_index": 0,
        }],
    )
    assert len(paired) == 1
    assert paired[0]["source_track_key"] == snapshot.track_keys[source_index]
    assert paired[0]["arrival_track_key"] == snapshot.track_keys[arrival_index]


def test_directionless_pairing_derives_direction_from_camera_order():
    snapshot = build_snapshot(_result(), 2700.0)
    outside_index = snapshot.track_keys.index(("outside", 10))
    inside_index = snapshot.track_keys.index(("inside", 20))
    matching = np.zeros(384, dtype=np.float32)
    matching[7] = 1.0
    galleries = [tuple() for _ in snapshot.track_appearance_galleries]
    galleries[outside_index] = (matching,)
    galleries[inside_index] = (matching,)
    snapshot.track_appearance_galleries = tuple(galleries)

    paired = pair_passage_hypotheses_directionless(
        snapshot,
        [{
            "timestamp_ms": 1_000.0,
            "decision_timestamp_ms": 1_500.0,
            "confidence": 0.9,
            "query_index": 0,
        }],
    )
    assert len(paired) == 1
    assert paired[0]["direction"] == "entry"
    assert paired[0]["source_track_key"] == ("outside", 10)
    assert paired[0]["arrival_track_key"] == ("inside", 20)


def test_explicit_tracklet_transfer_needs_completed_temporal_handoff():
    result = _result()
    # Make Alice's outside track end before her inside track starts. Bob still
    # overlaps across cameras and must therefore not become a completed transfer.
    snapshot = build_snapshot(result, 1_500.0)
    outside_index = snapshot.track_keys.index(("outside", 10))
    inside_index = snapshot.track_keys.index(("inside", 20))
    matching = np.zeros(384, dtype=np.float32)
    matching[11] = 1.0
    galleries = [tuple() for _ in snapshot.track_appearance_galleries]
    galleries[outside_index] = (matching,)
    galleries[inside_index] = (matching,)
    snapshot.track_appearance_galleries = tuple(galleries)

    transfers = explicit_tracklet_transfers(snapshot)
    assert len(transfers) == 1
    assert transfers[0]["direction"] == "entry"
    assert transfers[0]["source_track_key"] == ("outside", 10)
    assert transfers[0]["arrival_track_key"] == ("inside", 20)
    assert transfers[0]["transition_gap_ms"] == 150.0
    assert transfers[0]["timestamp_ms"] == 975.0


def test_causal_identity_side_passage_uses_only_observable_appearance():
    result = _result()
    matching = np.zeros(384, dtype=np.float32)
    matching[23] = 1.0
    for row in result["observations"]:
        if row["scorer_actor_id"] == "alice":
            row["appearance_embedding"] = matching.tolist()

    events, diagnostics = causal_identity_side_passages(result)
    assert len(events) == 1
    event = events[0]
    assert event["direction"] == "entry"
    assert event["source_track_key"] == ("outside", 10)
    assert event["arrival_track_key"] == ("inside", 20)
    assert event["decision_timestamp_ms"] == 1_450.0
    assert event["timestamp_ms"] == 975.0
    assert diagnostics["identity_states"] == 1
    assert diagnostics["gallery_vectors"] <= 10


def test_causal_identity_side_assignment_does_not_consult_scorer_actor_id():
    result = _result()
    matching = np.zeros(384, dtype=np.float32)
    matching[31] = 1.0
    for row in result["observations"]:
        if row["scorer_actor_id"] == "alice":
            row["appearance_embedding"] = matching.tolist()
    changed = copy.deepcopy(result)
    for row in changed["observations"]:
        if row.get("appearance_embedding") is not None:
            row["scorer_actor_id"] = "private-truth-was-changed"

    left, _left_diagnostics = causal_identity_side_passages(result)
    right, _right_diagnostics = causal_identity_side_passages(changed)
    decision_fields = (
        "direction",
        "timestamp_ms",
        "decision_timestamp_ms",
        "source_track_key",
        "arrival_track_key",
        "appearance_score",
    )
    assert [tuple(event[field] for field in decision_fields) for event in left] == [
        tuple(event[field] for field in decision_fields) for event in right
    ]


def test_causal_identity_side_future_appearance_cannot_rewrite_earlier_event():
    result = _result()
    matching = np.zeros(384, dtype=np.float32)
    matching[41] = 1.0
    for row in result["observations"]:
        if row["scorer_actor_id"] == "alice":
            row["appearance_embedding"] = matching.tolist()
    baseline, _ = causal_identity_side_passages(result)
    assert len(baseline) == 1

    future = _observation(
        role="inside",
        track_id=20,
        timestamp_ms=5_000.0,
        actor="alice",
        cx=400,
    )
    contradictory = np.zeros(384, dtype=np.float32)
    contradictory[42] = 1.0
    future["appearance_embedding"] = contradictory.tolist()
    result["observations"].append(future)
    after_future, _ = causal_identity_side_passages(result)

    assert after_future[0]["direction"] == baseline[0]["direction"]
    assert after_future[0]["source_track_key"] == baseline[0]["source_track_key"]
    assert after_future[0]["arrival_track_key"] == baseline[0]["arrival_track_key"]
    assert after_future[0]["timestamp_ms"] == baseline[0]["timestamp_ms"]
    assert after_future[0]["decision_timestamp_ms"] == baseline[0]["decision_timestamp_ms"]



def test_causal_identity_side_uses_current_source_visit_gallery():
    appearance_a = np.zeros(384, dtype=np.float32)
    appearance_a[70] = 1.0
    appearance_b = np.zeros(384, dtype=np.float32)
    appearance_b[71] = 1.0
    observations = [
        _observation(role="outside", track_id=10, timestamp_ms=0.0, actor="alice", cx=400),
        _observation(role="inside", track_id=20, timestamp_ms=100.0, actor="alice", cx=300),
        _observation(role="inside", track_id=20, timestamp_ms=5_000.0, actor="alice", cx=310),
        _observation(role="outside", track_id=30, timestamp_ms=6_000.0, actor="alice", cx=390),
    ]
    observations[0]["appearance_embedding"] = appearance_a.tolist()
    observations[1]["appearance_embedding"] = appearance_a.tolist()
    observations[2]["appearance_embedding"] = appearance_b.tolist()
    observations[3]["appearance_embedding"] = appearance_b.tolist()
    result = {"world": {"world_id": "visit-gallery"}, "truth": [], "observations": observations}

    events, _ = causal_identity_side_passages(result)

    assert [event["direction"] for event in events] == ["entry", "exit"]
    assert events[1]["source_track_key"] == ("inside", 20)
    assert events[1]["arrival_track_key"] == ("outside", 30)
    assert events[1]["timestamp_ms"] == 5_500.0


def test_causal_identity_side_does_not_bridge_beyond_frozen_appearance_history():
    matching = np.zeros(384, dtype=np.float32)
    matching[80] = 1.0
    source = _observation(role="outside", track_id=10, timestamp_ms=0.0, actor="alice", cx=400)
    arrival = _observation(
        role="inside",
        track_id=20,
        timestamp_ms=10_001.0,
        actor="alice",
        cx=300,
    )
    source["appearance_embedding"] = matching.tolist()
    arrival["appearance_embedding"] = matching.tolist()
    result = {"world": {"world_id": "stale-identity"}, "truth": [], "observations": [source, arrival]}

    events, diagnostics = causal_identity_side_passages(result)

    assert events == []
    assert diagnostics["peak_identity_states"] == 1
    assert diagnostics["peak_local_tracks"] == 1


def test_causal_identity_side_memory_is_bounded_by_frozen_history():
    matching = np.zeros(384, dtype=np.float32)
    matching[90] = 1.0
    observations = []
    for index in range(25):
        row = _observation(
            role="outside",
            track_id=100 + index,
            timestamp_ms=float(index * 10_001),
            actor=f"actor-{index}",
            cx=400,
        )
        row["appearance_embedding"] = matching.tolist()
        observations.append(row)
    result = {"world": {"world_id": "bounded-memory"}, "truth": [], "observations": observations}

    events, diagnostics = causal_identity_side_passages(result)

    assert events == []
    assert diagnostics["peak_identity_states"] == 1
    assert diagnostics["peak_local_tracks"] == 1
    assert diagnostics["identity_states"] == 1
    assert diagnostics["local_tracks"] == 1


def test_causal_identity_side_waits_for_frozen_decision_hold_before_binding():
    source = np.zeros(384, dtype=np.float32)
    source[100] = 1.0
    bad = np.zeros(384, dtype=np.float32)
    bad[101] = 1.0
    rows = [
        _observation(role="outside", track_id=10, timestamp_ms=0.0, actor="alice", cx=400),
        _observation(role="outside", track_id=10, timestamp_ms=300.0, actor="alice", cx=390),
        _observation(role="inside", track_id=20, timestamp_ms=1_000.0, actor="alice", cx=300),
        _observation(role="inside", track_id=20, timestamp_ms=1_200.0, actor="alice", cx=310),
        _observation(role="inside", track_id=20, timestamp_ms=1_300.0, actor="alice", cx=320),
    ]
    rows[0]["appearance_embedding"] = source.tolist()
    rows[1]["appearance_embedding"] = source.tolist()
    rows[2]["appearance_embedding"] = bad.tolist()
    rows[3]["appearance_embedding"] = source.tolist()
    rows[4]["appearance_embedding"] = source.tolist()
    result = {"world": {"world_id": "held-assignment"}, "truth": [], "observations": rows}

    events, _ = causal_identity_side_passages(result)

    assert len(events) == 1
    assert events[0]["direction"] == "entry"
    assert events[0]["decision_timestamp_ms"] == 1_400.0
    assert events[0]["appearance_score"] >= 0.5
