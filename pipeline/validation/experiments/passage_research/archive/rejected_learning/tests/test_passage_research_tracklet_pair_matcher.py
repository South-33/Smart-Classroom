from __future__ import annotations

import numpy as np
import torch

from pipeline.validation.experiments.passage_research.archive.rejected_learning.scene_temporal_passage import (
    EventTarget,
    FEATURE_NAMES,
    SceneSnapshot,
)
from pipeline.validation.experiments.passage_research.archive.rejected_learning.tracklet_pair_matcher import (
    ScoredTrackletPair,
    TrackletPairCandidate,
    TrackletPairScorer,
    causal_tracklet_pair_candidates,
    collate_pair_examples,
    first_observable_pair_supervision,
    labelled_pair_examples,
    mutual_unambiguous_positive_pairs,
    pair_logits,
    scored_pairs_to_transfers,
    without_scorer_actor_ids,
)


def _unit(index: int) -> np.ndarray:
    value = np.zeros(384, dtype=np.float32)
    value[index] = 1.0
    return value


def _snapshot(*, overlapping: bool = False) -> SceneSnapshot:
    tracks = 3
    observations = 4
    features = torch.zeros(tracks, observations, len(FEATURE_NAMES), dtype=torch.float32)
    for track_index in range(tracks):
        for row in range(observations):
            features[track_index, row, 0] = 0.1 * (track_index + 1) + 0.01 * row
            features[track_index, row, 1] = 0.2 + 0.02 * row
            features[track_index, row, 4] = 0.9
            features[track_index, row, 6] = 0.1
            features[track_index, row, 8] = 1.0
            features[track_index, row, 12] = 0.3
            features[track_index, row, 13] = 1.0
            features[track_index, row, 14] = 1.0
    inside_start = 50.0 if overlapping else 200.0
    return SceneSnapshot(
        world_id="pair-test",
        cutoff_ms=500.0,
        track_features=features,
        track_lengths=torch.tensor([4, 4, 4], dtype=torch.long),
        track_roles=torch.tensor([0, 1, 1], dtype=torch.long),
        track_meta=torch.tensor(
            [[0.10, 0.05, 0.50], [0.05, 0.05, 0.50], [0.04, 0.05, 0.50]],
            dtype=torch.float32,
        ),
        track_appearance=torch.stack(
            [torch.from_numpy(_unit(1)), torch.from_numpy(_unit(1)), torch.from_numpy(_unit(2))]
        ),
        track_appearance_galleries=((_unit(1),), (_unit(1),), (_unit(2),)),
        track_time_bounds_ms=((0.0, 100.0), (inside_start, 300.0), (220.0, 320.0)),
        track_keys=(("outside", 10), ("inside", 20), ("inside", 30)),
        track_actor_ids=("alice", "alice", "bob"),
        targets=(
            EventTarget(
                actor_id="alice",
                direction="entry",
                truth_timestamp_ms=150.0,
                source_index=0,
                arrival_index=1,
            ),
        ),
        passage_target_times_ms=(150.0,),
    )


def test_pair_labels_expand_one_crossing_into_hard_negatives():
    examples = labelled_pair_examples(_snapshot())

    assert len(examples) == 2
    assert [example.label for example in examples] == [1, 0]
    assert all(example.candidate.direction == "entry" for example in examples)


def test_pair_candidates_require_completed_nonoverlapping_handoff():
    candidates = causal_tracklet_pair_candidates(_snapshot(overlapping=True))

    assert {(item.outside_index, item.inside_index) for item in candidates} == {(0, 2)}


def test_pair_model_is_small_and_forward_loss_inputs_are_finite():
    examples = labelled_pair_examples(_snapshot())
    batch = collate_pair_examples(examples)
    model = TrackletPairScorer()

    logits = pair_logits(model, batch)

    assert logits.shape == (2, 2)
    assert torch.isfinite(logits).all()
    assert sum(parameter.numel() for parameter in model.parameters()) < 15_000


def test_scorer_actor_ids_cannot_change_pair_features_or_logits():
    torch.manual_seed(11)
    original = _snapshot()
    scrubbed = without_scorer_actor_ids(original)
    left = collate_pair_examples(labelled_pair_examples(original))
    right = collate_pair_examples(labelled_pair_examples(scrubbed))
    model = TrackletPairScorer().eval()

    for key in ("outside_features", "outside_lengths", "inside_features", "inside_lengths", "pair_scalars"):
        assert torch.equal(left[key], right[key])
    with torch.no_grad():
        assert torch.equal(pair_logits(model, left), pair_logits(model, right))


def test_pairing_abstains_on_any_positive_competitor():
    first = TrackletPairCandidate(0, 1, 0, 1, "entry", 100.0, 150.0)
    second = TrackletPairCandidate(0, 2, 0, 2, "entry", 110.0, 155.0)
    scored = [
        ScoredTrackletPair(first, positive_logit=1.0, negative_logit=0.0, probability=0.73, appearance_score=0.8),
        ScoredTrackletPair(second, positive_logit=0.2, negative_logit=0.0, probability=0.55, appearance_score=0.8),
    ]

    assert mutual_unambiguous_positive_pairs(scored) == []


def test_first_observable_supervision_waits_until_slow_handoff_exists():
    embedding = _unit(5).tolist()
    result = {
        "world": {
            "world_id": "slow-label",
            "actors": [{"actor_id": "alice", "start_ms": 0.0, "end_ms": 2_400.0}],
        },
        "truth": [
            {
                "world_id": "slow-label",
                "actor_id": "alice",
                "direction": "entry",
                "timestamp_ms": 1_000.0,
            }
        ],
        "observations": [
            {
                "camera_role": "outside",
                "track_id": 10,
                "timestamp_ms": 900.0,
                "bbox": [100.0, 100.0, 160.0, 260.0],
                "frame_size": [640, 480],
                "detection_confidence": 0.9,
                "association": {"stage": "high", "cost": 0.1, "margin": 0.4, "reciprocal": True},
                "appearance_embedding": embedding,
                "scorer_actor_id": "alice",
            },
            {
                "camera_role": "outside",
                "track_id": 10,
                "timestamp_ms": 1_300.0,
                "bbox": [110.0, 100.0, 170.0, 260.0],
                "frame_size": [640, 480],
                "detection_confidence": 0.9,
                "association": {"stage": "high", "cost": 0.1, "margin": 0.4, "reciprocal": True},
                "appearance_embedding": embedding,
                "scorer_actor_id": "alice",
            },
            {
                "camera_role": "inside",
                "track_id": 20,
                "timestamp_ms": 1_700.0,
                "bbox": [300.0, 100.0, 360.0, 260.0],
                "frame_size": [640, 480],
                "detection_confidence": 0.9,
                "association": {"stage": "high", "cost": 0.1, "margin": 0.4, "reciprocal": True},
                "appearance_embedding": embedding,
                "scorer_actor_id": "alice",
            },
        ],
    }

    supervision = first_observable_pair_supervision(result, negative_per_world=0)

    assert supervision.truth_count == 1
    assert supervision.supervised_truth_count == 1
    assert supervision.positive_examples == 1
    positive = next(example for example in supervision.examples if example.label == 1)
    assert positive.snapshot.cutoff_ms >= 1_700.0
    assert positive.candidate.direction == "entry"


def test_transfer_decision_does_not_depend_on_scorer_actor_ids():
    snapshot = _snapshot()
    candidate = causal_tracklet_pair_candidates(snapshot)[0]
    scored = [
        ScoredTrackletPair(
            candidate,
            positive_logit=2.0,
            negative_logit=-1.0,
            probability=0.95,
            appearance_score=1.0,
        )
    ]
    left = scored_pairs_to_transfers(snapshot, scored)
    right = scored_pairs_to_transfers(without_scorer_actor_ids(snapshot), scored)

    decision_fields = (
        "direction",
        "timestamp_ms",
        "decision_timestamp_ms",
        "confidence",
        "source_track_key",
        "arrival_track_key",
        "appearance_score",
        "transition_gap_ms",
        "pair_margin",
    )
    assert [left[0][field] for field in decision_fields] == [right[0][field] for field in decision_fields]
    assert left[0]["scorer_actor_id"] == "alice"
    assert right[0]["scorer_actor_id"] is None
