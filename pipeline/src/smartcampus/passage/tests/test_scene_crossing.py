from __future__ import annotations

from pathlib import Path

import pytest
import torch

from smartcampus.passage.scene_crossing import (
    BASE_PERSON_DIM,
    CAMERA_META_DIM,
    CAMERA_ROLES,
    CHECKPOINT_VERSION,
    DECODER_POLICY,
    DECISION_DELAY_MS,
    DIRECTIONS,
    EVENT_LANES,
    MAX_CAMERA_AGE_MS,
    MAX_PEOPLE,
    MAX_TRACK_STATES_PER_SLOT,
    MOTION_DIM,
    MOTION_HORIZONS_MS,
    MOTION_HISTORY_MAX_STATES,
    MOTION_MAX_GAP_MS,
    EVENT_LANE_REUSE_MS,
    OUTPUT_CONTRACT,
    PEAK_PROMINENCE,
    PEAK_REFRACTORY_MS,
    PERSON_EMBED_DIM,
    PERSON_DIM,
    PERSON_POOLING,
    PERSON_SET_SLOTS,
    SAMPLE_HZ,
    SAMPLE_POLICY,
    TEMPORAL_NORMALIZATION,
    SceneCrossingFeatureStream,
    SceneCrossingDecoder,
    SceneCrossingModel,
    SceneCrossingRuntime,
    load_scene_crossing_checkpoint,
)
from smartcampus.passage.training.scene_crossing import (
    EVENT_HEATMAP_RADIUS_MS,
    HARD_NEGATIVE_SEQUENCE_WEIGHT,
    SceneCrossingExample,
    _collate,
    _event_targets_for,
    _labels_for,
)
from smartcampus.passage.training.train import TruthEvent
from smartcampus.types import PersonTrack


def _checkpoint(path: Path, *, threshold: float = 0.8) -> Path:
    model = SceneCrossingModel()
    torch.save(
        {
            "checkpoint_version": CHECKPOINT_VERSION,
            "state_dict": model.state_dict(),
            "thresholds": [
                [threshold for _direction in DIRECTIONS] for _lane in EVENT_LANES
            ],
            "architecture": {
                "camera_roles": list(CAMERA_ROLES),
                "base_person_dim": BASE_PERSON_DIM,
                "motion_dim": MOTION_DIM,
                "motion_horizons_ms": list(MOTION_HORIZONS_MS),
                "motion_history_max_states": MOTION_HISTORY_MAX_STATES,
                "person_dim": PERSON_DIM,
                "person_embed_dim": PERSON_EMBED_DIM,
                "person_set_slots": PERSON_SET_SLOTS,
                "person_pooling": PERSON_POOLING,
                "event_lanes": list(EVENT_LANES),
                "event_lane_reuse_ms": EVENT_LANE_REUSE_MS,
                "max_people": MAX_PEOPLE,
                "camera_meta_dim": CAMERA_META_DIM,
                "sample_hz": SAMPLE_HZ,
                "sample_policy": SAMPLE_POLICY,
                "max_camera_age_ms": MAX_CAMERA_AGE_MS,
                "decision_delay_ms": DECISION_DELAY_MS,
                "output_contract": OUTPUT_CONTRACT,
                "temporal_normalization": TEMPORAL_NORMALIZATION,
                "decoder_policy": DECODER_POLICY,
                "motion_max_gap_ms": MOTION_MAX_GAP_MS,
                "max_track_states_per_slot": MAX_TRACK_STATES_PER_SLOT,
                "peak_refractory_ms": PEAK_REFRACTORY_MS,
                "peak_prominence": PEAK_PROMINENCE,
                "dilations": list(SceneCrossingModel.DILATIONS),
            },
            "training": {"data_policy": "synthetic_only"},
        },
        path,
    )
    return path


def _random_inputs(steps: int):
    people = torch.rand(1, steps, 2, MAX_PEOPLE, PERSON_DIM)
    people_mask = torch.rand(1, steps, 2, MAX_PEOPLE) > 0.55
    camera_meta = torch.rand(1, steps, 2, CAMERA_META_DIM)
    return people, people_mask, camera_meta


def test_scene_crossing_model_is_prefix_causal_and_padding_independent() -> None:
    torch.manual_seed(17)
    model = SceneCrossingModel().eval()
    people, people_mask, camera_meta = _random_inputs(24)
    padded_people = torch.cat(
        (people, torch.zeros(1, 40, 2, MAX_PEOPLE, PERSON_DIM)), dim=1
    )
    padded_mask = torch.cat(
        (people_mask, torch.zeros(1, 40, 2, MAX_PEOPLE, dtype=torch.bool)), dim=1
    )
    padded_meta = torch.cat(
        (camera_meta, torch.zeros(1, 40, 2, CAMERA_META_DIM)), dim=1
    )

    with torch.inference_mode():
        expected_event = model(people, people_mask, camera_meta)
        actual_event = model(
            padded_people,
            padded_mask,
            padded_meta,
        )

    assert expected_event.shape[-2:] == (len(DIRECTIONS), len(EVENT_LANES))
    assert torch.allclose(expected_event, actual_event[:, :24], atol=1e-6, rtol=1e-6)


def test_scene_crossing_person_pooling_is_permutation_invariant() -> None:
    torch.manual_seed(19)
    model = SceneCrossingModel().eval()
    people, people_mask, camera_meta = _random_inputs(12)
    permutation = torch.tensor([5, 2, 7, 0, 6, 1, 4, 3])

    with torch.inference_mode():
        expected = model(people, people_mask, camera_meta)
        actual = model(
            people[:, :, :, permutation],
            people_mask[:, :, :, permutation],
            camera_meta,
        )

    assert torch.allclose(expected, actual, atol=1e-6, rtol=1e-6)


def _event_logits(entry: float, exit: float) -> torch.Tensor:
    return torch.logit(torch.tensor((entry, exit), dtype=torch.float32))


def _target_index(timestamps: torch.Tensor, truth_ms: float) -> int:
    target_ms = float(truth_ms) + DECISION_DELAY_MS
    return next(
        index
        for index, timestamp in enumerate(timestamps.tolist())
        if float(timestamp) >= target_ms - 1e-9
    )


def test_scene_crossing_decoder_emits_one_event_at_local_peak() -> None:
    decoder = SceneCrossingDecoder(threshold=0.50)
    emitted = []
    for timestamp_ms, entry in ((1_400.0, 0.10), (1_450.0, 0.80), (1_500.0, 0.10)):
        emitted.extend(
            decoder.observe(
                timestamp_ms,
                _event_logits(entry, 0.10),
            )
        )

    assert len(emitted) == 1
    assert emitted[0].direction == "entry"
    assert emitted[0].confidence == pytest.approx(0.80)
    assert emitted[0].evidence_timestamp_ms == pytest.approx(
        1_450.0 - DECISION_DELAY_MS
    )
    assert emitted[0].decision_timestamp_ms == pytest.approx(1_500.0)


def test_scene_crossing_decoder_accepts_a_second_prominent_peak() -> None:
    decoder = SceneCrossingDecoder(threshold=0.50)
    emitted = []
    for timestamp_ms, entry in (
        (1_400.0, 0.10),
        (1_450.0, 0.85),
        (1_500.0, 0.10),
        (1_550.0, 0.10),
        (1_600.0, 0.80),
        (1_650.0, 0.10),
    ):
        emitted.extend(
            decoder.observe(
                timestamp_ms,
                _event_logits(entry, 0.10),
            )
        )

    assert [event.decision_timestamp_ms for event in emitted] == [1_500.0, 1_650.0]


def test_scene_crossing_decoder_supports_direction_specific_thresholds() -> None:
    decoder = SceneCrossingDecoder(threshold=(0.90, 0.50))
    emitted = []
    for timestamp_ms, score in ((1_400.0, 0.10), (1_450.0, 0.80), (1_500.0, 0.10)):
        emitted.extend(
            decoder.observe(
                timestamp_ms,
                _event_logits(score, score),
            )
        )

    assert [event.direction for event in emitted] == ["exit"]


def test_scene_crossing_decoder_rejects_a_shallow_ripple_without_prominence() -> None:
    decoder = SceneCrossingDecoder(threshold=0.50)
    emitted = []
    for index, entry in enumerate((0.10, 0.85, 0.60, 0.75, 0.60, 0.10)):
        emitted.extend(
            decoder.observe(
                1_400.0 + index * 50.0,
                _event_logits(entry, 0.10),
            )
        )

    assert len(emitted) == 1


def test_scene_crossing_incremental_inference_matches_full_model() -> None:
    torch.manual_seed(23)
    model = SceneCrossingModel().eval()
    people, people_mask, camera_meta = _random_inputs(80)

    with torch.inference_mode():
        full_event = model(people, people_mask, camera_meta)
        state = model.new_step_state()
        stepped_event = torch.stack(
            [model.forward_step(
                people[0, index],
                people_mask[0, index],
                camera_meta[0, index],
                state,
            ) for index in range(80)]
        )

    assert torch.allclose(full_event[0], stepped_event, atol=1e-5, rtol=1e-5)


def test_scene_crossing_feature_stream_distinguishes_empty_from_missing() -> None:
    stream = SceneCrossingFeatureStream()
    stream.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=0.0,
        frame_size=(1920, 1080),
        person_tracks=(),
    )
    first = stream.advance(0.0)

    assert first is not None
    assert first.camera_meta[0, 0].item() == 1.0
    assert first.camera_meta[0, 3].item() == 0.0
    assert first.camera_meta[1, 0].item() == 0.0

    stale = stream.advance(MAX_CAMERA_AGE_MS + 100.0)
    assert stale is not None
    assert stale.camera_meta[0, 0].item() == 0.0


def test_scene_crossing_feature_clock_holds_twenty_hz_on_thirty_fps_input() -> None:
    stream = SceneCrossingFeatureStream()
    emitted_ms = []
    for frame_index in range(7):
        timestamp_ms = frame_index * 1_000.0 / 30.0
        frame = stream.advance(timestamp_ms)
        if frame is not None:
            emitted_ms.append(frame.timestamp_ms)

    assert emitted_ms == pytest.approx(
        [0.0, 1_000.0 / 15.0, 100.0, 500.0 / 3.0, 200.0]
    )


def test_scene_crossing_feature_stream_packs_pose_and_tracker_observation() -> None:
    pose = tuple((20.0 + index, 30.0 + index, 0.9) for index in range(17))
    track = PersonTrack(
        track_id=7,
        bbox=(10, 20, 110, 220),
        confidence=0.8,
        pose_keypoints=pose,
        association_stage="high",
        association_cost=0.2,
        association_margin=0.4,
        association_reciprocal=True,
    )
    stream = SceneCrossingFeatureStream()
    stream.observe_stream(
        slot_id="B",
        camera_role="outside",
        timestamp_ms=50.0,
        frame_size=(1920, 1080),
        person_tracks=(track,),
    )
    frame = stream.advance(50.0)

    assert frame is not None
    assert frame.people_mask[1, 0]
    assert frame.people[1, 0].shape[0] == PERSON_DIM
    assert frame.camera_meta[1, 0].item() == 1.0
    assert frame.camera_meta[1, 3].item() == pytest.approx(1.0 / MAX_PEOPLE)


def test_scene_crossing_feature_stream_adds_camera_local_track_motion() -> None:
    stream = SceneCrossingFeatureStream()
    first = PersonTrack(track_id=3, bbox=(100, 100, 300, 500), confidence=0.8)
    second = PersonTrack(track_id=3, bbox=(140, 120, 340, 520), confidence=0.9)
    lifecycle = {"active_track_ids": [3], "lost_track_ids": []}
    stream.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=0.0,
        frame_size=(1000, 1000),
        person_tracks=(first,),
        tracker_lifecycle=lifecycle,
    )
    stream.advance(0.0)
    stream.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=100.0,
        frame_size=(1000, 1000),
        person_tracks=(second,),
        tracker_lifecycle=lifecycle,
    )
    frame = stream.advance(100.0)

    assert frame is not None
    motion = frame.people[0, 0, BASE_PERSON_DIM:]
    assert motion.shape[0] == MOTION_DIM
    assert motion[0].item() == 1.0
    assert motion[1].item() == pytest.approx(0.4)
    assert motion[2].item() > 0.0
    assert motion[3].item() > 0.0
    assert motion[6].item() == pytest.approx(0.1)


def test_scene_crossing_checkpoint_binds_synthetic_contract(tmp_path: Path) -> None:
    path = _checkpoint(tmp_path / "scene-crossing.pt")
    model, metadata, sha256 = load_scene_crossing_checkpoint(path)
    runtime = SceneCrossingRuntime(checkpoint_path=path, run_id="test")

    assert isinstance(model, SceneCrossingModel)
    assert metadata["checkpoint_version"] == CHECKPOINT_VERSION
    assert metadata["thresholds"] == [[0.8, 0.8], [0.8, 0.8]]
    assert runtime.snapshot()["mode"] == "scene_crossing"
    assert runtime.snapshot()["thresholds"] == [[0.8, 0.8], [0.8, 0.8]]
    assert len(sha256) == 64


def test_scene_crossing_checkpoint_rejects_real_fitted_provenance(tmp_path: Path) -> None:
    path = _checkpoint(tmp_path / "scene-crossing.pt")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload["training"] = {"data_policy": "recorded"}
    torch.save(payload, path)

    with pytest.raises(ValueError, match="training.data_policy"):
        load_scene_crossing_checkpoint(path)


def test_scene_crossing_labels_keep_close_same_direction_crossings_on_distinct_ticks() -> None:
    timestamps = torch.arange(0.0, 4_001.0, 100.0, dtype=torch.float64)
    truth = (
        TruthEvent("world", "crowded", "a", "entry", 1_000.0),
        TruthEvent("world", "crowded", "b", "exit", 1_100.0),
        TruthEvent("world", "crowded", "c", "entry", 1_450.0),
        TruthEvent("world", "crowded", "d", "entry", 2_500.0),
    )

    labels = _labels_for(timestamps, truth)

    assert labels[_target_index(timestamps, 1_000.0), 0, 0].item() == 1
    assert labels[_target_index(timestamps, 1_450.0), 0, 1].item() == 1
    assert labels[_target_index(timestamps, 1_100.0), 1, 0].item() == 1
    assert labels[_target_index(timestamps, 2_500.0), 0, 0].item() == 1
    assert (labels[:, 0, 0] >= 1.0 - 1e-6).sum().item() == 2
    assert (labels[:, 0, 1] >= 1.0 - 1e-6).sum().item() == 1
    assert (labels[:, 1, 0] >= 1.0 - 1e-6).sum().item() == 1
    assert (labels[:, 1, 1] >= 1.0 - 1e-6).sum().item() == 0


def test_scene_crossing_targets_keep_eighty_ms_same_direction_gap_separate() -> None:
    timestamps = torch.arange(0.0, 3_001.0, 50.0, dtype=torch.float64)
    truth = (
        TruthEvent("world", "crowded", "a", "entry", 1_000.0),
        TruthEvent("world", "crowded", "b", "entry", 1_080.0),
    )

    labels = _event_targets_for(timestamps, truth)
    primary = labels[:, 0, 0]
    overflow = labels[:, 0, 1]
    first_index = _target_index(timestamps, 1_000.0)
    second_index = _target_index(timestamps, 1_080.0)

    assert (primary >= 1.0 - 1e-6).sum().item() == 1
    assert primary[first_index].item() == 1
    assert 0.0 < primary[second_index].item() < 1.0
    assert (overflow >= 1.0 - 1e-6).sum().item() == 1
    assert overflow[second_index].item() == 1


def test_scene_crossing_targets_represent_same_tick_pair_with_overflow() -> None:
    timestamps = torch.arange(0.0, 3_001.0, 50.0, dtype=torch.float64)
    truth = (
        TruthEvent("world", "crowded", "a", "entry", 1_001.0),
        TruthEvent("world", "crowded", "b", "entry", 1_040.0),
    )

    labels = _event_targets_for(timestamps, truth)
    target_index = _target_index(timestamps, 1_001.0)

    assert (labels[:, 0, 0] >= 1.0 - 1e-6).sum().item() == 1
    assert labels[target_index, 0, 0].item() == 1
    assert (labels[:, 0, 1] >= 1.0 - 1e-6).sum().item() == 1
    assert labels[target_index, 0, 1].item() == 1


def test_scene_crossing_targets_keep_close_opposite_directions_separate() -> None:
    timestamps = torch.arange(0.0, 3_001.0, 50.0, dtype=torch.float64)
    truth = (
        TruthEvent("world", "crowded", "a", "exit", 1_000.0),
        TruthEvent("world", "crowded", "a", "entry", 1_080.0),
    )

    labels = _event_targets_for(timestamps, truth)

    assert (labels[:, 0, 0] >= 1.0 - 1e-6).sum().item() == 1
    assert (labels[:, 1, 0] >= 1.0 - 1e-6).sum().item() == 1
    assert labels[:, :, 1].sum().item() == 0
    assert labels[_target_index(timestamps, 1_080.0), 0, 0].item() == 1
    assert labels[_target_index(timestamps, 1_000.0), 1, 0].item() == 1


def test_scene_crossing_targets_use_bounded_soft_heatmap_around_event_center() -> None:
    timestamps = torch.arange(0.0, 3_001.0, 50.0, dtype=torch.float64)
    truth = (TruthEvent("world", "ordinary", "a", "entry", 1_000.0),)

    labels = _event_targets_for(timestamps, truth)
    center = _target_index(timestamps, 1_000.0)
    tick_ms = float(timestamps[1] - timestamps[0])
    inside_radius = center + int(EVENT_HEATMAP_RADIUS_MS // tick_ms)
    outside_radius = inside_radius + 1

    assert labels[center, 0, 0].item() == 1.0
    assert 0.0 < labels[center + 1, 0, 0].item() < 1.0
    assert labels[inside_radius, 0, 0].item() > 0.0
    assert labels[outside_radius, 0, 0].item() == 0.0


def test_scene_crossing_collate_upweights_truth_free_sequences() -> None:
    timestamps = torch.tensor((0.0, 50.0), dtype=torch.float64)
    people = torch.zeros(
        (2, len(CAMERA_ROLES), MAX_PEOPLE, PERSON_DIM), dtype=torch.float32
    )
    people_mask = torch.zeros(
        (2, len(CAMERA_ROLES), MAX_PEOPLE), dtype=torch.bool
    )
    camera_meta = torch.zeros(
        (2, len(CAMERA_ROLES), CAMERA_META_DIM), dtype=torch.float32
    )
    event_labels = torch.zeros(
        (2, len(DIRECTIONS), len(EVENT_LANES)), dtype=torch.float32
    )
    negative = SceneCrossingExample(
        world_id="negative",
        family="reverse_edge_negative",
        timestamps_ms=timestamps,
        people=people,
        people_mask=people_mask,
        camera_meta=camera_meta,
        event_labels=event_labels,
        truth_events=(),
        observable_event_keys=frozenset(),
    )
    positive_truth = (TruthEvent("positive", "ordinary", "a", "entry", 0.0),)
    positive = SceneCrossingExample(
        world_id="positive",
        family="ordinary",
        timestamps_ms=timestamps,
        people=people,
        people_mask=people_mask,
        camera_meta=camera_meta,
        event_labels=event_labels,
        truth_events=positive_truth,
        observable_event_keys=frozenset(),
    )

    *_inputs, valid, train_weights = _collate((negative, positive))

    assert valid.all()
    assert torch.all(train_weights[0] == HARD_NEGATIVE_SEQUENCE_WEIGHT)
    assert torch.all(train_weights[1] == 1.0)
