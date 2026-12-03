from __future__ import annotations

from pathlib import Path

import pytest
import torch

from pipeline.passage.scene_crossing import (
    BASE_PERSON_DIM,
    CAMERA_META_DIM,
    CAMERA_ROLES,
    CHECKPOINT_VERSION,
    DECODER_POLICY,
    DECISION_DELAY_MS,
    DIRECTIONS,
    DecodedCrossing,
    EVENT_LANES,
    EVENT_SUPPORT_ENTRY_SOURCE_MAX_ABS_NORMALIZED_VX,
    HANDOFF_AMBIGUITY_CHECKPOINT_VERSION,
    HANDOFF_AMBIGUITY_GATE_POLICY,
    HANDOFF_FIFO_CHECKPOINT_VERSION,
    HANDOFF_FIFO_POLICY,
    HANDOFF_LIFECYCLE_EVENT_DIM,
    HANDOFF_LIFECYCLE_EVENT_FEATURES_PER_BUCKET,
    HANDOFF_LIFECYCLE_GEOMETRY_POLICY,
    HANDOFF_TRANSITION_MAX_AGE_MS,
    LIFECYCLE_EVENT_DIM,
    MAX_CAMERA_AGE_MS,
    MAX_PEOPLE,
    MAX_TRACK_STATES_PER_SLOT,
    LOST_TRACKLET_MAX_AGE_MS,
    LOST_TRACKLET_POLICY,
    HISTORY_SET_CHECKPOINT_VERSION,
    HISTORY_SET_POLICY,
    RETIRED_MEMORY_CHECKPOINT_VERSION,
    RETIRED_MEMORY_DIRECTIONAL_EXIT_ONLY,
    RETIRED_MEMORY_TRACKLET_POLICY,
    RETIRED_TRACKLET_MAX_AGE_MS,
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
    SceneCrossingFrame,
    SceneCrossingDecoder,
    SceneCrossingDirectionalModel,
    SceneCrossingHandoffFifoDirectionalModel,
    SceneCrossingHistorySetDirectionalModel,
    SceneCrossingModel,
    SceneCrossingRuntime,
    SceneCrossingSettlement,
    _EndpointLifecycleEdge,
    _EndpointTrackSnapshot,
    load_scene_crossing_checkpoint,
)
from pipeline.passage.training.scene_crossing import (
    EVENT_HEATMAP_RADIUS_MS,
    EVENT_SUPPORT_MAX_DELAY_MS,
    HARD_NEGATIVE_SEQUENCE_WEIGHT,
    SOURCE_PRESERVATION_FULL,
    SOURCE_PRESERVATION_NOINCREASE,
    SOURCE_PRESERVATION_NONE,
    SUPERVISION_CAUSAL_SUPPORT,
    SceneCrossingExample,
    _atomic_torch_save,
    _batched_logits_for_examples,
    _example_cache_binding,
    _collate,
    _collate_with_teacher,
    _event_focal_loss,
    _event_positive_weights,
    _event_targets_for,
    _source_preservation_kl,
    _supervision_for,
    _SequenceDataset,
    _TeacherLogitDataset,
    train_model,
)
from pipeline.passage.training.curriculum import DEFAULT_COUNTS
from pipeline.passage.training.train import TruthEvent
from pipeline.runtime.types import PersonTrack


def test_scene_crossing_atomic_cache_save_publishes_complete_payload(tmp_path: Path) -> None:
    path = tmp_path / "dataset.pt"
    payload = {"binding": {"split": "atomic"}, "examples": [torch.arange(4)]}

    _atomic_torch_save(payload, path)

    assert path.exists()
    assert not list(tmp_path.glob(".*.tmp"))
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    assert loaded["binding"] == payload["binding"]
    assert torch.equal(loaded["examples"][0], payload["examples"][0])


def test_scene_crossing_datasets_preserve_lazy_example_sequence() -> None:
    class LazyExamples:
        def __init__(self) -> None:
            self.loads = 0

        def __len__(self) -> int:
            return 1

        def __getitem__(self, index: int) -> SceneCrossingExample:
            if index != 0:
                raise IndexError(index)
            self.loads += 1
            steps = 1
            labels = torch.zeros((steps, len(DIRECTIONS), len(EVENT_LANES)))
            return SceneCrossingExample(
                world_id="lazy-example",
                family="ordinary",
                timestamps_ms=torch.zeros(steps, dtype=torch.float64),
                people=torch.zeros(steps, len(CAMERA_ROLES), MAX_PEOPLE, PERSON_DIM),
                people_mask=torch.zeros(
                    steps, len(CAMERA_ROLES), MAX_PEOPLE, dtype=torch.bool
                ),
                camera_meta=torch.zeros(steps, len(CAMERA_ROLES), CAMERA_META_DIM),
                event_labels=labels,
                event_supervision_mask=torch.ones_like(labels),
                truth_events=(),
                observable_event_keys=frozenset(),
            )

    examples = LazyExamples()
    sequence_dataset = _SequenceDataset(examples)
    teacher_dataset = _TeacherLogitDataset(
        examples,
        (torch.zeros(1, len(DIRECTIONS), len(EVENT_LANES)),),
    )

    assert examples.loads == 0
    assert sequence_dataset.examples is examples
    assert teacher_dataset.examples is examples
    assert sequence_dataset[0].world_id == "lazy-example"
    assert teacher_dataset[0][0].world_id == "lazy-example"
    assert examples.loads == 2


def test_scene_crossing_atomic_cache_save_keeps_previous_cache_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "dataset.pt"
    original = {"binding": {"split": "original"}, "examples": [torch.tensor([1.0])]}
    torch.save(original, path)

    real_save = torch.save

    def fail_after_partial_write(payload, destination, *args, **kwargs):
        real_save({"partial": True}, destination)
        raise RuntimeError("injected cache write failure")

    monkeypatch.setattr(torch, "save", fail_after_partial_write)

    with pytest.raises(RuntimeError, match="injected cache write failure"):
        _atomic_torch_save({"binding": {"split": "replacement"}}, path)

    loaded = torch.load(path, map_location="cpu", weights_only=True)
    assert loaded["binding"] == original["binding"]
    assert not list(tmp_path.glob(".*.tmp"))


def test_scene_crossing_reconstruction_specs_are_cache_bound_without_changing_base_cache() -> None:
    base = _example_cache_binding(
        split="cache-test",
        counts=DEFAULT_COUNTS,
        seed=17,
    )
    spec = {
        "case_id": "replacement",
        "synthetic_family": {"status": "reproducing"},
    }
    reconstructed = _example_cache_binding(
        split="cache-test",
        counts=DEFAULT_COUNTS,
        seed=17,
        family_specs=(spec,),
        family_count=12,
    )
    changed = _example_cache_binding(
        split="cache-test",
        counts=DEFAULT_COUNTS,
        seed=17,
        family_specs=({**spec, "case_id": "replacement-v2"},),
        family_count=12,
    )

    assert "reconstruction" not in base
    assert reconstructed["reconstruction"]["family_count"] == 12
    assert reconstructed["reconstruction"]["case_ids"] == ["replacement"]
    assert reconstructed != changed


def test_scene_crossing_retired_memory_is_cache_bound_without_changing_v46_cache() -> None:
    base = _example_cache_binding(
        split="cache-test",
        counts=DEFAULT_COUNTS,
        seed=17,
    )
    retired = _example_cache_binding(
        split="cache-test",
        counts=DEFAULT_COUNTS,
        seed=17,
        retain_retired_tracklets=True,
    )

    assert "feature_stream" not in base
    assert retired["feature_stream"] == {"retain_retired_tracklets": True}
    assert retired != base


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
                "lost_tracklet_policy": LOST_TRACKLET_POLICY,
                "lost_tracklet_max_age_ms": LOST_TRACKLET_MAX_AGE_MS,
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


def test_directional_scene_checkpoint_preserves_functions_and_streaming(tmp_path: Path) -> None:
    path = _checkpoint(tmp_path / "directional.pt")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    entry = SceneCrossingModel().eval()
    exit = SceneCrossingModel().eval()
    # The deployed exit function excludes detector confidence, pose and
    # association diagnostics, while the entry function keeps its inputs.
    with torch.no_grad():
        exit.person[0].weight[:, 6:68].zero_()
    model = SceneCrossingDirectionalModel().eval()
    model.load_state_dict({**entry.state_dict(), **{"exit_expert." + k: v for k, v in exit.state_dict().items()}})
    payload["state_dict"] = model.state_dict()
    payload["architecture"]["direction_experts"] = 2
    torch.save(payload, path)
    loaded, _, _ = load_scene_crossing_checkpoint(path)
    people, mask, camera = _random_inputs(144)
    with torch.inference_mode():
        expected = torch.stack((entry(people, mask, camera)[..., 0, :], exit(people, mask, camera)[..., 1, :]), dim=-2)
        assert torch.equal(loaded(people, mask, camera), expected)
        state = loaded.new_step_state()
        actual = torch.stack([loaded.forward_step(people[0, i], mask[0, i], camera[0, i], state,
                                                   torch.zeros(LIFECYCLE_EVENT_DIM)) for i in range(143)]).unsqueeze(0)
        assert torch.allclose(actual, expected[:, :143], atol=1e-5, rtol=1e-5)
        fresh = loaded.new_step_state()
        assert torch.equal(loaded.forward_step(people[0, 0], mask[0, 0], camera[0, 0], fresh), actual[0, 0])
        tail = loaded.forward_step(people[0, 143], mask[0, 143], camera[0, 143], state)
        assert torch.allclose(tail, expected[0, 143], atol=1e-5, rtol=1e-5)
        changed = people.clone()
        changed[..., 6:68] = torch.randn_like(changed[..., 6:68]) * 20
        assert torch.equal(loaded(changed, mask, camera)[..., 1, :], expected[..., 1, :])
        assert not torch.equal(loaded(changed, mask, camera)[..., 0, :], expected[..., 0, :])
        with pytest.raises(ValueError, match="entry and exit state"):
            loaded.forward_step(people[0, 0], mask[0, 0], camera[0, 0], entry.new_step_state())
    for count in (1, 2.0, 3, True):
        payload["architecture"]["direction_experts"] = count
        torch.save(payload, path)
        with pytest.raises(ValueError, match="two V46/V56 experts"):
            load_scene_crossing_checkpoint(path)


def test_handoff_fifo_checkpoint_has_batch_stream_parity(tmp_path: Path) -> None:
    path = _checkpoint(tmp_path / "directional-handoff-fifo.pt")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    source = SceneCrossingDirectionalModel().eval()
    model = SceneCrossingHandoffFifoDirectionalModel().eval()
    model.load_state_dict(source.state_dict(), strict=False)
    torch.manual_seed(20261107)
    with torch.no_grad():
        model.transition_input.weight.normal_(mean=0.0, std=0.03)
        model.transition_head.weight.normal_(mean=0.0, std=0.03)
    payload["checkpoint_version"] = HANDOFF_FIFO_CHECKPOINT_VERSION
    payload["state_dict"] = model.state_dict()
    payload["architecture"].update(
        {
            "direction_experts": 2,
            "handoff_fifo_policy": HANDOFF_FIFO_POLICY,
            "handoff_lifecycle_geometry_policy": HANDOFF_LIFECYCLE_GEOMETRY_POLICY,
            "handoff_lifecycle_event_dim": HANDOFF_LIFECYCLE_EVENT_DIM,
            "handoff_transition_hidden_dim": 16,
            "handoff_transition_max_age_ms": HANDOFF_TRANSITION_MAX_AGE_MS,
        }
    )
    torch.save(payload, path)

    loaded, metadata, _ = load_scene_crossing_checkpoint(path)
    assert isinstance(loaded, SceneCrossingHandoffFifoDirectionalModel)
    assert metadata["checkpoint_version"] == HANDOFF_FIFO_CHECKPOINT_VERSION
    people, mask, camera = _random_inputs(72)
    lifecycle = torch.zeros(1, 72, HANDOFF_LIFECYCLE_EVENT_DIM)
    shaped = lifecycle.reshape(
        1,
        72,
        len(CAMERA_ROLES),
        2,
        HANDOFF_LIFECYCLE_EVENT_FEATURES_PER_BUCKET,
    )
    inside = CAMERA_ROLES.index("inside")
    outside = CAMERA_ROLES.index("outside")
    birth = 0
    loss = 1
    shaped[0, 5, inside, loss, 0] = 0.125
    shaped[0, 5, inside, loss, 6:10] = torch.tensor((0.2, 0.5, 0.4, 0.5))
    shaped[0, 11, outside, birth, 0] = 0.125
    shaped[0, 11, outside, birth, 6:10] = torch.tensor((0.3, 0.5, 0.4, 0.5))
    with torch.inference_mode():
        expected = loaded(people, mask, camera, lifecycle)
        base = SceneCrossingDirectionalModel.forward(
            loaded, people, mask, camera, lifecycle
        )
        state = loaded.new_step_state()
        actual = torch.stack(
            [
                loaded.forward_step(
                    people[0, index],
                    mask[0, index],
                    camera[0, index],
                    state,
                    lifecycle[0, index],
                    timestamp_ms=index * 50.0,
                )
                for index in range(72)
            ]
        ).unsqueeze(0)
    assert torch.allclose(actual, expected, atol=3e-6, rtol=1e-6)
    assert float((expected - base).abs().max()) > 1e-6
    runtime = SceneCrossingRuntime(checkpoint_path=path, run_id="handoff-fifo")
    assert runtime.features.endpoint_lifecycle_geometry is True


def test_handoff_ambiguity_checkpoint_gates_partial_consumption(tmp_path: Path) -> None:
    path = _checkpoint(tmp_path / "directional-handoff-ambiguity.pt")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    source = SceneCrossingDirectionalModel().eval()
    model = SceneCrossingHandoffFifoDirectionalModel(
        ambiguity_gate_policy=HANDOFF_AMBIGUITY_GATE_POLICY
    ).eval()
    model.load_state_dict(source.state_dict(), strict=False)
    torch.manual_seed(2026127604)
    with torch.no_grad():
        model.transition_input.weight.normal_(mean=0.0, std=0.03)
        model.transition_head.weight.normal_(mean=0.0, std=0.03)
    payload["checkpoint_version"] = HANDOFF_AMBIGUITY_CHECKPOINT_VERSION
    payload["state_dict"] = model.state_dict()
    payload["architecture"].update(
        {
            "direction_experts": 2,
            "handoff_fifo_policy": HANDOFF_FIFO_POLICY,
            "handoff_lifecycle_geometry_policy": HANDOFF_LIFECYCLE_GEOMETRY_POLICY,
            "handoff_lifecycle_event_dim": HANDOFF_LIFECYCLE_EVENT_DIM,
            "handoff_transition_hidden_dim": 16,
            "handoff_transition_max_age_ms": HANDOFF_TRANSITION_MAX_AGE_MS,
            "handoff_ambiguity_gate_policy": HANDOFF_AMBIGUITY_GATE_POLICY,
        }
    )
    torch.save(payload, path)

    loaded, metadata, _ = load_scene_crossing_checkpoint(path)
    assert isinstance(loaded, SceneCrossingHandoffFifoDirectionalModel)
    assert metadata["checkpoint_version"] == HANDOFF_AMBIGUITY_CHECKPOINT_VERSION
    assert loaded.ambiguity_gate_policy == HANDOFF_AMBIGUITY_GATE_POLICY
    people, mask, camera = _random_inputs(40)
    lifecycle = torch.zeros(1, 40, HANDOFF_LIFECYCLE_EVENT_DIM)
    shaped = lifecycle.reshape(
        1,
        40,
        len(CAMERA_ROLES),
        2,
        HANDOFF_LIFECYCLE_EVENT_FEATURES_PER_BUCKET,
    )
    inside = CAMERA_ROLES.index("inside")
    outside = CAMERA_ROLES.index("outside")
    birth = 0
    loss = 1
    shaped[0, 5, inside, loss, 0] = 0.5
    shaped[0, 5, inside, loss, 1:] = torch.tensor(
        (0.8, 0.1, 0.2, -0.1, 0.05, 0.4, 0.6, 0.3, 0.5)
    )
    shaped[0, 11, outside, birth, 0] = 0.125
    shaped[0, 11, outside, birth, 1:] = torch.tensor(
        (0.9, 0.1, 0.3, 0.2, 0.02, 0.7, 0.6, 0.3, 0.4)
    )
    ungated = SceneCrossingHandoffFifoDirectionalModel().eval()
    ungated.load_state_dict(loaded.state_dict())
    with torch.inference_mode():
        expected = loaded(people, mask, camera, lifecycle)
        base = SceneCrossingDirectionalModel.forward(
            loaded, people, mask, camera, lifecycle
        )
        ungated_logits = ungated(people, mask, camera, lifecycle)
        state = loaded.new_step_state()
        actual = torch.stack(
            [
                loaded.forward_step(
                    people[0, index],
                    mask[0, index],
                    camera[0, index],
                    state,
                    lifecycle[0, index],
                    timestamp_ms=index * 50.0,
                )
                for index in range(40)
            ]
        ).unsqueeze(0)
    assert torch.allclose(actual, expected, atol=3e-6, rtol=1e-6)
    gated_delta = expected[0, 11, 1] - base[0, 11, 1]
    ungated_delta = ungated_logits[0, 11, 1] - base[0, 11, 1]
    assert float(ungated_delta.abs().max()) > 1e-7
    assert torch.allclose(gated_delta, ungated_delta * 0.25, atol=2e-7, rtol=2e-6)
    runtime = SceneCrossingRuntime(checkpoint_path=path, run_id="handoff-ambiguity")
    assert runtime.features.endpoint_lifecycle_geometry is True


def test_history_set_directional_checkpoint_has_batch_stream_parity(tmp_path: Path) -> None:
    path = _checkpoint(tmp_path / "directional-history-set.pt")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    source = SceneCrossingDirectionalModel().eval()
    model = SceneCrossingHistorySetDirectionalModel(
        history_lags_steps=(1, 4, 8, 16, 32),
        history_slots_per_lag=2,
    ).eval()
    model.load_state_dict(source.state_dict(), strict=False)
    with torch.no_grad():
        model.history_set.queries.normal_(mean=0.0, std=0.05)
        model.history_camera.weight.normal_(mean=0.0, std=0.02)
    payload["checkpoint_version"] = HISTORY_SET_CHECKPOINT_VERSION
    payload["state_dict"] = model.state_dict()
    payload["architecture"].update(
        {
            "direction_experts": 2,
            "history_set_policy": HISTORY_SET_POLICY,
            "history_set_lags_steps": [1, 4, 8, 16, 32],
            "history_set_slots_per_lag": 2,
        }
    )
    torch.save(payload, path)

    loaded, metadata, _ = load_scene_crossing_checkpoint(path)
    assert isinstance(loaded, SceneCrossingHistorySetDirectionalModel)
    assert metadata["checkpoint_version"] == HISTORY_SET_CHECKPOINT_VERSION
    people, mask, camera = _random_inputs(144)
    with torch.inference_mode():
        expected = loaded(people, mask, camera)
        state = loaded.new_step_state()
        actual = torch.stack(
            [
                loaded.forward_step(
                    people[0, index],
                    mask[0, index],
                    camera[0, index],
                    state,
                    torch.zeros(LIFECYCLE_EVENT_DIM),
                )
                for index in range(144)
            ]
        ).unsqueeze(0)
    assert torch.allclose(actual, expected, atol=3e-6, rtol=1e-6)
    assert len(state.encoded_history) == 32
    assert len(state.mask_history) == 32


def test_directional_retired_memory_checkpoint_loads_v56_runtime(tmp_path: Path) -> None:
    path = _checkpoint(tmp_path / "directional-v56.pt")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = SceneCrossingDirectionalModel().eval()
    payload["state_dict"] = model.state_dict()
    payload["architecture"]["direction_experts"] = 2
    payload["checkpoint_version"] = RETIRED_MEMORY_CHECKPOINT_VERSION
    payload["architecture"]["lost_tracklet_policy"] = RETIRED_MEMORY_TRACKLET_POLICY
    payload["architecture"]["retired_tracklet_max_age_ms"] = RETIRED_TRACKLET_MAX_AGE_MS
    payload["architecture"]["retired_memory_direction_policy"] = (
        RETIRED_MEMORY_DIRECTIONAL_EXIT_ONLY
    )
    torch.save(payload, path)

    loaded, metadata, _sha256 = load_scene_crossing_checkpoint(path)
    runtime = SceneCrossingRuntime(checkpoint_path=path, run_id="directional-v56")

    assert isinstance(loaded, SceneCrossingDirectionalModel)
    assert loaded.entry_excludes_retired_tracklets is True
    assert metadata["checkpoint_version"] == RETIRED_MEMORY_CHECKPOINT_VERSION
    assert runtime.features.retain_lost_tracklets is True
    assert runtime.features.retain_retired_tracklets is True


def test_directional_retired_memory_is_exit_only_with_streaming_parity() -> None:
    torch.manual_seed(20261105)
    model = SceneCrossingDirectionalModel().eval()
    model.entry_excludes_retired_tracklets = True
    people, mask, camera = _random_inputs(48)
    mask[..., 0] = True
    people[..., 0, BASE_PERSON_DIM] = -2.0
    entry_mask = mask & (people[..., BASE_PERSON_DIM] != -2.0)

    with torch.inference_mode():
        expected_entry = SceneCrossingModel.forward(
            model, people, entry_mask, camera
        )[..., 0, :]
        expected_exit = model.exit_expert(people, mask, camera)[..., 1, :]
        expected = torch.stack((expected_entry, expected_exit), dim=-2)
        actual = model(people, mask, camera)
        assert torch.equal(actual, expected)

        state = model.new_step_state()
        streamed = torch.stack(
            [
                model.forward_step(
                    people[0, index], mask[0, index], camera[0, index], state
                )
                for index in range(48)
            ]
        ).unsqueeze(0)
        assert torch.allclose(streamed, expected, atol=1e-5, rtol=1e-5)


def test_directional_empty_step_preserves_full_kernel_state() -> None:
    torch.manual_seed(20261014)
    model = SceneCrossingDirectionalModel().eval()
    reference = model.new_step_state()
    candidate = model.new_step_state()
    people, people_mask, camera_meta = _random_inputs(180)

    # Exercise long empty runs plus populated transitions. Masked person values
    # remain arbitrary so the specialization proves it depends only on the mask.
    people_mask.zero_()
    people_mask[:, 44:71, 0, :2] = True
    people_mask[:, 44:71, 1, :1] = True
    people_mask[:, 121:139, 1, :3] = True

    with torch.inference_mode():
        for index in range(180):
            ref_history, ref_index = reference.direction_state
            expected, ref_history, ref_index = reference.kernel(
                people[0, index],
                people_mask[0, index],
                camera_meta[0, index],
                ref_history,
                ref_index,
            )
            reference.direction_state = (ref_history, ref_index)
            actual = model.forward_step(
                people[0, index],
                people_mask[0, index],
                camera_meta[0, index],
                candidate,
            )
            candidate_history, candidate_index = candidate.direction_state
            assert torch.equal(actual, expected)
            assert torch.equal(candidate_history, ref_history)
            assert torch.equal(candidate_index, ref_index)

    assert candidate.empty_kernel is not None


def _record_runtime_support(
    runtime: SceneCrossingRuntime,
    timestamp_ms: float,
    *,
    inside_people: int,
    outside_people: int,
) -> None:
    camera_meta = torch.zeros(
        (len(CAMERA_ROLES), CAMERA_META_DIM), dtype=torch.float32
    )
    camera_meta[0, 3] = inside_people / MAX_PEOPLE
    camera_meta[1, 3] = outside_people / MAX_PEOPLE
    people_mask = torch.zeros((len(CAMERA_ROLES), MAX_PEOPLE), dtype=torch.bool)
    people_mask[0, :inside_people] = True
    people_mask[1, :outside_people] = True
    runtime._record_support(
        SceneCrossingFrame(
            timestamp_ms=timestamp_ms,
            people=torch.zeros(
                (len(CAMERA_ROLES), MAX_PEOPLE, PERSON_DIM), dtype=torch.float32
            ),
            people_mask=people_mask,
            camera_meta=camera_meta,
        )
    )


def _endpoint_lifecycle_edge(
    *,
    kind: str,
    camera_role: str,
    track_id: int,
    timestamp_ms: float,
) -> _EndpointLifecycleEdge:
    return _EndpointLifecycleEdge(
        kind=kind,
        slot_id="A" if camera_role == "inside" else "B",
        camera_role=camera_role,
        local_track_id=track_id,
        timestamp_ms=timestamp_ms,
        snapshot=_EndpointTrackSnapshot(
            timestamp_ms=timestamp_ms,
            cx=0.5,
            cy=0.5,
            height=0.5,
            confidence=0.9,
            association_cost=0.1,
            association_margin=0.5,
            vx_750=0.0,
            vh_750=0.0,
        ),
    )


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


def test_scene_crossing_settlement_threshold_matrix_is_lane_by_direction() -> None:
    thresholds = ((0.45, 0.45), (0.55, 0.35))
    settlement = SceneCrossingSettlement(
        run_id="threshold-orientation",
        thresholds=thresholds,
        peak_prominence=0.25,
    )
    exit_index = DIRECTIONS.index("exit")

    assert EVENT_LANES == ("primary", "overflow")
    assert settlement.decoders[0].threshold[exit_index] == pytest.approx(0.45)
    assert settlement.decoders[1].threshold[exit_index] == pytest.approx(0.35)


def test_scene_crossing_decoder_uses_threshold_override_from_peak_timestep() -> None:
    decoder = SceneCrossingDecoder(threshold=0.80, peak_prominence=0.0)
    assert decoder.observe(0.0, _event_logits(0.10, 0.10)) == ()
    assert decoder.observe(
        50.0,
        _event_logits(0.60, 0.10),
        threshold_override=0.55,
    ) == ()
    events = decoder.observe(
        100.0,
        _event_logits(0.10, 0.10),
        threshold_override=0.95,
    )

    assert [event.direction for event in events] == ["entry"]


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
    people, people_mask, camera_meta = _random_inputs(180)

    with torch.inference_mode():
        full_event = model(people, people_mask, camera_meta)
        state = model.new_step_state()
        stepped_event = torch.stack(
            [model.forward_step(
                people[0, index],
                people_mask[0, index],
                camera_meta[0, index],
                state,
            ) for index in range(180)]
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


def test_scene_crossing_motion_horizons_use_newest_eligible_history_state() -> None:
    stream = SceneCrossingFeatureStream()
    lifecycle = {"active_track_ids": [3], "lost_track_ids": []}
    for timestamp_ms in (0.0, 100.0, 260.0, 520.0, 800.0, 1_300.0):
        track = PersonTrack(
            track_id=3,
            bbox=(
                100.0 + timestamp_ms / 10.0,
                100.0,
                300.0 + timestamp_ms / 10.0,
                500.0,
            ),
            confidence=0.8,
        )
        stream.observe_stream(
            slot_id="A",
            camera_role="inside",
            timestamp_ms=timestamp_ms,
            frame_size=(1000, 1000),
            person_tracks=(track,),
            tracker_lifecycle=lifecycle,
        )

    frame = stream.advance(1_300.0)
    assert frame is not None
    motion = frame.people[0, 0, BASE_PERSON_DIM:]
    # At 1300 ms the newest states at least 250/750/1250 ms old are the
    # observations at 800/520/0 ms respectively.
    assert motion[7].item() == 1.0
    assert motion[8].item() == pytest.approx(500.0 / 250.0)
    assert motion[13].item() == 1.0
    assert motion[14].item() == pytest.approx(780.0 / 750.0)
    assert motion[19].item() == 1.0
    assert motion[20].item() == pytest.approx(1_300.0 / 1_250.0)


def test_scene_crossing_endpoint_lifecycle_capture_is_opt_in() -> None:
    track = PersonTrack(track_id=3, bbox=(100, 100, 300, 500), confidence=0.8)
    stream = SceneCrossingFeatureStream()

    events = stream.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=0.0,
        frame_size=(1000, 1000),
        person_tracks=(track,),
        tracker_lifecycle={"active_track_ids": [3], "lost_track_ids": []},
    )

    assert events == ()


def test_scene_crossing_endpoint_lifecycle_emits_first_seen_and_one_loss() -> None:
    stream = SceneCrossingFeatureStream(capture_endpoint_lifecycle=True)
    first = PersonTrack(track_id=3, bbox=(100, 100, 300, 500), confidence=0.8)
    second = PersonTrack(track_id=4, bbox=(120, 120, 320, 520), confidence=0.7)

    bootstrap = stream.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=0.0,
        frame_size=(1000, 1000),
        person_tracks=(first,),
        tracker_lifecycle={"active_track_ids": [3], "lost_track_ids": []},
    )
    appeared = stream.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=100.0,
        frame_size=(1000, 1000),
        person_tracks=(first, second),
        tracker_lifecycle={"active_track_ids": [3, 4], "lost_track_ids": []},
    )
    lost = stream.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=200.0,
        frame_size=(1000, 1000),
        person_tracks=(first,),
        tracker_lifecycle={"active_track_ids": [3], "lost_track_ids": [4]},
    )
    still_lost = stream.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=300.0,
        frame_size=(1000, 1000),
        person_tracks=(first,),
        tracker_lifecycle={"active_track_ids": [3], "lost_track_ids": [4]},
    )
    reappeared = stream.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=400.0,
        frame_size=(1000, 1000),
        person_tracks=(first, second),
        tracker_lifecycle={"active_track_ids": [3, 4], "lost_track_ids": []},
    )

    assert bootstrap == ()
    assert [(event.kind, event.local_track_id) for event in appeared] == [("birth", 4)]
    assert [(event.kind, event.local_track_id) for event in lost] == [("loss", 4)]
    assert still_lost == ()
    assert reappeared == ()


def test_scene_crossing_endpoint_loss_reuses_causal_motion_history() -> None:
    stream = SceneCrossingFeatureStream(capture_endpoint_lifecycle=True)
    lifecycle = {"active_track_ids": [3], "lost_track_ids": []}
    for timestamp_ms, left, cost, margin in (
        (0.0, 100, 0.05, 0.7),
        (250.0, 125, 0.10, 0.6),
        (500.0, 150, 0.15, 0.5),
        (750.0, 175, 0.20, 0.4),
    ):
        events = stream.observe_stream(
            slot_id="B",
            camera_role="outside",
            timestamp_ms=timestamp_ms,
            frame_size=(1000, 1000),
            person_tracks=(
                PersonTrack(
                    track_id=3,
                    bbox=(left, 100, left + 200, 500),
                    confidence=0.8,
                    association_stage="high",
                    association_cost=cost,
                    association_margin=margin,
                    association_reciprocal=True,
                ),
            ),
            tracker_lifecycle=lifecycle,
        )
        assert events == ()

    loss = stream.observe_stream(
        slot_id="B",
        camera_role="outside",
        timestamp_ms=800.0,
        frame_size=(1000, 1000),
        person_tracks=(),
        tracker_lifecycle={"active_track_ids": [], "lost_track_ids": [3]},
    )

    assert len(loss) == 1
    event = loss[0]
    assert event.kind == "loss"
    assert event.timestamp_ms == 800.0
    assert event.snapshot.timestamp_ms == 750.0
    assert event.snapshot.vx_750 == pytest.approx(0.1)
    assert event.snapshot.vh_750 == pytest.approx(0.0)
    assert event.snapshot.association_cost == pytest.approx(0.20)
    assert event.snapshot.association_margin == pytest.approx(0.40)


def test_scene_crossing_handoff_lifecycle_geometry_is_opt_in_and_ordered() -> None:
    from dataclasses import replace
    import math

    edge = _endpoint_lifecycle_edge(
        kind="loss", camera_role="inside", track_id=3, timestamp_ms=800.0
    )
    edge = replace(
        edge,
        snapshot=replace(
            edge.snapshot,
            cx=0.2,
            cy=0.7,
            height=0.4,
            confidence=0.8,
            association_cost=0.25,
            association_margin=0.5,
            vx_750=0.2,
            vh_750=-0.1,
            observed_span_ms=750.0,
        ),
    )
    ordinary = SceneCrossingFeatureStream(capture_endpoint_lifecycle=True)
    ordinary._pending_endpoint_lifecycle.append(edge)
    ordinary_packed = ordinary._pack_endpoint_lifecycle(800.0)
    assert ordinary_packed.shape == (LIFECYCLE_EVENT_DIM,)

    handoff = SceneCrossingFeatureStream(
        capture_endpoint_lifecycle=True, endpoint_lifecycle_geometry=True
    )
    handoff._pending_endpoint_lifecycle.append(edge)
    packed = handoff._pack_endpoint_lifecycle(800.0)
    assert packed.shape == (HANDOFF_LIFECYCLE_EVENT_DIM,)
    shaped = packed.reshape(
        len(CAMERA_ROLES), 2, HANDOFF_LIFECYCLE_EVENT_FEATURES_PER_BUCKET
    )
    row = shaped[CAMERA_ROLES.index("inside"), 1]
    assert row.tolist() == pytest.approx(
        [
            1.0 / MAX_PEOPLE,
            0.8,
            math.tanh(0.25),
            math.tanh(0.5),
            math.tanh(0.5),
            math.tanh(-0.1),
            0.2,
            0.7,
            0.4,
            0.5,
        ]
    )


def test_scene_crossing_feature_stream_retains_recent_lost_tracklet_without_counting_it_active() -> None:
    stream = SceneCrossingFeatureStream()
    track = PersonTrack(track_id=3, bbox=(100, 100, 300, 500), confidence=0.8)
    stream.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=0.0,
        frame_size=(1000, 1000),
        person_tracks=(track,),
        tracker_lifecycle={"active_track_ids": [3], "lost_track_ids": []},
    )
    stream.advance(0.0)
    stream.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=250.0,
        frame_size=(1000, 1000),
        person_tracks=(),
        tracker_lifecycle={"active_track_ids": [], "lost_track_ids": [3]},
    )
    frame = stream.advance(250.0)

    assert frame is not None
    assert frame.people_mask[0, 0]
    motion = frame.people[0, 0, BASE_PERSON_DIM:]
    assert motion[0].item() == -1.0
    assert motion[1].item() == pytest.approx(1.0)
    assert frame.camera_meta[0, 3].item() == 0.0


def test_scene_crossing_live_packing_does_not_overwrite_lost_pose() -> None:
    stream = SceneCrossingFeatureStream()
    old = PersonTrack(track_id=3, bbox=(100, 100, 300, 500), confidence=.8)
    stream.observe_stream(slot_id="A", camera_role="inside", timestamp_ms=0,
        frame_size=(1000, 1000), person_tracks=(old,),
        tracker_lifecycle={"active_track_ids": [3], "lost_track_ids": []})
    first = stream.advance(0)
    assert first is not None
    expected = first.people[0, 0, :BASE_PERSON_DIM].clone()
    new = PersonTrack(track_id=4, bbox=(400, 300, 800, 990), confidence=.95)
    stream.observe_stream(slot_id="A", camera_role="inside", timestamp_ms=250,
        frame_size=(1000, 1000), person_tracks=(new,),
        tracker_lifecycle={"active_track_ids": [4], "lost_track_ids": [3]})
    frame = stream.advance(250)
    assert frame is not None
    assert torch.equal(frame.people[0, 1, :BASE_PERSON_DIM], expected)
    assert torch.equal(first.people[0, 0, :BASE_PERSON_DIM], expected)


def test_scene_crossing_feature_stream_retains_retired_fragment_beside_respawn() -> None:
    stream = SceneCrossingFeatureStream(retain_retired_tracklets=True)
    old_track = PersonTrack(track_id=3, bbox=(100, 100, 500, 980), confidence=0.8)
    stream.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=0.0,
        frame_size=(1000, 1000),
        person_tracks=(old_track,),
        tracker_lifecycle={"active_track_ids": [3], "lost_track_ids": []},
    )
    stream.advance(0.0)
    stream.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=1_000.0,
        frame_size=(1000, 1000),
        person_tracks=(),
        tracker_lifecycle={"active_track_ids": [], "lost_track_ids": [3]},
    )
    stream.advance(1_000.0)

    respawn = PersonTrack(track_id=4, bbox=(120, 120, 520, 990), confidence=0.7)
    stream.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=2_000.0,
        frame_size=(1000, 1000),
        person_tracks=(respawn,),
        tracker_lifecycle={"active_track_ids": [4], "lost_track_ids": []},
    )
    frame = stream.advance(2_000.0)

    assert frame is not None
    assert frame.people_mask[0, :2].tolist() == [True, True]
    assert frame.people[0, 0, BASE_PERSON_DIM].item() >= 0.0
    assert frame.people[0, 1, BASE_PERSON_DIM].item() == -2.0
    assert frame.camera_meta[0, 3].item() == pytest.approx(1.0 / MAX_PEOPLE)


def test_scene_crossing_retired_memory_never_displaces_currently_lost_token() -> None:
    stream = SceneCrossingFeatureStream(retain_retired_tracklets=True)
    older = PersonTrack(track_id=2, bbox=(100, 100, 300, 700), confidence=0.8)
    newer = PersonTrack(track_id=1, bbox=(350, 100, 550, 700), confidence=0.8)

    stream.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=0.0,
        frame_size=(1000, 1000),
        person_tracks=(older,),
        tracker_lifecycle={"active_track_ids": [2], "lost_track_ids": []},
    )
    stream.advance(0.0)
    stream.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=800.0,
        frame_size=(1000, 1000),
        person_tracks=(newer,),
        tracker_lifecycle={"active_track_ids": [1], "lost_track_ids": [2]},
    )
    stream.advance(800.0)
    stream.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=900.0,
        frame_size=(1000, 1000),
        person_tracks=(),
        tracker_lifecycle={"active_track_ids": [], "lost_track_ids": [1, 2]},
    )
    stream.advance(900.0)

    active = tuple(
        PersonTrack(
            track_id=track_id,
            bbox=(50 * track_id, 120, 50 * track_id + 120, 720),
            confidence=0.9,
        )
        for track_id in range(3, 10)
    )
    stream.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=1_200.0,
        frame_size=(1000, 1000),
        person_tracks=active,
        tracker_lifecycle={
            "active_track_ids": list(range(3, 10)),
            "lost_track_ids": [2],
        },
    )
    frame = stream.advance(1_200.0)

    assert frame is not None
    assert frame.people_mask[0].sum().item() == MAX_PEOPLE
    markers = frame.people[0, :, BASE_PERSON_DIM]
    assert (markers == -1.0).sum().item() == 1
    assert not (markers == -2.0).any()


def test_scene_crossing_feature_stream_expires_retired_fragment_independently() -> None:
    stream = SceneCrossingFeatureStream(retain_retired_tracklets=True)
    track = PersonTrack(track_id=3, bbox=(100, 100, 300, 500), confidence=0.8)
    stream.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=0.0,
        frame_size=(1000, 1000),
        person_tracks=(track,),
        tracker_lifecycle={"active_track_ids": [3], "lost_track_ids": []},
    )
    stream.advance(0.0)
    stream.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=1_000.0,
        frame_size=(1000, 1000),
        person_tracks=(),
        tracker_lifecycle={"active_track_ids": [], "lost_track_ids": [3]},
    )
    stream.advance(1_000.0)
    stream.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=RETIRED_TRACKLET_MAX_AGE_MS + 50.0,
        frame_size=(1000, 1000),
        person_tracks=(),
        tracker_lifecycle={"active_track_ids": [], "lost_track_ids": []},
    )
    frame = stream.advance(RETIRED_TRACKLET_MAX_AGE_MS + 50.0)

    assert frame is not None
    assert not frame.people_mask[0].any()


def test_scene_crossing_feature_stream_legacy_mode_drops_lost_tracklet() -> None:
    stream = SceneCrossingFeatureStream(retain_lost_tracklets=False)
    track = PersonTrack(track_id=3, bbox=(100, 100, 300, 500), confidence=0.8)
    stream.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=0.0,
        frame_size=(1000, 1000),
        person_tracks=(track,),
        tracker_lifecycle={"active_track_ids": [3], "lost_track_ids": []},
    )
    stream.advance(0.0)
    stream.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=250.0,
        frame_size=(1000, 1000),
        person_tracks=(),
        tracker_lifecycle={"active_track_ids": [], "lost_track_ids": [3]},
    )
    frame = stream.advance(250.0)

    assert frame is not None
    assert not frame.people_mask[0].any()


def test_scene_crossing_checkpoint_binds_synthetic_contract(tmp_path: Path) -> None:
    path = _checkpoint(tmp_path / "scene-crossing.pt")
    model, metadata, sha256 = load_scene_crossing_checkpoint(path)
    runtime = SceneCrossingRuntime(
        checkpoint_path=path,
        run_id="test",
        candidate_id="scene-crossing-test-candidate",
    )

    assert isinstance(model, SceneCrossingModel)
    assert metadata["checkpoint_version"] == CHECKPOINT_VERSION
    assert metadata["thresholds"] == [[0.8, 0.8], [0.8, 0.8]]
    snapshot = runtime.snapshot()
    assert snapshot["enabled"] is True
    assert snapshot["mode"] == "scene_crossing"
    assert snapshot["candidate_id"] == "scene-crossing-test-candidate"
    assert snapshot["run_id"] == "test"
    assert snapshot["model_sha256"] == sha256
    assert snapshot["thresholds"] == [[0.8, 0.8], [0.8, 0.8]]
    assert runtime.features.retain_lost_tracklets is True
    assert runtime.features.retain_retired_tracklets is False
    assert (
        snapshot["event_support_policy"]
        == "directional_count_edges_entry_source_motion_qualified_plus_balanced_counterflow"
    )
    assert runtime.features.capture_endpoint_lifecycle is True
    assert len(sha256) == 64




def test_scene_crossing_retired_memory_checkpoint_is_explicit_ablation(
    tmp_path: Path,
) -> None:
    path = _checkpoint(tmp_path / "scene-crossing-v56.pt")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload["checkpoint_version"] = RETIRED_MEMORY_CHECKPOINT_VERSION
    payload["architecture"]["lost_tracklet_policy"] = RETIRED_MEMORY_TRACKLET_POLICY
    payload["architecture"]["retired_tracklet_max_age_ms"] = RETIRED_TRACKLET_MAX_AGE_MS
    torch.save(payload, path)

    _model, metadata, _sha256 = load_scene_crossing_checkpoint(path)
    runtime = SceneCrossingRuntime(checkpoint_path=path, run_id="v56-ablation")

    assert metadata["checkpoint_version"] == RETIRED_MEMORY_CHECKPOINT_VERSION
    assert runtime.features.retain_lost_tracklets is True
    assert runtime.features.retain_retired_tracklets is True


def test_scene_crossing_runtime_defers_until_cross_camera_support(tmp_path: Path) -> None:
    runtime = SceneCrossingRuntime(
        checkpoint_path=_checkpoint(tmp_path / "scene-crossing.pt"),
        run_id="support",
    )
    decoded = DecodedCrossing(
        direction="exit",
        evidence_timestamp_ms=1_000.0,
        decision_timestamp_ms=1_700.0,
        confidence=0.9,
    )
    _record_runtime_support(
        runtime, 900.0, inside_people=1, outside_people=0
    )
    _record_runtime_support(
        runtime, 1_000.0, inside_people=0, outside_people=0
    )

    runtime._accept_or_defer(lane_index=0, decoded=decoded, now_ms=1_700.0)
    deferred = runtime.snapshot()

    assert deferred["events"] == []
    assert deferred["pending_boundary_evidence"] == 1
    assert deferred["support_deferred_total"] == 1
    assert deferred["recent_support_decisions"][-1] == {
        "status": "deferred",
        "lane": "primary",
        "direction": "exit",
        "confidence": 0.9,
        "evidence_timestamp_ms": 1000.0,
        "decision_timestamp_ms": 1700.0,
        "observed_at_ms": 1700.0,
    }

    _record_runtime_support(
        runtime, 1_800.0, inside_people=0, outside_people=1
    )
    runtime._settle_pending_support(1_800.0)
    confirmed = runtime.snapshot()

    assert len(confirmed["events"]) == 1
    assert confirmed["events"][0]["direction"] == "exit"
    assert confirmed["events"][0]["timestamp_ms"] == 1_000.0
    assert confirmed["events"][0]["emitted_at_ms"] == 1_800.0
    assert confirmed["pending_boundary_evidence"] == 0
    assert confirmed["support_confirmed_total"] == 1
    assert confirmed["recent_support_decisions"][-1]["status"] == "confirmed_after_defer"
    assert confirmed["recent_support_decisions"][-1]["source_departure_ms"] == 1000.0
    assert confirmed["recent_support_decisions"][-1]["destination_arrival_ms"] == 1800.0

    runtime._settle_pending_support(2_000.0)
    assert len(runtime.snapshot()["events"]) == 1


def test_scene_crossing_event_keeps_unambiguous_endpoint_track_ids(tmp_path: Path) -> None:
    runtime = SceneCrossingRuntime(
        checkpoint_path=_checkpoint(tmp_path / "scene-crossing.pt"),
        run_id="endpoint-tracks",
    )
    _record_runtime_support(runtime, 900.0, inside_people=0, outside_people=1)
    runtime._record_support_endpoint_lifecycle((
        _endpoint_lifecycle_edge(
            kind="loss",
            camera_role="outside",
            track_id=7,
            timestamp_ms=1_000.0,
        ),
    ))
    _record_runtime_support(runtime, 1_000.0, inside_people=0, outside_people=0)
    runtime._record_support_endpoint_lifecycle((
        _endpoint_lifecycle_edge(
            kind="birth",
            camera_role="inside",
            track_id=12,
            timestamp_ms=1_100.0,
        ),
    ))
    _record_runtime_support(runtime, 1_100.0, inside_people=1, outside_people=0)
    decoded = DecodedCrossing(
        direction="entry",
        evidence_timestamp_ms=1_050.0,
        decision_timestamp_ms=1_750.0,
        confidence=0.9,
    )

    runtime._accept_or_defer(lane_index=0, decoded=decoded, now_ms=1_750.0)

    event = runtime.snapshot()["events"][0]
    assert event["source"] == {
        "camera_role": "outside",
        "evidence_timestamp_ms": 1_000.0,
        "slot_id": "B",
        "track_id": 7,
    }
    assert event["arrival"] == {
        "camera_role": "inside",
        "evidence_timestamp_ms": 1_100.0,
        "slot_id": "A",
        "track_id": 12,
    }


def test_scene_crossing_support_tolerates_one_sample_role_edge_quantization(
    tmp_path: Path,
) -> None:
    runtime = SceneCrossingRuntime(
        checkpoint_path=_checkpoint(tmp_path / "scene-crossing.pt"),
        run_id="role-edge-quantization",
    )
    decoded = DecodedCrossing(
        direction="entry",
        evidence_timestamp_ms=1_600.0,
        decision_timestamp_ms=2_300.0,
        confidence=0.9,
    )
    runtime._append_support_edge(
        role_index=1,
        kind="departure",
        timestamp_ms=1_000.0,
        capacity=1,
    )
    # This destination edge is 301 ms before the learned evidence peak. The
    # semantic slack is 300 ms, but independent 20 Hz sampling can shift the
    # observed edge by up to one 50 ms model step. The extra tolerance is
    # reserved for a destination count edge backed by a genuine local birth.
    runtime._append_support_edge(
        role_index=0,
        kind="arrival",
        timestamp_ms=1_299.0,
        capacity=1,
        birth_backed=True,
    )

    runtime._accept_or_defer(lane_index=0, decoded=decoded, now_ms=2_300.0)

    snapshot = runtime.snapshot()
    assert len(snapshot["events"]) == 1
    assert snapshot["events"][0]["direction"] == "entry"
    assert snapshot["recent_support_decisions"][-1]["source_departure_ms"] == 1000.0
    assert snapshot["recent_support_decisions"][-1]["destination_arrival_ms"] == 1299.0


def test_scene_crossing_support_does_not_extend_role_slack_for_count_only_arrival(
    tmp_path: Path,
) -> None:
    runtime = SceneCrossingRuntime(
        checkpoint_path=_checkpoint(tmp_path / "scene-crossing.pt"),
        run_id="role-edge-count-only",
    )
    decoded = DecodedCrossing(
        direction="entry",
        evidence_timestamp_ms=1_600.0,
        decision_timestamp_ms=2_300.0,
        confidence=0.9,
    )
    runtime._append_support_edge(
        role_index=1,
        kind="departure",
        timestamp_ms=1_000.0,
        capacity=1,
    )
    runtime._append_support_edge(
        role_index=0,
        kind="arrival",
        timestamp_ms=1_299.0,
        capacity=1,
    )

    runtime._accept_or_defer(lane_index=0, decoded=decoded, now_ms=2_300.0)

    snapshot = runtime.snapshot()
    assert snapshot["events"] == []
    assert snapshot["pending_boundary_evidence"] == 1


def test_scene_crossing_count_arrival_records_complete_birth_backing(
    tmp_path: Path,
) -> None:
    runtime = SceneCrossingRuntime(
        checkpoint_path=_checkpoint(tmp_path / "scene-crossing.pt"),
        run_id="birth-backed-arrival",
    )
    runtime._record_support_endpoint_lifecycle((
        _endpoint_lifecycle_edge(
            kind="birth",
            camera_role="inside",
            track_id=7,
            timestamp_ms=1_000.0,
        ),
    ))
    _record_runtime_support(runtime, 1_000.0, inside_people=1, outside_people=0)

    arrival = next(
        edge for edge in runtime.snapshot()["recent_support_edges"]
        if edge["role"] == "inside" and edge["kind"] == "arrival"
    )
    assert arrival["birth_backed"] is True


def test_scene_crossing_support_does_not_extend_past_one_sample_quantization(
    tmp_path: Path,
) -> None:
    runtime = SceneCrossingRuntime(
        checkpoint_path=_checkpoint(tmp_path / "scene-crossing.pt"),
        run_id="role-edge-beyond-quantization",
    )
    decoded = DecodedCrossing(
        direction="entry",
        evidence_timestamp_ms=1_600.0,
        decision_timestamp_ms=2_300.0,
        confidence=0.9,
    )
    runtime._append_support_edge(
        role_index=1,
        kind="departure",
        timestamp_ms=1_000.0,
        capacity=1,
    )
    runtime._append_support_edge(
        role_index=0,
        kind="arrival",
        timestamp_ms=1_249.0,
        capacity=1,
        birth_backed=True,
    )

    runtime._accept_or_defer(lane_index=0, decoded=decoded, now_ms=2_300.0)

    snapshot = runtime.snapshot()
    assert snapshot["events"] == []
    assert snapshot["pending_boundary_evidence"] == 1


def test_scene_crossing_support_timestamp_only_corrects_out_of_handoff_peak() -> None:
    inside = DecodedCrossing(
        direction="entry",
        evidence_timestamp_ms=1_300.0,
        decision_timestamp_ms=2_000.0,
        confidence=0.9,
    )
    early = DecodedCrossing(
        direction="entry",
        evidence_timestamp_ms=900.0,
        decision_timestamp_ms=2_000.0,
        confidence=0.9,
    )
    support_pair = (1_200.0, 7, 1_800.0, 8)

    assert SceneCrossingRuntime._support_event_timestamp_ms(inside, support_pair) == 1_300.0
    assert SceneCrossingRuntime._support_event_timestamp_ms(early, support_pair) == 1_500.0


def _record_motion_qualified_entry_support(
    runtime: SceneCrossingRuntime,
    *,
    outside_lefts: tuple[int, ...],
) -> None:
    timestamps = tuple(float(index * 250) for index in range(len(outside_lefts)))
    inside_lifecycle = {"active_track_ids": [], "lost_track_ids": []}
    for timestamp_ms, outside_left in zip(timestamps, outside_lefts, strict=True):
        outside_track = PersonTrack(
            track_id=3,
            bbox=(outside_left, 100, outside_left + 200, 500),
            confidence=0.9,
        )
        runtime.observe_stream(
            slot_id="A",
            camera_role="inside",
            timestamp_ms=timestamp_ms,
            frame_index=int(timestamp_ms),
            frame_size=(1000, 1000),
            person_tracks=(),
            tracker_lifecycle=inside_lifecycle,
        )
        runtime.observe_stream(
            slot_id="B",
            camera_role="outside",
            timestamp_ms=timestamp_ms,
            frame_index=int(timestamp_ms),
            frame_size=(1000, 1000),
            person_tracks=(outside_track,),
            tracker_lifecycle={"active_track_ids": [3], "lost_track_ids": []},
        )
        runtime.advance(timestamp_ms)

    lost_ms = timestamps[-1] + 50.0
    runtime.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=lost_ms,
        frame_index=int(lost_ms),
        frame_size=(1000, 1000),
        person_tracks=(),
        tracker_lifecycle=inside_lifecycle,
    )
    runtime.observe_stream(
        slot_id="B",
        camera_role="outside",
        timestamp_ms=lost_ms,
        frame_index=int(lost_ms),
        frame_size=(1000, 1000),
        person_tracks=(),
        tracker_lifecycle={"active_track_ids": [], "lost_track_ids": [3]},
    )
    runtime.advance(lost_ms)

    arrival_ms = lost_ms + 100.0
    inside_track = PersonTrack(
        track_id=4,
        bbox=(50, 50, 300, 650),
        confidence=0.9,
    )
    runtime.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=arrival_ms,
        frame_index=int(arrival_ms),
        frame_size=(1000, 1000),
        person_tracks=(inside_track,),
        tracker_lifecycle={"active_track_ids": [4], "lost_track_ids": []},
    )
    runtime.observe_stream(
        slot_id="B",
        camera_role="outside",
        timestamp_ms=arrival_ms,
        frame_index=int(arrival_ms),
        frame_size=(1000, 1000),
        person_tracks=(),
        tracker_lifecycle={"active_track_ids": [], "lost_track_ids": [3]},
    )
    runtime.advance(arrival_ms)


def test_scene_crossing_entry_support_rejects_lateral_source_loss(tmp_path: Path) -> None:
    runtime = SceneCrossingRuntime(
        checkpoint_path=_checkpoint(tmp_path / "scene-crossing.pt"),
        run_id="entry-lateral-veto",
    )
    _record_motion_qualified_entry_support(
        runtime,
        outside_lefts=(100, 300, 500, 700),
    )

    departure = next(
        edge
        for edge in runtime.snapshot()["recent_support_edges"]
        if edge["role"] == "outside" and edge["kind"] == "departure"
    )
    assert (
        departure["endpoint_abs_normalized_vx_750"]
        > EVENT_SUPPORT_ENTRY_SOURCE_MAX_ABS_NORMALIZED_VX
    )

    decoded = DecodedCrossing(
        direction="entry",
        evidence_timestamp_ms=850.0,
        decision_timestamp_ms=1_550.0,
        confidence=0.9,
    )
    runtime._accept_or_defer(lane_index=0, decoded=decoded, now_ms=1_550.0)

    snapshot = runtime.snapshot()
    assert snapshot["events"] == []
    assert snapshot["pending_boundary_evidence"] == 1


def test_scene_crossing_entry_support_accepts_low_lateral_source_loss(tmp_path: Path) -> None:
    runtime = SceneCrossingRuntime(
        checkpoint_path=_checkpoint(tmp_path / "scene-crossing.pt"),
        run_id="entry-motion-compatible",
    )
    _record_motion_qualified_entry_support(
        runtime,
        outside_lefts=(100, 140, 180, 220),
    )

    departure = next(
        edge
        for edge in runtime.snapshot()["recent_support_edges"]
        if edge["role"] == "outside" and edge["kind"] == "departure"
    )
    assert (
        departure["endpoint_abs_normalized_vx_750"]
        < EVENT_SUPPORT_ENTRY_SOURCE_MAX_ABS_NORMALIZED_VX
    )
    assert departure["endpoint_observed_span_ms"] == 750.0

    decoded = DecodedCrossing(
        direction="entry",
        evidence_timestamp_ms=850.0,
        decision_timestamp_ms=1_550.0,
        confidence=0.9,
    )
    runtime._accept_or_defer(lane_index=0, decoded=decoded, now_ms=1_550.0)

    snapshot = runtime.snapshot()
    assert len(snapshot["events"]) == 1
    assert snapshot["events"][0]["direction"] == "entry"
    assert snapshot["pending_boundary_evidence"] == 0


def test_scene_crossing_runtime_accepts_source_departure_from_model_causal_history(
    tmp_path: Path,
) -> None:
    runtime = SceneCrossingRuntime(
        checkpoint_path=_checkpoint(tmp_path / "scene-crossing.pt"),
        run_id="support-long-lookback",
    )
    decoded = DecodedCrossing(
        direction="entry",
        evidence_timestamp_ms=5_000.0,
        decision_timestamp_ms=5_700.0,
        confidence=0.9,
    )

    # The outside source disappears four seconds before the learned peak. That
    # is older than the former 3 s settlement lookback but still inside the
    # model's own 6.3 s causal receptive span. The destination arrival remains
    # close to the learned peak.
    _record_runtime_support(runtime, 900.0, inside_people=0, outside_people=1)
    _record_runtime_support(runtime, 1_000.0, inside_people=0, outside_people=0)
    _record_runtime_support(runtime, 5_200.0, inside_people=1, outside_people=0)

    runtime._accept_or_defer(lane_index=0, decoded=decoded, now_ms=5_700.0)
    snapshot = runtime.snapshot()

    assert len(snapshot["events"]) == 1
    assert snapshot["events"][0]["direction"] == "entry"
    assert snapshot["support_confirmed_total"] == 1
    assert snapshot["pending_boundary_evidence"] == 0
    assert snapshot["recent_support_decisions"][-1]["extended_source_history"] is True
    assert snapshot["recent_support_decisions"][-1]["source_to_evidence_gap_ms"] == 4000.0


def test_scene_crossing_runtime_allows_long_range_destination_reacquisition(
    tmp_path: Path,
) -> None:
    runtime = SceneCrossingRuntime(
        checkpoint_path=_checkpoint(tmp_path / "scene-crossing.pt"),
        run_id="support-long-lookback-unstable",
    )
    decoded = DecodedCrossing(
        direction="entry",
        evidence_timestamp_ms=5_000.0,
        decision_timestamp_ms=5_700.0,
        confidence=0.9,
    )

    _record_runtime_support(runtime, 900.0, inside_people=0, outside_people=1)
    _record_runtime_support(runtime, 1_000.0, inside_people=0, outside_people=0)
    _record_runtime_support(runtime, 5_200.0, inside_people=1, outside_people=0)
    _record_runtime_support(runtime, 5_300.0, inside_people=0, outside_people=0)
    _record_runtime_support(runtime, 5_400.0, inside_people=1, outside_people=0)

    runtime._accept_or_defer(lane_index=0, decoded=decoded, now_ms=5_700.0)
    snapshot = runtime.snapshot()

    assert len(snapshot["events"]) == 1
    assert snapshot["events"][0]["direction"] == "entry"
    assert snapshot["pending_boundary_evidence"] == 0
    assert snapshot["support_confirmed_total"] == 1


def test_scene_crossing_runtime_rejects_old_source_departure_after_source_churn(
    tmp_path: Path,
) -> None:
    runtime = SceneCrossingRuntime(
        checkpoint_path=_checkpoint(tmp_path / "scene-crossing.pt"),
        run_id="support-long-lookback-source-churn",
    )
    decoded = DecodedCrossing(
        direction="entry",
        evidence_timestamp_ms=5_000.0,
        decision_timestamp_ms=5_700.0,
        confidence=0.9,
    )

    _record_runtime_support(runtime, 300.0, inside_people=0, outside_people=1)
    _record_runtime_support(runtime, 500.0, inside_people=0, outside_people=0)
    _record_runtime_support(runtime, 700.0, inside_people=0, outside_people=1)
    _record_runtime_support(runtime, 1_000.0, inside_people=0, outside_people=0)
    _record_runtime_support(runtime, 5_200.0, inside_people=1, outside_people=0)

    runtime._accept_or_defer(lane_index=0, decoded=decoded, now_ms=5_700.0)
    snapshot = runtime.snapshot()

    assert snapshot["events"] == []
    assert snapshot["pending_boundary_evidence"] == 1
    assert snapshot["support_deferred_total"] == 1


def test_scene_crossing_runtime_skips_stale_pair_for_later_fresh_source(
    tmp_path: Path,
) -> None:
    runtime = SceneCrossingRuntime(
        checkpoint_path=_checkpoint(tmp_path / "scene-crossing.pt"),
        run_id="support-stale-before-fresh",
    )
    decoded = DecodedCrossing(
        direction="exit",
        evidence_timestamp_ms=5_000.0,
        decision_timestamp_ms=5_700.0,
        confidence=0.9,
    )

    # The first outside arrival can only pair with a stale, churned inside
    # departure. A fresh inside departure occurs later and must remain eligible
    # for the next outside arrival instead of being vetoed by the stale pair.
    _record_runtime_support(runtime, 900.0, inside_people=1, outside_people=0)
    _record_runtime_support(runtime, 1_000.0, inside_people=0, outside_people=0)
    _record_runtime_support(runtime, 1_200.0, inside_people=1, outside_people=0)
    _record_runtime_support(runtime, 1_500.0, inside_people=0, outside_people=0)
    _record_runtime_support(runtime, 4_900.0, inside_people=0, outside_people=1)
    _record_runtime_support(runtime, 5_000.0, inside_people=1, outside_people=0)
    _record_runtime_support(runtime, 5_100.0, inside_people=0, outside_people=0)
    _record_runtime_support(runtime, 5_200.0, inside_people=0, outside_people=1)

    runtime._accept_or_defer(lane_index=0, decoded=decoded, now_ms=5_700.0)
    snapshot = runtime.snapshot()

    assert len(snapshot["events"]) == 1
    assert snapshot["events"][0]["direction"] == "exit"
    assert snapshot["pending_boundary_evidence"] == 0
    assert snapshot["recent_support_decisions"][-1]["source_departure_ms"] == 5100.0
    assert snapshot["recent_support_decisions"][-1]["destination_arrival_ms"] == 5200.0
    assert snapshot["recent_support_decisions"][-1]["extended_source_history"] is False


def test_scene_crossing_runtime_pairs_unsupported_balanced_counterflow(
    tmp_path: Path,
) -> None:
    runtime = SceneCrossingRuntime(
        checkpoint_path=_checkpoint(tmp_path / "scene-crossing.pt"),
        run_id="balanced-counterflow",
    )
    entry = DecodedCrossing(
        direction="entry",
        evidence_timestamp_ms=3_200.0,
        decision_timestamp_ms=3_900.0,
        confidence=0.8,
    )
    exit_event = DecodedCrossing(
        direction="exit",
        evidence_timestamp_ms=3_300.0,
        decision_timestamp_ms=4_000.0,
        confidence=0.85,
    )

    runtime._accept_or_defer(lane_index=0, decoded=entry, now_ms=3_900.0)
    assert runtime.snapshot()["pending_boundary_evidence"] == 1

    runtime._accept_or_defer(lane_index=0, decoded=exit_event, now_ms=4_000.0)
    snapshot = runtime.snapshot()

    assert [event["direction"] for event in snapshot["events"]] == ["entry", "exit"]
    assert snapshot["pending_boundary_evidence"] == 0
    assert snapshot["support_confirmed_total"] == 0
    assert snapshot["counterflow_confirmed_total"] == 2
    assert snapshot["recent_support_decisions"][-2]["status"] == (
        "confirmed_counterflow_after_defer"
    )
    assert snapshot["recent_support_decisions"][-1]["status"] == (
        "confirmed_counterflow_pair"
    )


def test_scene_crossing_runtime_does_not_pair_distant_unsupported_opposites(
    tmp_path: Path,
) -> None:
    runtime = SceneCrossingRuntime(
        checkpoint_path=_checkpoint(tmp_path / "scene-crossing.pt"),
        run_id="distant-counterflow",
    )
    entry = DecodedCrossing(
        direction="entry",
        evidence_timestamp_ms=3_000.0,
        decision_timestamp_ms=3_700.0,
        confidence=0.8,
    )
    exit_event = DecodedCrossing(
        direction="exit",
        evidence_timestamp_ms=3_400.0,
        decision_timestamp_ms=4_100.0,
        confidence=0.85,
    )

    runtime._accept_or_defer(lane_index=0, decoded=entry, now_ms=3_700.0)
    runtime._accept_or_defer(lane_index=0, decoded=exit_event, now_ms=4_100.0)
    snapshot = runtime.snapshot()

    assert snapshot["events"] == []
    assert snapshot["pending_boundary_evidence"] == 2
    assert snapshot["counterflow_confirmed_total"] == 0


def test_scene_crossing_runtime_does_not_pair_counterflow_across_lanes(
    tmp_path: Path,
) -> None:
    runtime = SceneCrossingRuntime(
        checkpoint_path=_checkpoint(tmp_path / "scene-crossing.pt"),
        run_id="cross-lane-counterflow",
    )
    entry = DecodedCrossing(
        direction="entry",
        evidence_timestamp_ms=3_200.0,
        decision_timestamp_ms=3_900.0,
        confidence=0.8,
    )
    exit_event = DecodedCrossing(
        direction="exit",
        evidence_timestamp_ms=3_250.0,
        decision_timestamp_ms=3_950.0,
        confidence=0.85,
    )

    runtime._accept_or_defer(lane_index=0, decoded=entry, now_ms=3_900.0)
    runtime._accept_or_defer(lane_index=1, decoded=exit_event, now_ms=3_950.0)
    snapshot = runtime.snapshot()

    assert snapshot["events"] == []
    assert snapshot["pending_boundary_evidence"] == 2
    assert snapshot["counterflow_confirmed_total"] == 0


def test_scene_crossing_runtime_prefers_newly_available_count_support_over_counterflow(
    tmp_path: Path,
) -> None:
    runtime = SceneCrossingRuntime(
        checkpoint_path=_checkpoint(tmp_path / "scene-crossing.pt"),
        run_id="counterflow-count-support-first",
    )
    entry = DecodedCrossing(
        direction="entry",
        evidence_timestamp_ms=3_200.0,
        decision_timestamp_ms=3_900.0,
        confidence=0.8,
    )
    exit_event = DecodedCrossing(
        direction="exit",
        evidence_timestamp_ms=3_250.0,
        decision_timestamp_ms=3_950.0,
        confidence=0.85,
    )

    runtime._accept_or_defer(lane_index=0, decoded=entry, now_ms=3_900.0)
    assert runtime.snapshot()["pending_boundary_evidence"] == 1

    # Entry support arrives after the decoded entry was deferred but before an
    # unsupported opposite peak appears. Counterflow must not consume the
    # entry as a peer once ordinary directional support exists.
    _record_runtime_support(runtime, 3_000.0, inside_people=0, outside_people=1)
    _record_runtime_support(runtime, 3_100.0, inside_people=0, outside_people=0)
    _record_runtime_support(runtime, 3_300.0, inside_people=1, outside_people=0)

    runtime._accept_or_defer(lane_index=0, decoded=exit_event, now_ms=3_950.0)
    snapshot = runtime.snapshot()

    assert snapshot["events"] == []
    assert snapshot["pending_boundary_evidence"] == 2
    assert snapshot["counterflow_confirmed_total"] == 0


def test_scene_crossing_runtime_expires_one_sided_peak(tmp_path: Path) -> None:
    runtime = SceneCrossingRuntime(
        checkpoint_path=_checkpoint(tmp_path / "scene-crossing.pt"),
        run_id="support-expiry",
    )
    decoded = DecodedCrossing(
        direction="entry",
        evidence_timestamp_ms=1_000.0,
        decision_timestamp_ms=1_700.0,
        confidence=0.9,
    )
    _record_runtime_support(
        runtime, 800.0, inside_people=0, outside_people=1
    )
    _record_runtime_support(
        runtime, 900.0, inside_people=0, outside_people=0
    )
    runtime._accept_or_defer(lane_index=0, decoded=decoded, now_ms=1_700.0)

    runtime._settle_pending_support(4_050.0)
    snapshot = runtime.snapshot()

    assert snapshot["events"] == []
    assert snapshot["pending_boundary_evidence"] == 0
    assert snapshot["support_expired_total"] == 1
    assert snapshot["recent_support_decisions"][-1]["status"] == "expired"
    assert snapshot["recent_support_decisions"][-1]["confidence"] == 0.9


def test_scene_crossing_runtime_requires_directional_support_order(tmp_path: Path) -> None:
    runtime = SceneCrossingRuntime(
        checkpoint_path=_checkpoint(tmp_path / "scene-crossing.pt"),
        run_id="support-order",
    )
    decoded = DecodedCrossing(
        direction="entry",
        evidence_timestamp_ms=1_000.0,
        decision_timestamp_ms=1_700.0,
        confidence=0.9,
    )
    # Inside arrival followed by a later outside departure has the wrong
    # temporal order for an entry and must not confirm it.
    _record_runtime_support(
        runtime, 1_100.0, inside_people=1, outside_people=1
    )
    _record_runtime_support(
        runtime, 1_800.0, inside_people=1, outside_people=0
    )

    runtime._accept_or_defer(lane_index=0, decoded=decoded, now_ms=1_800.0)

    snapshot = runtime.snapshot()
    assert snapshot["events"] == []
    assert snapshot["pending_boundary_evidence"] == 1


def test_scene_crossing_runtime_uses_one_for_one_masked_source_departure(
    tmp_path: Path,
) -> None:
    runtime = SceneCrossingRuntime(
        checkpoint_path=_checkpoint(tmp_path / "scene-crossing.pt"),
        run_id="masked-source-replacement",
    )
    decoded = DecodedCrossing(
        direction="exit",
        evidence_timestamp_ms=1_500.0,
        decision_timestamp_ms=2_200.0,
        confidence=0.8,
    )

    # Establish one inside person without creating a source departure.
    _record_runtime_support(
        runtime, 1_400.0, inside_people=1, outside_people=0
    )
    # One local inside track is lost exactly as another is born. Net occupancy
    # remains one, so ordinary count-edge settlement has no source departure.
    runtime._record_support_endpoint_lifecycle(
        (
            _endpoint_lifecycle_edge(
                kind="loss",
                camera_role="inside",
                track_id=10,
                timestamp_ms=1_500.0,
            ),
            _endpoint_lifecycle_edge(
                kind="birth",
                camera_role="inside",
                track_id=11,
                timestamp_ms=1_500.0,
            ),
        )
    )
    _record_runtime_support(
        runtime, 1_500.0, inside_people=1, outside_people=0
    )
    # Destination still requires an ordinary count arrival.
    _record_runtime_support(
        runtime, 2_000.0, inside_people=1, outside_people=1
    )

    runtime._accept_or_defer(lane_index=0, decoded=decoded, now_ms=2_200.0)
    snapshot = runtime.snapshot()

    assert [event["direction"] for event in snapshot["events"]] == ["exit"]
    assert snapshot["pending_boundary_evidence"] == 0
    assert snapshot["recent_support_decisions"][-1]["support_origin"] == (
        "masked_one_for_one_local_replacement_source"
    )


def test_scene_crossing_runtime_does_not_use_isolated_lifecycle_loss_as_support(
    tmp_path: Path,
) -> None:
    runtime = SceneCrossingRuntime(
        checkpoint_path=_checkpoint(tmp_path / "scene-crossing.pt"),
        run_id="isolated-lifecycle-loss",
    )
    decoded = DecodedCrossing(
        direction="exit",
        evidence_timestamp_ms=1_500.0,
        decision_timestamp_ms=2_200.0,
        confidence=0.8,
    )
    _record_runtime_support(
        runtime, 1_400.0, inside_people=1, outside_people=0
    )
    runtime._record_support_endpoint_lifecycle(
        (
            _endpoint_lifecycle_edge(
                kind="loss",
                camera_role="inside",
                track_id=10,
                timestamp_ms=1_500.0,
            ),
        )
    )
    # No net count change and no opposing local birth: this is ordinary churn,
    # not the one-for-one replacement pattern allowed by the fallback.
    _record_runtime_support(
        runtime, 1_500.0, inside_people=1, outside_people=0
    )
    _record_runtime_support(
        runtime, 2_000.0, inside_people=1, outside_people=1
    )

    runtime._accept_or_defer(lane_index=0, decoded=decoded, now_ms=2_200.0)
    snapshot = runtime.snapshot()

    assert snapshot["events"] == []
    assert snapshot["pending_boundary_evidence"] == 1


def test_scene_crossing_runtime_does_not_reuse_same_direction_support(tmp_path: Path) -> None:
    runtime = SceneCrossingRuntime(
        checkpoint_path=_checkpoint(tmp_path / "scene-crossing.pt"),
        run_id="support-consumption",
    )
    first = DecodedCrossing(
        direction="entry",
        evidence_timestamp_ms=1_000.0,
        decision_timestamp_ms=1_700.0,
        confidence=0.9,
    )
    echo = DecodedCrossing(
        direction="entry",
        evidence_timestamp_ms=2_000.0,
        decision_timestamp_ms=2_200.0,
        confidence=0.8,
    )
    _record_runtime_support(
        runtime, 900.0, inside_people=0, outside_people=1
    )
    _record_runtime_support(
        runtime, 1_000.0, inside_people=0, outside_people=0
    )
    _record_runtime_support(
        runtime, 1_100.0, inside_people=1, outside_people=0
    )
    runtime._accept_or_defer(lane_index=0, decoded=first, now_ms=1_700.0)

    # Fresh outside occupancy followed by a departure creates a new source
    # edge, but the consumed inside arrival from the first crossing cannot be
    # reused as this event's destination edge.
    _record_runtime_support(
        runtime, 1_900.0, inside_people=1, outside_people=1
    )
    _record_runtime_support(
        runtime, 2_100.0, inside_people=1, outside_people=0
    )
    runtime._accept_or_defer(lane_index=0, decoded=echo, now_ms=2_200.0)
    snapshot = runtime.snapshot()
    assert len(snapshot["events"]) == 1
    assert snapshot["pending_boundary_evidence"] == 1

    # A fresh inside arrival can settle the second event.
    _record_runtime_support(
        runtime, 2_250.0, inside_people=0, outside_people=0
    )
    _record_runtime_support(
        runtime, 2_300.0, inside_people=1, outside_people=0
    )
    runtime._settle_pending_support(2_300.0)
    snapshot = runtime.snapshot()
    assert len(snapshot["events"]) == 2
    assert snapshot["pending_boundary_evidence"] == 0


def test_scene_crossing_runtime_preserves_anonymous_support_multiplicity(
    tmp_path: Path,
) -> None:
    runtime = SceneCrossingRuntime(
        checkpoint_path=_checkpoint(tmp_path / "scene-crossing.pt"),
        run_id="support-multiplicity",
    )

    # Two anonymous people leave inside and arrive outside. Both reusable event
    # lanes need independent support credits.
    _record_runtime_support(
        runtime, 900.0, inside_people=2, outside_people=0
    )
    _record_runtime_support(
        runtime, 1_000.0, inside_people=0, outside_people=0
    )
    _record_runtime_support(
        runtime, 1_100.0, inside_people=0, outside_people=2
    )
    first = DecodedCrossing(
        direction="exit",
        evidence_timestamp_ms=1_000.0,
        decision_timestamp_ms=1_700.0,
        confidence=0.9,
    )
    second = DecodedCrossing(
        direction="exit",
        evidence_timestamp_ms=1_000.0,
        decision_timestamp_ms=1_700.0,
        confidence=0.85,
    )

    runtime._accept_or_defer(lane_index=0, decoded=first, now_ms=1_700.0)
    runtime._accept_or_defer(lane_index=1, decoded=second, now_ms=1_700.0)

    snapshot = runtime.snapshot()
    assert len(snapshot["events"]) == 2
    assert snapshot["pending_boundary_evidence"] == 0
    assert snapshot["support_confirmed_total"] == 2


def test_scene_crossing_runtime_does_not_reverse_exit_from_persistent_outside_occupancy(
    tmp_path: Path,
) -> None:
    runtime = SceneCrossingRuntime(
        checkpoint_path=_checkpoint(tmp_path / "scene-crossing.pt"),
        run_id="support-no-reverse-echo",
    )
    exit_event = DecodedCrossing(
        direction="exit",
        evidence_timestamp_ms=1_000.0,
        decision_timestamp_ms=1_700.0,
        confidence=0.9,
    )
    false_entry = DecodedCrossing(
        direction="entry",
        evidence_timestamp_ms=2_000.0,
        decision_timestamp_ms=2_700.0,
        confidence=0.8,
    )

    # One anonymous person leaves inside and arrives outside.
    _record_runtime_support(
        runtime, 900.0, inside_people=1, outside_people=0
    )
    _record_runtime_support(
        runtime, 1_000.0, inside_people=0, outside_people=0
    )
    _record_runtime_support(
        runtime, 1_100.0, inside_people=0, outside_people=1
    )
    runtime._accept_or_defer(
        lane_index=0, decoded=exit_event, now_ms=1_700.0
    )
    assert len(runtime.snapshot()["events"]) == 1

    # An unrelated inside actor appears later while the exited person remains
    # visible outside. Presence-based settlement used to interpret those two
    # occupancies as a reverse entry. Count-edge support has no outside
    # departure, so the reverse event must remain unconfirmed.
    _record_runtime_support(
        runtime, 2_000.0, inside_people=1, outside_people=1
    )
    runtime._accept_or_defer(
        lane_index=0, decoded=false_entry, now_ms=2_700.0
    )
    snapshot = runtime.snapshot()
    assert len(snapshot["events"]) == 1
    assert snapshot["pending_boundary_evidence"] == 1

    runtime._settle_pending_support(5_050.0)
    snapshot = runtime.snapshot()
    assert len(snapshot["events"]) == 1
    assert snapshot["pending_boundary_evidence"] == 0
    assert snapshot["support_expired_total"] == 1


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

    labels = _event_targets_for(timestamps, truth)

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


def test_scene_crossing_default_supervision_keeps_physical_truth_fixed_delay() -> None:
    timestamps = torch.arange(0.0, 3_001.0, 50.0, dtype=torch.float64)
    truth = TruthEvent("world", "ordinary", "a", "entry", 1_000.0)
    camera_meta = torch.zeros(
        (len(timestamps), len(CAMERA_ROLES), CAMERA_META_DIM), dtype=torch.float32
    )

    labels, mask = _supervision_for(timestamps, camera_meta, (truth,))

    assert labels[_target_index(timestamps, truth.timestamp_ms), 0, 0].item() == 1.0
    assert torch.all(mask == 1.0)


def test_scene_crossing_supervision_ignores_unobservable_physical_event() -> None:
    timestamps = torch.arange(0.0, 7_001.0, 50.0, dtype=torch.float64)
    observable = TruthEvent("world", "ordinary", "a", "entry", 500.0)
    unobservable = TruthEvent("world", "ordinary", "b", "exit", 3_000.0)
    camera_meta = torch.zeros(
        (len(timestamps), len(CAMERA_ROLES), CAMERA_META_DIM), dtype=torch.float32
    )
    # The first event has sparse live-person evidence on both cameras. The
    # second has inside-only evidence and must not become a positive target.
    camera_meta[2, 1, 3] = 1.0 / MAX_PEOPLE  # entry source: outside
    camera_meta[20:26, 0, 3] = 1.0 / MAX_PEOPLE  # fresh entry destination
    camera_meta[50:70, 0, 3] = 1.0 / MAX_PEOPLE

    labels, mask = _supervision_for(
        timestamps,
        camera_meta,
        (observable, unobservable),
        policy=SUPERVISION_CAUSAL_SUPPORT,
    )

    observable_center = _target_index(timestamps, observable.timestamp_ms)
    unobservable_center = _target_index(timestamps, unobservable.timestamp_ms)
    assert labels[observable_center, 0, 0].item() == 1.0
    assert labels[:, 1, :].max().item() == 0.0
    assert torch.all(mask[unobservable_center, 1, :] == 0.0)
    assert torch.all(mask[unobservable_center, 0, :] == 1.0)
    outside_ms = (
        unobservable.timestamp_ms
        + EVENT_SUPPORT_MAX_DELAY_MS
        + EVENT_HEATMAP_RADIUS_MS
        + 50.0
    )
    outside = int(outside_ms // 50.0)
    assert torch.all(mask[outside, 1, :] == 1.0)


def test_scene_crossing_supervision_delays_target_until_both_cameras_have_evidence() -> None:
    timestamps = torch.arange(0.0, 4_001.0, 50.0, dtype=torch.float64)
    truth = TruthEvent("world", "slow_out_and_back", "a", "exit", 1_000.0)
    camera_meta = torch.zeros(
        (len(timestamps), len(CAMERA_ROLES), CAMERA_META_DIM), dtype=torch.float32
    )
    camera_meta[18, 0, 3] = 1.0 / MAX_PEOPLE  # inside at 900 ms
    camera_meta[44, 1, 3] = 1.0 / MAX_PEOPLE  # outside at 2200 ms

    labels, mask = _supervision_for(
        timestamps,
        camera_meta,
        (truth,),
        policy=SUPERVISION_CAUSAL_SUPPORT,
    )

    fixed_delay_index = _target_index(timestamps, truth.timestamp_ms)
    adaptive_index = 44
    assert labels[fixed_delay_index, 1, 0].item() == 0.0
    assert labels[adaptive_index, 1, 0].item() == 1.0
    assert torch.all(mask[adaptive_index, 1, :] == 1.0)


def test_scene_crossing_unobservable_event_cannot_mask_nearby_observable_heatmap() -> None:
    timestamps = torch.arange(0.0, 4_001.0, 50.0, dtype=torch.float64)
    observable = TruthEvent("world", "crowded", "a", "entry", 500.0)
    unobservable = TruthEvent("world", "crowded", "b", "exit", 2_500.0)
    camera_meta = torch.zeros(
        (len(timestamps), len(CAMERA_ROLES), CAMERA_META_DIM), dtype=torch.float32
    )
    camera_meta[2, 1, 3] = 1.0 / MAX_PEOPLE  # entry source: outside
    camera_meta[20:26, 0, 3] = 1.0 / MAX_PEOPLE  # fresh entry destination
    camera_meta[45:55, 0, 3] = 1.0 / MAX_PEOPLE

    labels, mask = _supervision_for(
        timestamps,
        camera_meta,
        (observable, unobservable),
        policy=SUPERVISION_CAUSAL_SUPPORT,
    )

    assert torch.all(mask[labels > 0.0] == 1.0)
    unobservable_center = _target_index(timestamps, unobservable.timestamp_ms)
    assert mask[unobservable_center, 1, 0].item() == 0.0


@pytest.mark.parametrize("masked_direction", (None, 0, 1))
def test_scene_crossing_positive_weights_respect_supervised_labels(
    masked_direction: int | None,
) -> None:
    from dataclasses import replace

    labels = torch.zeros(12, len(DIRECTIONS), len(EVENT_LANES))
    labels[:8, :, 0] = 1.0
    labels[3:6, :, 1] = 0.5
    supervision = torch.ones_like(labels)
    if masked_direction is not None:
        supervision[:, masked_direction] = 0.0
        supervision[:4, 1 - masked_direction] = 0.0
    example = SceneCrossingExample(
        world_id="partially-supervised",
        family="ordinary",
        timestamps_ms=torch.arange(12, dtype=torch.float64) * 50.0,
        people=torch.zeros(12, len(CAMERA_ROLES), MAX_PEOPLE, PERSON_DIM),
        people_mask=torch.zeros(12, len(CAMERA_ROLES), MAX_PEOPLE, dtype=torch.bool),
        camera_meta=torch.zeros(12, len(CAMERA_ROLES), CAMERA_META_DIM),
        event_labels=labels,
        event_supervision_mask=supervision,
        truth_events=(),
        observable_event_keys=frozenset(),
    )
    weights = _event_positive_weights((example,))
    supervised_positives = 1.0 + (labels * supervision).sum(dim=0, dtype=torch.float64)
    supervised_total = 2.0 + supervision.sum(dim=0, dtype=torch.float64)
    expected = ((supervised_total - supervised_positives) / supervised_positives).sqrt()
    assert torch.equal(weights, expected.clamp(1.0, 18.0).float())

    # Changing an ignored positive to a negative must affect neither balancing
    # nor gradients. Whole directions and individual missing ticks both occur.
    ignored_labels_changed = torch.where(supervision == 0.0, 1.0 - labels, labels)
    changed_example = replace(example, event_labels=ignored_labels_changed)
    assert torch.equal(weights, _event_positive_weights((changed_example,)))
    logits = torch.zeros_like(labels, requires_grad=True)
    loss = _event_focal_loss(
        logits, labels, positive_weights=weights, supervision_mask=supervision
    )
    changed_loss = _event_focal_loss(
        logits, ignored_labels_changed, positive_weights=weights, supervision_mask=supervision
    )
    assert torch.isfinite(loss) and torch.equal(loss, changed_loss)
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert torch.all(logits.grad[supervision == 0.0] == 0.0)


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
        event_supervision_mask=torch.ones_like(event_labels),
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
        event_supervision_mask=torch.ones_like(event_labels),
        truth_events=positive_truth,
        observable_event_keys=frozenset(),
    )

    *_inputs, valid, train_weights, source_preservation_mode = _collate((negative, positive))

    assert valid.all()
    assert torch.all(train_weights[0] == HARD_NEGATIVE_SEQUENCE_WEIGHT)
    assert torch.all(train_weights[1] == 1.0)
    assert torch.all(source_preservation_mode == SOURCE_PRESERVATION_FULL)


def test_scene_crossing_collate_accepts_uniform_extended_lifecycle_width() -> None:
    timestamps = torch.tensor((0.0, 50.0), dtype=torch.float64)
    event_labels = torch.zeros(
        (2, len(DIRECTIONS), len(EVENT_LANES)), dtype=torch.float32
    )
    lifecycle = torch.arange(80, dtype=torch.float32).reshape(2, 40)
    example = SceneCrossingExample(
        world_id="extended-lifecycle",
        family="ordinary",
        timestamps_ms=timestamps,
        people=torch.zeros(
            2, len(CAMERA_ROLES), MAX_PEOPLE, PERSON_DIM, dtype=torch.float32
        ),
        people_mask=torch.zeros(
            2, len(CAMERA_ROLES), MAX_PEOPLE, dtype=torch.bool
        ),
        camera_meta=torch.zeros(
            2, len(CAMERA_ROLES), CAMERA_META_DIM, dtype=torch.float32
        ),
        lifecycle_events=lifecycle,
        event_labels=event_labels,
        event_supervision_mask=torch.ones_like(event_labels),
        truth_events=(),
        observable_event_keys=frozenset(),
    )

    _people, _mask, _camera, batched_lifecycle, *_rest = _collate((example,))

    assert batched_lifecycle.shape == (1, 2, 40)
    assert torch.equal(batched_lifecycle[0], lifecycle)


def test_scene_crossing_collate_rejects_mixed_lifecycle_widths() -> None:
    from dataclasses import replace

    timestamps = torch.tensor((0.0, 50.0), dtype=torch.float64)
    event_labels = torch.zeros(
        (2, len(DIRECTIONS), len(EVENT_LANES)), dtype=torch.float32
    )
    base = SceneCrossingExample(
        world_id="base-lifecycle",
        family="ordinary",
        timestamps_ms=timestamps,
        people=torch.zeros(
            2, len(CAMERA_ROLES), MAX_PEOPLE, PERSON_DIM, dtype=torch.float32
        ),
        people_mask=torch.zeros(
            2, len(CAMERA_ROLES), MAX_PEOPLE, dtype=torch.bool
        ),
        camera_meta=torch.zeros(
            2, len(CAMERA_ROLES), CAMERA_META_DIM, dtype=torch.float32
        ),
        lifecycle_events=torch.zeros(2, LIFECYCLE_EVENT_DIM),
        event_labels=event_labels,
        event_supervision_mask=torch.ones_like(event_labels),
        truth_events=(),
        observable_event_keys=frozenset(),
    )
    extended = replace(
        base,
        world_id="extended-lifecycle",
        lifecycle_events=torch.zeros(2, LIFECYCLE_EVENT_DIM + 16),
    )

    with pytest.raises(ValueError, match="mixes lifecycle widths"):
        _collate((base, extended))


def test_scene_crossing_collate_uses_one_sided_preservation_for_negative_reconstruction() -> None:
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

    def example(
        world_id: str,
        family: str,
        *,
        truth_events: tuple[TruthEvent, ...] = (),
    ) -> SceneCrossingExample:
        return SceneCrossingExample(
            world_id=world_id,
            family=family,
            timestamps_ms=timestamps,
            people=people,
            people_mask=people_mask,
            camera_meta=camera_meta,
            event_labels=event_labels,
            event_supervision_mask=torch.ones_like(event_labels),
            truth_events=truth_events,
            observable_event_keys=frozenset(),
        )

    positive_truth = (TruthEvent("positive-reconstruction", "ordinary", "a", "exit", 50.0),)
    *_inputs, source_preservation_mode = _collate(
        (
            example("base", "ordinary"),
            example("negative-control", "reconstruction:negative-control"),
            example(
                "positive-reconstruction",
                "reconstruction:sep29-long-blind-zone-exit",
                truth_events=positive_truth,
            ),
        )
    )

    assert torch.all(source_preservation_mode[0] == SOURCE_PRESERVATION_FULL)
    assert torch.all(source_preservation_mode[1] == SOURCE_PRESERVATION_NOINCREASE)
    assert torch.all(source_preservation_mode[2] == SOURCE_PRESERVATION_NONE)


def test_scene_crossing_collate_accepts_per_timestep_preservation_override() -> None:
    timestamps = torch.tensor((0.0, 50.0, 100.0), dtype=torch.float64)
    people = torch.zeros(
        (3, len(CAMERA_ROLES), MAX_PEOPLE, PERSON_DIM), dtype=torch.float32
    )
    people_mask = torch.zeros(
        (3, len(CAMERA_ROLES), MAX_PEOPLE), dtype=torch.bool
    )
    camera_meta = torch.zeros(
        (3, len(CAMERA_ROLES), CAMERA_META_DIM), dtype=torch.float32
    )
    event_labels = torch.zeros(
        (3, len(DIRECTIONS), len(EVENT_LANES)), dtype=torch.float32
    )
    override = torch.tensor(
        (SOURCE_PRESERVATION_FULL, SOURCE_PRESERVATION_NONE, SOURCE_PRESERVATION_NOINCREASE),
        dtype=torch.uint8,
    )
    example = SceneCrossingExample(
        world_id="override",
        family="ordinary",
        timestamps_ms=timestamps,
        people=people,
        people_mask=people_mask,
        camera_meta=camera_meta,
        event_labels=event_labels,
        event_supervision_mask=torch.ones_like(event_labels),
        truth_events=(),
        observable_event_keys=frozenset(),
        source_preservation_mode=override,
    )

    *_inputs, source_preservation_mode = _collate((example,))

    assert torch.equal(source_preservation_mode[0], override)


def test_scene_crossing_source_preservation_kl_is_zero_at_teacher_and_positive_after_drift() -> None:
    teacher_logits = torch.tensor(
        [[[[0.2, -0.7], [1.1, -1.8]], [[0.4, -0.2], [0.0, 0.9]]]],
        dtype=torch.float32,
    )
    preservation_mode = torch.full((1, 2), SOURCE_PRESERVATION_FULL, dtype=torch.uint8)

    identical = _source_preservation_kl(
        teacher_logits.clone(),
        teacher_logits,
        preservation_mode=preservation_mode,
    )
    drifted = _source_preservation_kl(
        teacher_logits + 0.8,
        teacher_logits,
        preservation_mode=preservation_mode,
    )

    assert identical.item() == pytest.approx(0.0, abs=1e-6)
    assert drifted.item() > 0.0


def test_scene_crossing_cached_teacher_logits_match_live_batched_teacher() -> None:
    generator = torch.Generator().manual_seed(8127)
    examples = []
    for index, steps in enumerate((3, 7)):
        labels = torch.zeros((steps, len(DIRECTIONS), len(EVENT_LANES)))
        examples.append(
            SceneCrossingExample(
                world_id=f"teacher-cache-{index}",
                family="ordinary",
                timestamps_ms=torch.arange(steps, dtype=torch.float64) * 50.0,
                people=torch.randn(
                    steps,
                    len(CAMERA_ROLES),
                    MAX_PEOPLE,
                    PERSON_DIM,
                    generator=generator,
                ),
                people_mask=torch.rand(
                    steps,
                    len(CAMERA_ROLES),
                    MAX_PEOPLE,
                    generator=generator,
                )
                > 0.4,
                camera_meta=torch.randn(
                    steps,
                    len(CAMERA_ROLES),
                    CAMERA_META_DIM,
                    generator=generator,
                ),
                event_labels=labels,
                event_supervision_mask=torch.ones_like(labels),
                truth_events=(),
                observable_event_keys=frozenset(),
            )
        )

    teacher = SceneCrossingModel().eval()
    with torch.inference_mode():
        cached_rows = [
            teacher(
                example.people.unsqueeze(0),
                example.people_mask.unsqueeze(0),
                example.camera_meta.unsqueeze(0),
            )[0]
            for example in examples
        ]
        (
            people,
            people_mask,
            camera_meta,
            lifecycle_events,
            _labels,
            _supervision,
            valid,
            _weights,
            _preservation,
            cached_teacher,
        ) = _collate_with_teacher(tuple(zip(examples, cached_rows, strict=True)))
        live_teacher = teacher(people, people_mask, camera_meta, lifecycle_events)

    torch.testing.assert_close(
        cached_teacher[valid],
        live_teacher[valid],
        rtol=0.0,
        atol=1e-6,
    )


def test_scene_crossing_batched_teacher_cache_preserves_order_and_prefixes() -> None:
    generator = torch.Generator().manual_seed(9127)
    examples = []
    for index, steps in enumerate((2, 5, 3)):
        labels = torch.zeros((steps, len(DIRECTIONS), len(EVENT_LANES)))
        examples.append(
            SceneCrossingExample(
                world_id=f"teacher-batch-{index}",
                family="ordinary",
                timestamps_ms=torch.arange(steps, dtype=torch.float64) * 50.0,
                people=torch.randn(
                    steps,
                    len(CAMERA_ROLES),
                    MAX_PEOPLE,
                    PERSON_DIM,
                    generator=generator,
                ),
                people_mask=torch.rand(
                    steps,
                    len(CAMERA_ROLES),
                    MAX_PEOPLE,
                    generator=generator,
                )
                > 0.4,
                camera_meta=torch.randn(
                    steps,
                    len(CAMERA_ROLES),
                    CAMERA_META_DIM,
                    generator=generator,
                ),
                event_labels=labels,
                event_supervision_mask=torch.ones_like(labels),
                truth_events=(),
                observable_event_keys=frozenset(),
            )
        )

    teacher = SceneCrossingModel().eval()
    with torch.inference_mode():
        expected = [
            teacher(
                example.people.unsqueeze(0),
                example.people_mask.unsqueeze(0),
                example.camera_meta.unsqueeze(0),
            )[0]
            for example in examples
        ]
        cached = _batched_logits_for_examples(
            teacher,
            examples,
            batch_size=2,
            device=torch.device("cpu"),
        )

    assert [tuple(row.shape) for row in cached] == [
        tuple(row.shape) for row in expected
    ]
    for actual, reference in zip(cached, expected, strict=True):
        torch.testing.assert_close(actual, reference, rtol=0.0, atol=1e-6)


def test_scene_crossing_noincrease_preservation_allows_lower_logits_only() -> None:
    teacher_logits = torch.zeros((1, 2, len(DIRECTIONS), len(EVENT_LANES)))
    preservation_mode = torch.full(
        (1, 2), SOURCE_PRESERVATION_NOINCREASE, dtype=torch.uint8
    )

    lower = _source_preservation_kl(
        teacher_logits - 0.8,
        teacher_logits,
        preservation_mode=preservation_mode,
    )
    higher = _source_preservation_kl(
        teacher_logits + 0.8,
        teacher_logits,
        preservation_mode=preservation_mode,
    )

    assert lower.item() == pytest.approx(0.0, abs=1e-6)
    assert higher.item() > 0.0


def test_scene_crossing_train_model_can_select_epoch_by_external_validation_key() -> None:
    steps = 2
    labels = torch.zeros((steps, len(DIRECTIONS), len(EVENT_LANES)))
    example = SceneCrossingExample(
        world_id="selection-callback",
        family="ordinary",
        timestamps_ms=torch.arange(steps, dtype=torch.float64) * 50.0,
        people=torch.zeros(steps, len(CAMERA_ROLES), MAX_PEOPLE, PERSON_DIM),
        people_mask=torch.zeros(
            steps, len(CAMERA_ROLES), MAX_PEOPLE, dtype=torch.bool
        ),
        camera_meta=torch.zeros(steps, len(CAMERA_ROLES), CAMERA_META_DIM),
        event_labels=labels,
        event_supervision_mask=torch.ones_like(labels),
        truth_events=(),
        observable_event_keys=frozenset(),
    )
    keys = iter(((2.0,), (0.0,), (1.0,)))

    _model, selected_epoch, _selected_loss, rows = train_model(
        (example,),
        (example,),
        model_seed=731,
        epochs=2,
        batch_size=1,
        learning_rate=1e-4,
        device=torch.device("cpu"),
        initial_model=SceneCrossingModel(),
        selection_key_fn=lambda _model: next(keys),
    )

    assert selected_epoch == 1
    assert [row["selection_key"] for row in rows] == [[0.0], [1.0]]


def test_calibration_replays_live_settlement_and_cache_preserves_endpoints(tmp_path: Path) -> None:
    from pipeline.passage.training.curriculum import CurriculumWorld
    from pipeline.passage.training.crowded_worlds import CrowdedWorld
    from pipeline.passage.training.worlds import Actor
    from pipeline.passage.training.scene_crossing import (
        _example_for_item,
        _example_to_cache,
        _example_from_cache,
        _events_for_logits,
        _calibration_frames,
        _calibration_support_steps,
    )
    from pipeline.passage.training.train import samples_for_world
    from pipeline.passage.training.runtime_replay import (
        replay_runtime_tape,
        settled_events_from_snapshot,
    )

    world = CrowdedWorld("calibration-parity", "test", 73, "double_exit_close", (
        Actor("subject", "exit", 2.35, 1.8, start_ms=0, end_ms=4500),
    ))
    item = CurriculumWorld("ordinary", world)
    example = _example_for_item(item)
    cache_path = tmp_path / "features.pt"
    torch.save(_example_to_cache(example), cache_path)
    cached = _example_from_cache(torch.load(cache_path, weights_only=True, mmap=True))
    assert cached.endpoint_edges == example.endpoint_edges
    assert any(edge.snapshot is not None for edges in cached.endpoint_edges for edge in edges)
    logits = torch.full((len(example.timestamps_ms), len(DIRECTIONS), len(EVENT_LANES)), -10.0)
    crossing = example.truth_events[0]
    target = crossing.timestamp_ms + DECISION_DELAY_MS
    index = next(i for i, timestamp in enumerate(example.timestamps_ms.tolist()) if timestamp >= target)
    logits[index, DIRECTIONS.index("exit"), 0] = 10.0
    # A second strong proposal has no unused handoff and must be rejected.
    logits[min(index + 20, len(logits) - 1), DIRECTIONS.index("exit"), 0] = 10.0
    by_timestamp = dict(zip(example.timestamps_ms.tolist(), logits.unbind(), strict=True))
    runtime = SceneCrossingRuntime(checkpoint_path=_checkpoint(tmp_path / "parity.pt"), run_id=world.world_id)
    runtime.model.forward_step = lambda *args, timestamp_ms, **kwargs: by_timestamp[timestamp_ms]
    build = samples_for_world(item, start_observe_seconds=1.0)
    live = tuple(settled_events_from_snapshot(replay_runtime_tape(runtime, build.tape), stream_id=world.world_id))
    calibrated = _events_for_logits(cached, logits, thresholds=runtime.thresholds,
                                   peak_prominence=runtime.peak_prominence)
    frames = _calibration_frames(cached)
    prepared = _events_for_logits(cached, logits, thresholds=runtime.thresholds,
        peak_prominence=runtime.peak_prominence, frames=frames,
        support_steps=_calibration_support_steps(cached, frames))
    assert len(live) == 1
    assert prepared == calibrated == live


@pytest.mark.parametrize("source_vx", [0.0, 2.0])
def test_prepared_calibration_keeps_endpoint_veto_and_masked_source(source_vx: float) -> None:
    from dataclasses import replace
    from pipeline.passage.training.scene_crossing import (
        _calibration_frames,
        _calibration_support_steps,
        _events_for_logits,
    )

    timestamps = torch.arange(0, 5_000, 50, dtype=torch.float64)
    count_rows = []
    endpoints = []
    for timestamp in timestamps.tolist():
        inside = 1 + int(timestamp >= 1_100)
        outside = int(timestamp < 900 or timestamp >= 2_000)
        count_rows.append([[1, 1, 0, inside / MAX_PEOPLE], [1, 1, 0, outside / MAX_PEOPLE]])
        edges = []
        if timestamp == 900:
            edge = _endpoint_lifecycle_edge(kind="loss", camera_role="outside",
                track_id=1, timestamp_ms=timestamp)
            edges.append(replace(edge, snapshot=replace(edge.snapshot, vx_750=source_vx)))
        if timestamp == 1_500:
            edges.extend((_endpoint_lifecycle_edge(kind="loss", camera_role="inside",
                track_id=2, timestamp_ms=timestamp),
                _endpoint_lifecycle_edge(kind="birth", camera_role="inside",
                track_id=3, timestamp_ms=timestamp)))
        endpoints.append(tuple(edges))
    example = SceneCrossingExample(world_id="prepared-endpoints", family="test",
        timestamps_ms=timestamps, people=torch.zeros(len(timestamps), 2, MAX_PEOPLE, PERSON_DIM),
        people_mask=torch.zeros(len(timestamps), 2, MAX_PEOPLE, dtype=torch.bool),
        camera_meta=torch.tensor(count_rows), event_labels=torch.zeros(len(timestamps), 2, 2),
        event_supervision_mask=torch.ones(len(timestamps), 2, 2), truth_events=(),
        observable_event_keys=frozenset(), endpoint_edges=tuple(endpoints))
    logits = torch.full_like(example.event_labels, -10.0)
    logits[34, DIRECTIONS.index("entry"), 0] = 10.0
    logits[44, DIRECTIONS.index("exit"), 0] = 10.0
    frames = _calibration_frames(example)
    steps = _calibration_support_steps(example, frames)
    arguments = dict(thresholds=((0.5, 0.5), (0.5, 0.5)), peak_prominence=0.25, frames=frames)
    ordinary = _events_for_logits(example, logits, **arguments)
    prepared = _events_for_logits(example, logits, support_steps=steps, **arguments)
    assert prepared == ordinary
    assert [event.direction for event in prepared] == (["entry", "exit"] if source_vx == 0 else ["exit"])


def test_prepared_calibration_keeps_counterflow_and_capacity_after_queue_wrap() -> None:
    from pipeline.passage.training.scene_crossing import (
        _calibration_frames,
        _calibration_support_steps,
        _events_for_logits,
    )

    timestamps = torch.arange(0, 40_000, 50, dtype=torch.float64)
    counts = []
    for timestamp in timestamps.tolist():
        if timestamp < 30_000:
            inside = outside = int((timestamp // 50) % 2)
        else:
            inside = 2 if timestamp < 31_000 else 0
            outside = 0 if timestamp < 31_200 else 2
        counts.append([[1, 1, 0, inside / MAX_PEOPLE], [1, 1, 0, outside / MAX_PEOPLE]])
    example = SceneCrossingExample(world_id="prepared-capacity", family="test",
        timestamps_ms=timestamps, people=torch.zeros(len(timestamps), 2, MAX_PEOPLE, PERSON_DIM),
        people_mask=torch.zeros(len(timestamps), 2, MAX_PEOPLE, dtype=torch.bool),
        camera_meta=torch.tensor(counts), event_labels=torch.zeros(len(timestamps), 2, 2),
        event_supervision_mask=torch.ones(len(timestamps), 2, 2), truth_events=(),
        observable_event_keys=frozenset())
    logits = torch.full_like(example.event_labels, -10.0)
    logits[638, DIRECTIONS.index("exit"), :] = 10.0
    # No new count edges corroborate these opposites; the live counterflow
    # fallback must retain them after earlier support has been consumed.
    logits[700, :, 0] = 10.0
    frames = _calibration_frames(example)
    arguments = dict(thresholds=((0.5, 0.5), (0.5, 0.5)), peak_prominence=0.25, frames=frames)
    ordinary = _events_for_logits(example, logits, **arguments)
    prepared = _events_for_logits(example, logits,
        support_steps=_calibration_support_steps(example, frames), **arguments)
    assert prepared == ordinary
    assert [event.direction for event in prepared] == ["exit", "exit", "entry", "exit"]


def test_pack_people_prioritizes_doorway_proximity_when_crowded() -> None:
    stream = SceneCrossingFeatureStream()
    # Inside camera ("A"): doorway is on the left (cx -> 0).
    # 9 seated far-right tracks with high confidence + 1 low-confidence doorway track at left.
    inside_tracks = [
        PersonTrack(track_id=i, bbox=(600 + i * 50, 300, 680 + i * 50, 500), confidence=0.95)
        for i in range(1, 10)
    ]
    inside_tracks.append(PersonTrack(track_id=99, bbox=(10, 200, 90, 520), confidence=0.40))
    people_in, mask_in, count_in = stream._pack_people(
        slot_id="A",
        timestamp_ms=100.0,
        person_tracks=inside_tracks,
        frame_size=(1280, 720),
        tracker_lifecycle=None,
    )
    assert count_in == MAX_PEOPLE
    assert int(mask_in.sum()) == MAX_PEOPLE
    # Slot 0 must be the doorway track (cx ~ 50/1280 = 0.039), not dropped by -confidence.
    assert float(people_in[0, 0]) < 0.10

    # Outside camera ("B"): doorway is on the right (cx -> 1).
    outside_tracks = [
        PersonTrack(track_id=i, bbox=(40 + i * 50, 300, 120 + i * 50, 500), confidence=0.95)
        for i in range(1, 10)
    ]
    outside_tracks.append(PersonTrack(track_id=199, bbox=(1180, 200, 1270, 520), confidence=0.40))
    people_out, mask_out, count_out = stream._pack_people(
        slot_id="B",
        timestamp_ms=100.0,
        person_tracks=outside_tracks,
        frame_size=(1280, 720),
        tracker_lifecycle=None,
    )
    assert count_out == MAX_PEOPLE
    assert int(mask_out.sum()) == MAX_PEOPLE
    # Slot 0 must be the right-edge doorway track (cx ~ 1225/1280 = 0.957).
    assert float(people_out[0, 0]) > 0.90
