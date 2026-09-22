from __future__ import annotations

from pathlib import Path

import pytest
import torch

from smartcampus.passage.legacy.context_sequence import (
    CONTEXT_FUTURE_SECONDS,
    CONTEXT_HISTORY_SECONDS,
    CONTEXT_SAMPLE_HZ,
    CONTEXT_STEP_DIM,
    CONTEXT_STEP_FEATURES,
    PassageContextGRU,
    build_context_sequence,
    mask_context_sequence,
)
from smartcampus.passage.legacy.context_residual import PassageContextResidualGRU
from smartcampus.passage.track_sequence import (
    DECISION_CONTEXT_DIM,
    DECISION_CONTEXT_FEATURES,
    TRACK_STEP_DIM,
    TRACK_STEP_FEATURES,
    PassageTrackGRU,
    pack_decision_context,
)
from smartcampus.passage.training.installed_evaluation import _load_checkpoint
from smartcampus.passage.training.runtime_tape import (
    CameraSample,
    LifecycleWindow,
    RuntimeTape,
    TrackBoundary,
)


def _observation(*, role: str, slot: str, track_id: int, frame: int, x1: int) -> dict[str, object]:
    return {
        "slot_id": slot,
        "camera_role": role,
        "local_track_id": track_id,
        "timestamp_ms": 1_000.0,
        "frame_index": frame,
        "bbox": [x1, 100, x1 + 100, 400],
        "frame_size": [1_000, 500],
        "detection_confidence": 0.8,
        "association": {},
        "pose_keypoints": [[0.0, 0.0, 0.0] for _ in range(17)],
    }


def _window() -> LifecycleWindow:
    return LifecycleWindow(
        slot_id="A",
        camera_role="inside",
        local_track_id=7,
        boundary="end",
        evidence_timestamp_ms=1_000.0,
        decision_timestamp_ms=1_500.0,
        evidence_frame_index=10,
        decision_frame_index=15,
        window_start_ms=0.0,
        features=torch.zeros((3, TRACK_STEP_DIM), dtype=torch.float32),
    )


def test_context_excludes_target_track_but_keeps_peer_camera_evidence() -> None:
    tape = RuntimeTape(
        observations=(
            _observation(role="inside", slot="A", track_id=7, frame=10, x1=0),
            _observation(role="outside", slot="B", track_id=3, frame=10, x1=800),
        ),
        camera_samples=(
            CameraSample("A", "inside", 1_000.0, 10),
            CameraSample("B", "outside", 1_000.0, 10),
        ),
    )

    context = build_context_sequence(tape, _window())

    assert context.shape[1] == CONTEXT_STEP_DIM
    step = int(torch.argmin(torch.abs(context[:, 0])).item())
    inside_count = CONTEXT_STEP_FEATURES.index("inside_person_count")
    outside_count = CONTEXT_STEP_FEATURES.index("outside_person_count")
    assert context[step, inside_count].item() == 0.0
    assert context[step, outside_count].item() == 0.25


def test_context_exposes_anonymous_recent_peer_lifecycle_without_target_leakage() -> None:
    tape = RuntimeTape(
        observations=(
            {
                **_observation(role="inside", slot="A", track_id=7, frame=10, x1=0),
                "timestamp_ms": 900.0,
            },
            {
                **_observation(role="outside", slot="B", track_id=3, frame=9, x1=800),
                "timestamp_ms": 900.0,
            },
            {
                **_observation(role="outside", slot="B", track_id=4, frame=10, x1=700),
                "timestamp_ms": 1_000.0,
            },
        ),
        boundaries=(
            TrackBoundary("A", "inside", 7, "retired", 1_000.0, 10),
            TrackBoundary("B", "outside", 3, "retired", 1_000.0, 10),
        ),
        camera_samples=(
            CameraSample("A", "inside", 1_000.0, 10),
            CameraSample("B", "outside", 1_000.0, 10),
        ),
    )

    context = build_context_sequence(tape, _window())

    step = int(torch.argmin(torch.abs(context[:, 0])).item())
    assert context[step, CONTEXT_STEP_FEATURES.index("inside_recent_birth_count")].item() == 0.0
    assert context[step, CONTEXT_STEP_FEATURES.index("inside_recent_retired_count")].item() == 0.0
    assert context[step, CONTEXT_STEP_FEATURES.index("outside_recent_birth_count")].item() == 0.5
    assert context[step, CONTEXT_STEP_FEATURES.index("outside_recent_retired_count")].item() == 0.25


def test_context_never_reads_past_the_runtime_decision_time() -> None:
    window = LifecycleWindow(
        slot_id="A",
        camera_role="inside",
        local_track_id=7,
        boundary="start",
        evidence_timestamp_ms=1_000.0,
        decision_timestamp_ms=2_000.0,
        evidence_frame_index=10,
        decision_frame_index=20,
        window_start_ms=1_000.0,
        features=torch.zeros((3, TRACK_STEP_DIM), dtype=torch.float32),
    )
    tape = RuntimeTape(
        observations=(
            {
                **_observation(role="outside", slot="B", track_id=3, frame=20, x1=800),
                "timestamp_ms": 2_000.0,
            },
            {
                **_observation(role="outside", slot="B", track_id=4, frame=21, x1=100),
                "timestamp_ms": 2_100.0,
            },
        ),
        camera_samples=(
            CameraSample("B", "outside", 2_000.0, 20),
            CameraSample("B", "outside", 2_100.0, 21),
        ),
    )

    context = build_context_sequence(tape, window)

    relative_index = CONTEXT_STEP_FEATURES.index("relative_evidence_seconds")
    outside_count = CONTEXT_STEP_FEATURES.index("outside_person_count")
    assert context[-1, relative_index].item() == pytest.approx(1.0)
    assert context[-1, outside_count].item() == pytest.approx(0.25)
    assert context.shape[0] == 26


def test_target_camera_ablation_masks_only_peer_camera_features() -> None:
    context = torch.ones((2, CONTEXT_STEP_DIM), dtype=torch.float32)

    masked = mask_context_sequence(
        context,
        target_camera_role="inside",
        mode="target_camera",
    )

    assert masked[:, CONTEXT_STEP_FEATURES.index("relative_evidence_seconds")].tolist() == [1.0, 1.0]
    assert masked[:, CONTEXT_STEP_FEATURES.index("inside_available")].tolist() == [1.0, 1.0]
    for name in CONTEXT_STEP_FEATURES:
        if name.startswith("outside_"):
            assert torch.count_nonzero(masked[:, CONTEXT_STEP_FEATURES.index(name)]).item() == 0


@pytest.mark.parametrize("future_offset_ms", [1.0, 25.0, 50.0, 75.0])
def test_context_nearest_frame_tolerance_cannot_cross_decision_time(future_offset_ms) -> None:
    from dataclasses import replace

    window = _window()
    before = window.decision_timestamp_ms - 60.0
    after = window.decision_timestamp_ms + future_offset_ms
    observed = RuntimeTape(
        observations=({**_observation(role="outside", slot="B", track_id=3, frame=14, x1=800),
                       "timestamp_ms": before},),
        camera_samples=(CameraSample("B", "outside", before, 14),),
    )
    later = replace(observed,
        observations=observed.observations + (
            {**_observation(role="outside", slot="B", track_id=4, frame=15, x1=100),
             "timestamp_ms": after},),
        camera_samples=observed.camera_samples + (CameraSample("B", "outside", after, 15),),
    )
    # The offline tape has future data, but the live decision could not see it.
    assert torch.equal(build_context_sequence(observed, window), build_context_sequence(later, window))


def test_context_checkpoint_round_trips_through_shared_loader(tmp_path: Path) -> None:
    model = PassageContextGRU(
        hidden_size=8,
        context_hidden_size=4,
        context_mode="both",
    )
    path = tmp_path / "context.pt"
    torch.save(
        {
            "schema_version": 3,
            "mode": "target_track_plus_anonymous_camera_context_gru",
            "model_kind": "track_context_gru",
            "input_dim": TRACK_STEP_DIM,
            "decision_context_dim": DECISION_CONTEXT_DIM,
            "decision_context_features": list(DECISION_CONTEXT_FEATURES),
            "decision_head": "boundary_film_linear",
            "hidden_size": 8,
            "classes": list(PassageContextGRU.CLASS_NAMES),
            "features": list(TRACK_STEP_FEATURES),
            "context_mode": "both",
            "context_hidden_size": 4,
            "context_input_dim": CONTEXT_STEP_DIM,
            "context_features": list(CONTEXT_STEP_FEATURES),
            "context_sample_hz": CONTEXT_SAMPLE_HZ,
            "context_history_seconds": CONTEXT_HISTORY_SECONDS,
            "context_future_seconds": CONTEXT_FUTURE_SECONDS,
            "state_dict": model.state_dict(),
        },
        path,
    )

    loaded, metadata = _load_checkpoint(path)

    assert isinstance(loaded, PassageContextGRU)
    assert loaded.context_mode == "both"
    assert loaded.context_hidden_size == 4
    assert metadata["schema_version"] == 3


def test_residual_context_starts_exactly_at_local_checkpoint_behavior() -> None:
    torch.manual_seed(17)
    local = PassageTrackGRU(hidden_size=8, decision_head="boundary_film_linear")
    sequences = torch.randn((2, 4, TRACK_STEP_DIM), dtype=torch.float32)
    lengths = torch.tensor([4, 3], dtype=torch.long)
    decision_context = torch.tensor(
        [pack_decision_context("start"), pack_decision_context("end")],
        dtype=torch.float32,
    )
    context_sequences = torch.randn((2, 5, CONTEXT_STEP_DIM), dtype=torch.float32)
    context_lengths = torch.tensor([5, 4], dtype=torch.long)
    expected = local(sequences, lengths, decision_context=decision_context)

    residual = PassageContextResidualGRU(
        local,
        context_hidden_size=4,
        context_mode="both",
        freeze_local=True,
    )
    actual = residual(
        sequences,
        lengths,
        decision_context=decision_context,
        context_sequences=context_sequences,
        context_lengths=context_lengths,
    )

    assert torch.equal(actual, expected)
    assert all(not parameter.requires_grad for parameter in residual.local_model.parameters())
    assert all(parameter.requires_grad for parameter in residual.context_gru.parameters())
    assert all(parameter.requires_grad for parameter in residual.residual_head.parameters())


def test_start_only_residual_preserves_end_logits_exactly() -> None:
    torch.manual_seed(19)
    local = PassageTrackGRU(hidden_size=8, decision_head="boundary_film_linear")
    sequences = torch.randn((2, 4, TRACK_STEP_DIM), dtype=torch.float32)
    lengths = torch.tensor([4, 3], dtype=torch.long)
    decision_context = torch.tensor(
        [pack_decision_context("end"), pack_decision_context("end")],
        dtype=torch.float32,
    )
    context_sequences = torch.randn((2, 5, CONTEXT_STEP_DIM), dtype=torch.float32)
    context_lengths = torch.tensor([5, 4], dtype=torch.long)
    residual = PassageContextResidualGRU(
        local,
        context_hidden_size=4,
        context_mode="both",
        residual_boundary_mode="start_only",
        freeze_local=True,
    )
    with torch.no_grad():
        residual.residual_head.weight.fill_(0.5)
        residual.residual_head.bias.fill_(0.5)

    expected = local(sequences, lengths, decision_context=decision_context)
    actual = residual(
        sequences,
        lengths,
        decision_context=decision_context,
        context_sequences=context_sequences,
        context_lengths=context_lengths,
    )

    assert torch.equal(actual, expected)


def test_residual_context_checkpoint_round_trips_through_shared_loader(tmp_path: Path) -> None:
    local = PassageTrackGRU(hidden_size=8, decision_head="boundary_film_linear")
    model = PassageContextResidualGRU(
        local,
        context_hidden_size=4,
        context_mode="both",
        freeze_local=True,
    )
    path = tmp_path / "residual-context.pt"
    torch.save(
        {
            "schema_version": 4,
            "mode": "frozen_local_plus_anonymous_camera_context_residual_gru",
            "model_kind": "track_context_residual_gru",
            "input_dim": TRACK_STEP_DIM,
            "decision_context_dim": DECISION_CONTEXT_DIM,
            "decision_context_features": list(DECISION_CONTEXT_FEATURES),
            "decision_head": "boundary_film_linear",
            "hidden_size": 8,
            "classes": list(PassageContextResidualGRU.CLASS_NAMES),
            "features": list(TRACK_STEP_FEATURES),
            "context_mode": "both",
            "context_architecture": "residual",
            "context_hidden_size": 4,
            "context_input_dim": CONTEXT_STEP_DIM,
            "context_features": list(CONTEXT_STEP_FEATURES),
            "context_sample_hz": CONTEXT_SAMPLE_HZ,
            "context_history_seconds": CONTEXT_HISTORY_SECONDS,
            "context_future_seconds": CONTEXT_FUTURE_SECONDS,
            "base_model_sha256": "a" * 64,
            "local_model_frozen": True,
            "state_dict": model.state_dict(),
        },
        path,
    )

    loaded, metadata = _load_checkpoint(path)

    assert isinstance(loaded, PassageContextResidualGRU)
    assert loaded.context_mode == "both"
    assert loaded.context_hidden_size == 4
    assert metadata["schema_version"] == 4
