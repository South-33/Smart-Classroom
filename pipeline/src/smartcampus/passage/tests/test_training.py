from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import inspect
import json
from pathlib import Path
import threading
import time
from dataclasses import replace

import pytest
import torch

import smartcampus.passage.training.train as train_module
from smartcampus.passage.legacy.context_sequence import CONTEXT_STEP_DIM
from smartcampus.passage.training.curriculum import CurriculumCounts, build_curriculum
from smartcampus.passage.training.failure_reconstruction import load_family_specs

from smartcampus.passage.training.runtime_tape import (
    BoundaryPrediction,
    RuntimeTape,
    TrackBoundary,
    lifecycle_windows,
    settle_boundary_predictions,
)
from smartcampus.passage.training.train import (
    DEFAULT_HISTORY_SECONDS,
    DEFAULT_MIN_SEQUENCE_STEPS,
    DEFAULT_SAMPLE_HZ,
    DEFAULT_START_OBSERVE_SECONDS,
    DatasetBuild,
    RuntimeDecisionSample,
    TrackSample,
    TruthEvent,
    _batches,
    _boundary_event,
    _build_or_load_dataset,
    _build_or_load_population,
    _class_weight_values,
    _class_weight_report,
    _dataset_cache_binding,
    _redundant_event_endpoint_indices,
    _event_metrics,
    _labelled_window_oracle_event_metrics,
    _label_lifecycle_windows,
    _zero_curriculum_counts,
    _predicted_direction,
    _select_training_samples,
    _settle_predictions_by_stream,
    samples_for_world,
)


def _empty_dataset_build() -> DatasetBuild:
    return DatasetBuild(
        samples=[],
        runtime_samples=[],
        worlds=0,
        mixed_actor_tracks=0,
        insufficient_observation_tracks=0,
        ambiguous_scorer_windows=0,
        redundant_event_endpoint_labels=0,
        conflicting_identical_boundaries=0,
        censored_track_ends=0,
        missing_terminal_boundaries=0,
        truth_events=0,
        observable_truth_events=0,
        sequence_omitted_truth_events=0,
        truth_event_rows=(),
        observable_event_keys=frozenset(),
        unobservable_truth_preview=[],
        sequence_omitted_truth_preview=[],
    )


def test_active_curriculum_allows_zero_builtin_counts_for_family_only_runs() -> None:
    counts = CurriculumCounts(
        ordinary=0,
        crowded=0,
        mirrored_crowded=0,
        reverse_edge_negative=0,
        slow_out_and_back=0,
        archive_failure_per_pattern=0,
        near_jamb_transfer=0,
        inside_edge_entry_transfer=0,
    )
    assert build_curriculum(split="family-only", counts=counts) == ()


def test_dataset_cache_reuses_only_exact_bound_dataset_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_path = tmp_path / "dataset.pt"
    counts = CurriculumCounts(
        ordinary=1,
        crowded=1,
        mirrored_crowded=1,
        reverse_edge_negative=1,
        slow_out_and_back=1,
        archive_failure_per_pattern=1,
    )
    calls = 0

    def fake_build_dataset(**_kwargs: object) -> DatasetBuild:
        nonlocal calls
        calls += 1
        return _empty_dataset_build()

    monkeypatch.setattr(train_module, "build_dataset", fake_build_dataset)
    built, built_receipt = _build_or_load_dataset(
        cache_path=cache_path,
        split="cache-unit",
        counts=counts,
        base_seed=123,
    )
    assert calls == 1
    assert built.worlds == 0
    assert built_receipt["loaded"] is False
    assert cache_path.is_file()

    loaded, loaded_receipt = _build_or_load_dataset(
        cache_path=cache_path,
        split="cache-unit",
        counts=counts,
        base_seed=123,
    )
    assert calls == 1
    assert loaded.worlds == 0
    assert loaded_receipt["loaded"] is True
    assert loaded_receipt["sha256"] == built_receipt["sha256"]

    changed_counts = CurriculumCounts(
        ordinary=2,
        crowded=1,
        mirrored_crowded=1,
        reverse_edge_negative=1,
        slow_out_and_back=1,
        archive_failure_per_pattern=1,
    )
    with pytest.raises(RuntimeError, match="dataset cache binding mismatch"):
        _build_or_load_dataset(
            cache_path=cache_path,
            split="cache-unit",
            counts=changed_counts,
            base_seed=123,
        )


def test_dataset_cache_binding_ignores_model_training_function_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    counts = CurriculumCounts().scaled(0.001)
    before = _dataset_cache_binding(
        split="cache-binding",
        counts=counts,
        base_seed=321,
        tracker_path=train_module.DEFAULT_TRACKER,
        camera_pitch_sensitivity=False,
    )

    monkeypatch.setattr(train_module, "train_model", lambda *args, **kwargs: None)
    after = _dataset_cache_binding(
        split="cache-binding",
        counts=counts,
        base_seed=321,
        tracker_path=train_module.DEFAULT_TRACKER,
        camera_pitch_sensitivity=False,
    )

    assert after == before


def test_dataset_cache_binding_tracks_start_decision_horizon() -> None:
    counts = CurriculumCounts().scaled(0.001)
    one_second = _dataset_cache_binding(
        split="cache-start-horizon",
        counts=counts,
        base_seed=321,
        tracker_path=train_module.DEFAULT_TRACKER,
        camera_pitch_sensitivity=False,
        start_observe_seconds=1.0,
    )
    one_and_half_seconds = _dataset_cache_binding(
        split="cache-start-horizon",
        counts=counts,
        base_seed=321,
        tracker_path=train_module.DEFAULT_TRACKER,
        camera_pitch_sensitivity=False,
        start_observe_seconds=1.5,
    )

    assert one_second["start_observe_seconds"] == 1.0
    assert one_and_half_seconds["start_observe_seconds"] == 1.5
    assert one_second != one_and_half_seconds


def test_automatic_dataset_cache_reuses_generated_observations(tmp_path, monkeypatch):
    monkeypatch.setattr(train_module, "_REPO_ROOT", tmp_path)
    monkeypatch.setattr(train_module, "_dataset_cache_binding", lambda **kwargs: {"synthetic": 1})
    monkeypatch.setattr(train_module, "build_dataset", lambda **kwargs: _empty_dataset_build())
    kwargs = dict(cache_path=None, split="train", counts=CurriculumCounts().scaled(.001), base_seed=1)
    _, first = _build_or_load_dataset(**kwargs)
    monkeypatch.setattr(train_module, "build_dataset", lambda **kwargs: pytest.fail("regenerated cached observations"))
    _, second = _build_or_load_dataset(**kwargs)
    assert not first["loaded"] and second["loaded"]
    assert first["path"] == second["path"]


def test_dataset_cache_serializes_concurrent_builders(tmp_path, monkeypatch):
    cache_path = tmp_path / "shared.pt"
    calls = 0
    calls_lock = threading.Lock()

    monkeypatch.setattr(train_module, "_dataset_cache_binding", lambda **kwargs: {"same": True})

    def fake_build_dataset(**_kwargs: object) -> DatasetBuild:
        nonlocal calls
        with calls_lock:
            calls += 1
        time.sleep(0.15)
        return _empty_dataset_build()

    monkeypatch.setattr(train_module, "build_dataset", fake_build_dataset)

    def build_once(_index: int) -> tuple[DatasetBuild, dict[str, object]]:
        return _build_or_load_dataset(
            cache_path=cache_path,
            split="concurrent-cache-unit",
            counts=CurriculumCounts().scaled(0.001),
            base_seed=11,
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(build_once, range(2)))

    assert calls == 1
    assert sorted(result[1]["loaded"] for result in results) == [False, True]
    assert cache_path.is_file()
    assert list(tmp_path.glob("shared.pt.*.tmp")) == []


def test_parallel_dataset_generation_matches_serial() -> None:
    counts = CurriculumCounts(
        ordinary=2,
        crowded=0,
        mirrored_crowded=0,
        reverse_edge_negative=0,
        slow_out_and_back=0,
        archive_failure_per_pattern=0,
        near_jamb_transfer=0,
        inside_edge_entry_transfer=0,
    )
    kwargs = dict(split="parallel-parity", counts=counts, base_seed=20260928)
    serial = train_module.build_dataset(**kwargs, dataset_workers=1)
    parallel = train_module.build_dataset(**kwargs, dataset_workers=2)

    assert serial.worlds == parallel.worlds
    assert serial.truth_event_rows == parallel.truth_event_rows
    assert serial.observable_event_keys == parallel.observable_event_keys
    assert serial.sequence_omitted_truth_events == parallel.sequence_omitted_truth_events
    assert serial.mixed_actor_tracks == parallel.mixed_actor_tracks
    assert serial.insufficient_observation_tracks == parallel.insufficient_observation_tracks
    assert len(serial.samples) == len(parallel.samples)
    assert len(serial.runtime_samples) == len(parallel.runtime_samples)
    for left, right in zip(serial.samples, parallel.samples, strict=True):
        assert left.sample_id == right.sample_id
        assert left.label == right.label
        assert torch.equal(left.features, right.features)
    for left, right in zip(serial.runtime_samples, parallel.runtime_samples, strict=True):
        assert left.sample_id == right.sample_id
        assert torch.equal(left.features, right.features)


def test_reconstructed_family_population_reuses_base_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    base = _empty_dataset_build()
    family = _empty_dataset_build()
    calls: list[dict[str, object]] = []

    def fake_build_or_load_dataset(**kwargs: object):
        calls.append(kwargs)
        is_family = bool(kwargs.get("family_specs"))
        return (family if is_family else base), {"loaded": not is_family}

    monkeypatch.setattr(train_module, "_build_or_load_dataset", fake_build_or_load_dataset)
    merged, receipt = _build_or_load_population(
        cache_path=None,
        split="train",
        counts=CurriculumCounts().scaled(0.001),
        base_seed=1,
        camera_pitch_sensitivity=False,
        family_specs=({"case_id": "edge", "synthetic_family": {"generator": {}}},),
        family_count=25,
        dataset_workers=7,
    )
    assert merged.worlds == 0
    assert len(calls) == 2
    assert calls[0].get("family_specs") is None
    assert calls[1]["counts"] == _zero_curriculum_counts()
    assert calls[0]["dataset_workers"] == 7
    assert calls[1]["dataset_workers"] == 7
    assert receipt["mode"] == "composed_base_plus_reconstruction_shards"
    assert receipt["family_shards"][0]["case_ids"] == ["edge"]


def test_reconstructed_family_population_reuses_cached_leading_bundle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = _empty_dataset_build()
    family = _empty_dataset_build()
    calls: list[dict[str, object]] = []

    def fake_build_or_load_dataset(**kwargs: object):
        calls.append(kwargs)
        return (family if kwargs.get("family_specs") else base), {"loaded": True}

    monkeypatch.setattr(train_module, "_build_or_load_dataset", fake_build_or_load_dataset)
    monkeypatch.setattr(train_module, "_largest_cached_family_prefix", lambda **_kwargs: 2)
    specs = tuple(
        {"case_id": case_id, "synthetic_family": {"generator": {}}}
        for case_id in ("old-a", "old-b", "new-c")
    )

    _merged, receipt = _build_or_load_population(
        cache_path=None,
        split="train",
        counts=CurriculumCounts().scaled(0.001),
        base_seed=1,
        camera_pitch_sensitivity=False,
        family_specs=specs,
        family_count=25,
        dataset_workers=3,
    )

    assert len(calls) == 3
    assert calls[1]["family_specs"] == specs[:2]
    assert calls[2]["family_specs"] == (specs[2],)
    assert receipt["family_shards"][0]["case_ids"] == ["old-a", "old-b"]
    assert receipt["family_shards"][1]["case_ids"] == ["new-c"]


def test_reconstructed_family_population_supports_per_family_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = _empty_dataset_build()
    family = _empty_dataset_build()
    calls: list[dict[str, object]] = []

    def fake_build_or_load_dataset(**kwargs: object):
        calls.append(kwargs)
        return (family if kwargs.get("family_specs") else base), {"loaded": True}

    monkeypatch.setattr(train_module, "_build_or_load_dataset", fake_build_or_load_dataset)
    specs = tuple(
        {"case_id": case_id, "synthetic_family": {"generator": {}}}
        for case_id in ("old-a", "new-b")
    )

    _merged, receipt = _build_or_load_population(
        cache_path=None,
        split="train",
        counts=CurriculumCounts().scaled(0.001),
        base_seed=1,
        camera_pitch_sensitivity=False,
        family_specs=specs,
        family_count=25,
        family_count_overrides={"new-b": 7},
        dataset_workers=3,
    )

    assert len(calls) == 3
    assert calls[1]["family_specs"] == (specs[0],)
    assert calls[1]["family_count"] == 25
    assert calls[2]["family_specs"] == (specs[1],)
    assert calls[2]["family_count"] == 7
    assert receipt["family_shards"][0]["family_count"] == 25
    assert receipt["family_shards"][1]["family_count"] == 7


def test_family_specs_accept_windows_utf8_bom(tmp_path: Path) -> None:
    spec = {"schema_version": 2, "mode": "passage-real-failure-reconstruction",
            "case_id": "edge-bom", "synthetic_family": {"status": "testing"}}
    path = tmp_path / "family.json"
    path.write_text(json.dumps(spec), encoding="utf-8-sig")
    assert load_family_specs([path]) == [spec]


def test_rejected_family_cannot_reuse_cached_population(tmp_path, monkeypatch):
    monkeypatch.setattr(train_module, "_dataset_cache_binding", lambda **kwargs: pytest.fail("cache considered before exclusion"))
    spec = {"schema_version": 2, "mode": "passage-real-failure-reconstruction",
            "case_id": "bad-geometry", "synthetic_family": {"status": "rejected"}}
    with pytest.raises(ValueError, match="rejected.*bad-geometry"):
        _build_or_load_dataset(cache_path=tmp_path / "existing.pt", split="train",
                               counts=_zero_curriculum_counts(), base_seed=7, family_specs=[spec])


def _row(
    frame_index: int,
    timestamp_ms: float,
    *,
    camera_role: str = "inside",
) -> dict[str, object]:
    return {
        "slot_id": "A" if camera_role == "inside" else "B",
        "camera_role": camera_role,
        "local_track_id": 7,
        "timestamp_ms": timestamp_ms,
        "frame_index": frame_index,
        "bbox": [500 + frame_index, 200, 700 + frame_index, 900],
        "frame_size": [1920, 1080],
        "detection_confidence": 0.9,
        "association": {"stage": "high", "cost": 0.1, "margin": 0.5, "reciprocal": True},
        "pose_keypoints": [[600.0 + frame_index, 400.0, 0.8] for _ in range(17)],
    }


def _label(frame_index: int, *, actor_ids: tuple[str, ...] = ("actor-7",)) -> dict[str, object]:
    return {
        "slot_id": "A",
        "camera_role": "inside",
        "local_track_id": 7,
        "frame_index": frame_index,
        "actor_id": actor_ids[0] if len(actor_ids) == 1 else None,
        "actor_ids": list(actor_ids),
    }


def _windows(
    rows: list[dict[str, object]],
    *,
    terminal: TrackBoundary,
    history_seconds: float = 1.0,
    start_observe_seconds: float = 0.5,
    min_sequence_steps: int = 3,
):
    return lifecycle_windows(
        RuntimeTape(observations=tuple(rows), boundaries=(terminal,)),  # type: ignore[arg-type]
        sample_hz=10.0,
        history_seconds=history_seconds,
        start_observe_seconds=start_observe_seconds,
        min_sequence_steps=min_sequence_steps,
    )


def test_boundary_event_maps_destination_start_and_source_end() -> None:
    events = [("entry", 1_000.0), ("exit", 5_000.0)]

    assert _boundary_event(
        events,
        camera_role="inside",
        boundary="start",
        boundary_timestamp_ms=1_200.0,
        decision_timestamp_ms=1_500.0,
        max_event_distance_ms=500.0,
    ) == ("entry", 1_000.0)
    assert _boundary_event(
        events,
        camera_role="outside",
        boundary="end",
        boundary_timestamp_ms=800.0,
        decision_timestamp_ms=800.0,
        max_event_distance_ms=500.0,
    ) == ("entry", 1_000.0)


def test_start_boundary_never_uses_future_crossing_truth() -> None:
    assert _boundary_event(
        [("entry", 1_000.0)],
        camera_role="inside",
        boundary="start",
        boundary_timestamp_ms=900.0,
        decision_timestamp_ms=950.0,
        max_event_distance_ms=500.0,
    ) is None


def test_runtime_tape_builds_start_and_actual_retirement_end() -> None:
    rows = [_row(index, index * 100.0) for index in range(80)]
    windows, counters = _windows(
        rows,
        terminal=TrackBoundary(
            slot_id="A",
            camera_role="inside",
            local_track_id=7,
            kind="retired",
            timestamp_ms=8_200.0,
            frame_index=82,
        ),
    )

    assert [window.boundary for window in windows] == ["start", "end"]
    assert all(window.features.shape[0] <= 12 for window in windows)
    assert windows[1].evidence_timestamp_ms == 7_900.0
    assert windows[1].decision_timestamp_ms == 8_200.0
    assert counters["censored_end"] == 0


def test_censored_clip_boundary_does_not_create_end_decision() -> None:
    rows = [_row(index, index * 100.0) for index in range(8)]
    windows, counters = _windows(
        rows,
        terminal=TrackBoundary(
            slot_id="A",
            camera_role="inside",
            local_track_id=7,
            kind="censored",
            timestamp_ms=700.0,
            frame_index=7,
        ),
    )

    assert [window.boundary for window in windows] == ["start"]
    assert counters["censored_end"] == 1


def test_lifecycle_direction_mapping_uses_camera_role_and_boundary_only() -> None:
    assert _predicted_direction(camera_role="inside", boundary="start") == "entry"
    assert _predicted_direction(camera_role="outside", boundary="start") == "exit"
    assert _predicted_direction(camera_role="inside", boundary="end") == "exit"
    assert _predicted_direction(camera_role="outside", boundary="end") == "entry"


def _sample(
    *,
    boundary: str,
    camera_role: str,
    timestamp_ms: float,
    label: int,
    event_ms: float | None,
    direction: str | None,
) -> TrackSample:
    return TrackSample(
        world_id="event-unit",
        sample_id=f"event-unit:{camera_role}:7:{boundary}",
        family="unit",
        camera_role=camera_role,
        local_track_id=7,
        actor_id="actor-7",
        boundary=boundary,
        label=label,
        evidence_timestamp_ms=timestamp_ms,
        window_start_ms=0.0,
        decision_timestamp_ms=timestamp_ms,
        decision_frame_index=1,
        crossing_event_ms=event_ms,
        crossing_direction=direction,
        features=torch.zeros((3, 80), dtype=torch.float32),
        context_features=torch.zeros((3, CONTEXT_STEP_DIM), dtype=torch.float32),
    )


def _loss_population(base_negative=6, base_positive=2, extra_negative=0, extra_positive=0):
    template = _sample(boundary="end", camera_role="inside", timestamp_ms=1000,
                       label=0, event_ms=None, direction=None)
    return [
        replace(template, label=label, family=family, sample_id=f"{family}:{label}:{index}")
        for family, negative, positive in (
            ("ordinary", base_negative, base_positive),
            ("reconstruction:case", extra_negative, extra_positive),
        )
        for label, count in ((0, negative), (1, positive))
        for index in range(count)
    ]


def test_training_supports_a_wider_shared_gru() -> None:
    model = train_module.train_model(
        _loss_population(), device=torch.device("cpu"), epochs=1, batch_size=8,
        learning_rate=0.002, seed=1, hidden_size=64,
    )
    assert model.hidden_size == 64
    assert all(torch.isfinite(value).all() for value in model.parameters())


def test_training_width_respects_the_residual_initializer() -> None:
    from smartcampus.passage.track_sequence import PassageTrackGRU

    initial = PassageTrackGRU(hidden_size=64)
    assert train_module._training_hidden_size(None) == 32
    assert train_module._training_hidden_size(None, initial) == 64
    assert train_module._training_hidden_size(64, initial) == 64
    with pytest.raises(ValueError, match="match the residual initializer"):
        train_module._training_hidden_size(32, initial)


@pytest.mark.parametrize("width", [0, -1, 1.5, True])
def test_training_rejects_invalid_width_before_generating_data(monkeypatch, width) -> None:
    monkeypatch.setattr(train_module, "_build_or_load_population", lambda **_: pytest.fail("generated invalid experiment"))
    with pytest.raises(ValueError, match="positive integer"):
        train_module.run_experiment(
            train_scale=0.01, evaluation_scale=0.01, epochs=1, batch_size=8,
            learning_rate=0.002, seed=1, device_name="cpu", camera_pitch_sensitivity=False,
            hidden_size=width,
        )


def test_training_scope_selects_only_inside_start_samples() -> None:
    samples = [
        _sample(
            boundary=boundary,
            camera_role=role,
            timestamp_ms=1000.0 + index,
            label=index % 2,
            event_ms=None,
            direction=None,
        )
        for index, (role, boundary) in enumerate(
            (("inside", "start"), ("inside", "end"), ("outside", "start"))
        )
    ]

    selected = _select_training_samples(samples, training_scope="inside_start")

    assert len(selected) == 1
    assert selected[0].camera_role == "inside"
    assert selected[0].boundary == "start"
    assert _select_training_samples(samples, training_scope="all") == samples
    with pytest.raises(ValueError, match="unsupported Passage training scope"):
        _select_training_samples(samples, training_scope="unknown")


def test_class_weighting_preserves_existing_modes():
    samples = _loss_population()
    assert _class_weight_values(samples, class_weighting="none") is None
    assert _class_weight_values(samples, class_weighting="inverse_frequency") == pytest.approx((2 / 3, 2))
    assert _class_weight_values(samples, class_weighting="base_prior") == pytest.approx((1, 1))


def test_training_pose_dropout_is_deterministic_and_label_independent() -> None:
    from smartcampus.passage.training.train import _training_pose_dropout_mask

    samples = _loss_population(base_negative=2, base_positive=2)
    mask = _training_pose_dropout_mask(samples, probability=0.5, seed=7, epoch=2)
    assert mask == _training_pose_dropout_mask(
        samples, probability=0.5, seed=7, epoch=2
    )
    relabelled = [replace(sample, label=1 - sample.label) for sample in samples]
    assert mask == _training_pose_dropout_mask(
        relabelled, probability=0.5, seed=7, epoch=2
    )
    assert _training_pose_dropout_mask(samples, probability=0.0, seed=7, epoch=2) is None
    with pytest.raises(ValueError, match=r"within \[0, 1\]"):
        _training_pose_dropout_mask(samples, probability=-0.1, seed=7, epoch=2)


def test_collate_pose_dropout_masks_only_pose_features() -> None:
    from smartcampus.passage.training.train import _collate_inputs

    samples = _loss_population(base_negative=2, base_positive=2)
    first_features = torch.arange(3 * 80, dtype=torch.float32).reshape(3, 80) / 100.0
    samples[0] = replace(samples[0], features=first_features)
    padded, _lengths, _context = _collate_inputs(
        samples,
        device=torch.device("cpu"),
        pose_dropout_mask=[True, True] + [False] * (len(samples) - 2),
    )
    pose_indices = [
        index
        for index, name in enumerate(train_module.TRACK_STEP_FEATURES)
        if name.startswith("pose_")
    ]
    non_pose_indices = [
        index
        for index, name in enumerate(train_module.TRACK_STEP_FEATURES)
        if not name.startswith("pose_")
    ]
    assert torch.count_nonzero(padded[0, :, pose_indices]) == 0
    assert torch.count_nonzero(padded[1, :, pose_indices]) == 0
    expected = samples[0].features[:, non_pose_indices]
    assert torch.equal(padded[0, : expected.shape[0], non_pose_indices], expected)


@pytest.mark.parametrize("negative,positive", [(0, 20), (30, 0), (10, 10), (300, 7)])
def test_base_prior_keeps_population_mass_ratio_and_mean_weight(negative, positive):
    samples = _loss_population(extra_negative=negative, extra_positive=positive)
    weights = _class_weight_values(samples, class_weighting="base_prior")
    mass = [sum(weights[s.label] for s in samples if s.label == label) for label in (0, 1)]
    assert mass[0] / mass[1] == pytest.approx(3)
    assert sum(mass) / len(samples) == pytest.approx(1)
    report = _class_weight_report(samples, class_weighting="base_prior")
    assert report["class_weights"] == list(weights)
    assert report["base_label_counts"] == {0: 6, 1: 2}
    assert report["family_label_counts"]["reconstruction:case"] == {0: negative, 1: positive}
    assert report["boundary_label_counts"]["end"] == {
        0: 6 + negative,
        1: 2 + positive,
    }
    assert report["family_boundary_label_counts"]["reconstruction:case"]["end"] == {
        0: negative,
        1: positive,
    }
    assert report["weighted_positive_fraction"] == pytest.approx(0.25)


def test_family_loss_weight_changes_objective_mass_without_changing_coverage_counts():
    samples = _loss_population(
        base_negative=6,
        base_positive=2,
        extra_negative=10,
        extra_positive=10,
    )

    report = _class_weight_report(
        samples,
        class_weighting="none",
        family_weight_overrides={"reconstruction:case": 0.25},
    )

    assert report["family_label_counts"]["reconstruction:case"] == {0: 10, 1: 10}
    assert report["family_loss_weight_overrides"] == {"reconstruction:case": 0.25}
    assert report["weighted_label_mass"] == pytest.approx([8.5, 4.5])
    assert report["weighted_positive_fraction"] == pytest.approx(4.5 / 13.0)


def test_loss_report_exposes_label_gaps_within_camera_endpoints():
    samples = [
        _sample(boundary="start", camera_role=role, timestamp_ms=1000,
                label=label, event_ms=None, direction=None)
        for role, label in (("inside", 0), ("outside", 1))
    ]
    report = _class_weight_report(samples, class_weighting="none")
    assert report["family_label_counts"]["unit"] == {0: 1, 1: 1}
    assert report["family_endpoint_label_counts"]["unit"] == {
        "inside:start": {0: 1, 1: 0}, "inside:end": {0: 0, 1: 0},
        "outside:start": {0: 0, 1: 1}, "outside:end": {0: 0, 1: 0},
    }


@pytest.mark.parametrize("negative,positive", [(0, 2), (6, 0), (0, 0)])
def test_base_prior_requires_two_classes_in_base_curriculum(negative, positive):
    samples = _loss_population(negative, positive, extra_negative=2, extra_positive=2)
    with pytest.raises(RuntimeError, match="base curriculum"):
        _class_weight_values(samples, class_weighting="base_prior")


@pytest.mark.parametrize("arguments", [
    ["--scale", "0"], ["--scale", "nan"], ["--scale", "-1"],
    ["--batch-size", "0"], ["--dataset-workers", "0"],
])
def test_checkpoint_evaluation_rejects_empty_or_invalid_requests(arguments):
    from smartcampus.passage.training.synthetic_evaluation import main

    with pytest.raises(SystemExit) as error:
        main(["--model", "never-loaded.pt", *arguments])
    assert error.value.code == 2


def test_checkpoint_evaluation_requires_baseline_for_strict_regression_gate():
    from smartcampus.passage.training.synthetic_evaluation import main

    with pytest.raises(SystemExit) as error:
        main(["--model", "never-loaded.pt", "--require-no-family-regression"])
    assert error.value.code == 2


def test_family_regression_comparison_is_strict_per_family():
    from smartcampus.passage.training.synthetic_evaluation import _family_regressions

    baseline = {
        "by_family": {
            "stable": {"tp": 10, "fp": 2, "fn": 1},
            "target": {"tp": 3, "fp": 4, "fn": 7},
        }
    }
    candidate = {
        "by_family": {
            "stable": {"tp": 10, "fp": 3, "fn": 1},
            "target": {"tp": 9, "fp": 4, "fn": 1},
        }
    }

    assert _family_regressions(baseline, candidate) == {
        "stable": {
            "baseline": {"tp": 10, "fp": 2, "fn": 1},
            "candidate": {"tp": 10, "fp": 3, "fn": 1},
        }
    }


def test_clean_negative_family_cannot_hide_its_first_false_event():
    from smartcampus.passage.training.synthetic_evaluation import _family_regressions

    sample = _sample(boundary="end", camera_role="inside", timestamp_ms=1_000.0,
                     label=0, event_ms=None, direction=None)
    clean = _event_metrics([(sample, 0)])
    failed = _event_metrics([(sample, 1)])
    assert clean["by_family"] == {"unit": {"tp": 0, "fp": 0, "fn": 0}}
    assert failed["false_event_evidence_by_boundary"] == {"inside:end": 1}
    assert failed["failures"][0]["evidence"][0]["sample_id"] == sample.sample_id
    # Older saved reports omitted the zero-error family entirely.
    assert _family_regressions({"by_family": {}}, failed) == {
        "unit": {"baseline": {"tp": 0, "fp": 0, "fn": 0},
                 "candidate": {"tp": 0, "fp": 1, "fn": 0}}
    }


@pytest.mark.parametrize("new_seed", [None, 456])
def test_evaluation_replays_saved_recipe_without_reading_mutable_family_files(
    tmp_path, monkeypatch, capsys, new_seed,
):
    import smartcampus.passage.training.synthetic_evaluation as evaluator
    from dataclasses import asdict

    recipe_path = tmp_path / "original.json"
    family = {
        "schema_version": 2, "mode": "passage-real-failure-reconstruction", "case_id": "original",
        "synthetic_family": {"generator": {"fps": [15, 30]}},
    }
    counts = asdict(_zero_curriculum_counts())
    counts["ordinary"] = 3
    recipe_path.write_text(json.dumps({
        "mode": "passage-synthetic-checkpoint-evaluation",
        "dataset": {"data_origin": "synthetic_only", "split": "checkpoint-synthetic-eval",
                    "scale": 0.01, "counts": counts, "base_seed": 123, "family_count": 80,
                    "family_specs": [family], "start_observe_seconds": 1.0,
                    "cache": {"sha256": "old-observations"}},
    }), encoding="utf-8")
    received = {}

    def build(**kwargs):
        received.update(kwargs)
        return _empty_dataset_build(), {"sha256": "old-observations" if new_seed is None else "new-observations"}

    monkeypatch.setattr(evaluator, "_build_or_load_dataset", build)
    monkeypatch.setattr(evaluator, "_load_checkpoint", lambda _: (torch.nn.Identity(), {}))
    monkeypatch.setattr(evaluator, "_sample_metrics", lambda *a, **k: ({}, []))
    monkeypatch.setattr(evaluator, "_predict_runtime", lambda *a, **k: [])
    monkeypatch.setattr(evaluator, "_negative_probability_diagnostics", lambda *a, **k: {})
    monkeypatch.setattr(evaluator, "_sha256_file", lambda _: "test-sha")
    args = ["--model", "candidate.pt", "--dataset-from-report", str(recipe_path), "--device", "cpu"]
    if new_seed is not None:
        args.extend(["--base-seed", str(new_seed)])
    evaluator.main(args)
    report = json.loads(capsys.readouterr().out)
    assert received["base_seed"] == (123 if new_seed is None else new_seed)
    assert received["family_specs"] == [family]
    assert received["family_count"] == 80
    assert asdict(received["counts"]) == counts
    assert report["dataset"]["recipe_source"]["same_cached_observations"] == (new_seed is None)
    assert report["evaluation"]["labelled_window_oracle_event"]["confusion"] == {
        "tp": 0, "fp": 0, "fn": 0,
    }


@pytest.mark.parametrize("override", [
    ["--scale", "0.1"], ["--family-spec", "changed.json"],
    ["--family-count", "100"], ["--start-observe-seconds", "2"],
])
def test_saved_recipe_rejects_silent_population_changes(override):
    from smartcampus.passage.training.synthetic_evaluation import main

    with pytest.raises(SystemExit) as error:
        main(["--model", "never-loaded.pt", "--dataset-from-report", "old.json", *override])
    assert error.value.code == 2


@pytest.mark.parametrize("change", ["real_origin", "training_split", "rejected_family"])
def test_saved_recipe_preserves_synthetic_evaluation_exclusions(tmp_path, change):
    from smartcampus.passage.training.synthetic_evaluation import _load_dataset_recipe

    recipe = {"data_origin": "synthetic_only", "split": "checkpoint-synthetic-eval",
              "family_specs": [], "base_seed": 1, "family_count": 0}
    if change == "real_origin":
        recipe["data_origin"] = "installed"
    elif change == "training_split":
        recipe["split"] = "track-sequence-train"
    else:
        recipe["family_specs"] = [{"schema_version": 2, "case_id": "rejected",
            "mode": "passage-real-failure-reconstruction", "synthetic_family": {"status": "rejected"}}]
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps({"mode": "passage-synthetic-checkpoint-evaluation", "dataset": recipe}))
    with pytest.raises(ValueError):
        _load_dataset_recipe(path)


@pytest.mark.parametrize("provenance", [None, {}, {"data_origin": "installed"}])
def test_context_training_rejects_unverified_initial_weights_before_generating_data(monkeypatch, provenance):
    import smartcampus.passage.training.installed_evaluation as installed
    from smartcampus.passage.track_sequence import PassageTrackGRU

    monkeypatch.setattr(installed, "_load_checkpoint", lambda _: (
        PassageTrackGRU(), {"training_provenance": provenance},
    ))
    monkeypatch.setattr(train_module, "_build_or_load_population", lambda **_: pytest.fail("generated before provenance check"))
    with pytest.raises(ValueError, match="synthetic_only training provenance"):
        train_module.run_experiment(
            train_scale=0.01, evaluation_scale=0.01, epochs=1, batch_size=8,
            learning_rate=0.002, seed=1, device_name="cpu", camera_pitch_sensitivity=False,
            context_mode="both", context_architecture="residual", context_init_model=Path("legacy.pt"),
        )


def test_context_initializer_preserves_verified_synthetic_provenance(monkeypatch):
    import smartcampus.passage.training.installed_evaluation as installed
    from smartcampus.passage.track_sequence import PassageTrackGRU

    model = PassageTrackGRU()
    metadata = {"training_provenance": {"data_origin": "synthetic_only", "seed": 123}}
    monkeypatch.setattr(installed, "_load_checkpoint", lambda _: (model, metadata))
    monkeypatch.setattr(train_module, "_sha256_file", lambda _: "checkpoint-sha")
    loaded, receipt = train_module._load_synthetic_local_initializer(Path("synthetic.pt"))
    assert loaded is model
    assert receipt["metadata"] == metadata
    assert receipt["sha256"] == "checkpoint-sha"


def test_seeded_batches_are_invariant_to_input_order() -> None:
    samples = [
        _sample(
            boundary="start",
            camera_role="inside",
            timestamp_ms=float(index * 100),
            label=index % 2,
            event_ms=None,
            direction=None,
        )
        for index in range(6)
    ]
    for index, sample in enumerate(samples):
        sample.sample_id = f"order-unit-{index}"

    left = [
        sample.sample_id
        for batch in _batches(samples, batch_size=2, shuffle_seed=123)
        for sample in batch
    ]
    right = [
        sample.sample_id
        for batch in _batches(list(reversed(samples)), batch_size=2, shuffle_seed=123)
        for sample in batch
    ]
    assert left == right


def test_seeded_batches_preserve_existing_order_when_samples_are_added() -> None:
    base = [
        _sample(
            boundary="start",
            camera_role="inside",
            timestamp_ms=float(index * 100),
            label=index % 2,
            event_ms=None,
            direction=None,
        )
        for index in range(20)
    ]
    for index, sample in enumerate(base):
        sample.sample_id = f"stable-base-{index:02d}"
    added = [
        _sample(
            boundary="start",
            camera_role="inside",
            timestamp_ms=5_000.0 + index * 100.0,
            label=index % 2,
            event_ms=None,
            direction=None,
        )
        for index in range(5)
    ]
    for index, sample in enumerate(added):
        sample.sample_id = f"new-family-{index:02d}"

    base_order = [
        sample.sample_id
        for batch in _batches(base, batch_size=4, shuffle_seed=456)
        for sample in batch
    ]
    augmented_order = [
        sample.sample_id
        for batch in _batches(base + added, batch_size=4, shuffle_seed=456)
        for sample in batch
        if sample.sample_id.startswith("stable-base-")
    ]

    assert augmented_order == base_order


def test_event_metrics_settle_complementary_boundaries_without_actor_truth() -> None:
    rows = [
        (
            _sample(
                boundary="end",
                camera_role="outside",
                timestamp_ms=900.0,
                label=1,
                event_ms=1_000.0,
                direction="entry",
            ),
            1,
        ),
        (
            _sample(
                boundary="start",
                camera_role="inside",
                timestamp_ms=1_200.0,
                label=1,
                event_ms=1_000.0,
                direction="entry",
            ),
            1,
        ),
    ]

    metrics = _event_metrics(rows)

    assert metrics["confusion"] == {"tp": 1, "fp": 0, "fn": 0}
    assert metrics["boundary_positive_predictions"] == 2
    assert metrics["settlement_counts"] == {"paired": 1}
    assert metrics["latency_ms"]["early_predictions"] == 0
    assert metrics["latency_ms"]["min"] == 200.0


def test_offline_settlement_is_invariant_to_unrelated_synthetic_worlds() -> None:
    world_a = [
        BoundaryPrediction("world-a", "a-source-1", "inside", 2, "end", 950.0, 950.0),
        BoundaryPrediction("world-a", "a-source-2", "inside", 4, "end", 1_000.0, 1_000.0),
        BoundaryPrediction("world-a", "a-dest", "outside", 5, "start", 1_050.0, 1_050.0),
    ]
    mixed = [
        BoundaryPrediction("world-b", "b-source", "outside", 1, "end", 900.0, 900.0),
        *world_a,
        BoundaryPrediction("world-b", "b-dest", "inside", 3, "start", 1_100.0, 1_100.0),
        BoundaryPrediction("world-c", "c-single", "inside", 6, "start", 4_000.0, 4_000.0),
    ]

    expected = settle_boundary_predictions(world_a, settle_ms=500.0)
    actual = tuple(
        event
        for event in _settle_predictions_by_stream(mixed, settle_ms=500.0)
        if event.stream_id == "world-a"
    )

    assert actual == expected


def test_event_metrics_count_unlinked_positive_as_false_event_after_settlement() -> None:
    sample = _sample(
        boundary="start",
        camera_role="outside",
        timestamp_ms=500.0,
        label=0,
        event_ms=None,
        direction=None,
    )
    metrics = _event_metrics([(sample, 1)], settlement_ms=300.0)
    assert metrics["confusion"] == {"tp": 0, "fp": 1, "fn": 0}
    assert metrics["settlement_counts"] == {"single": 1}
    assert len(metrics["false_event_preview"]) == 1
    assert metrics["missed_truth_preview"] == []


def test_observable_recall_matches_observable_truth_independently() -> None:
    sample = _sample(
        boundary="start",
        camera_role="outside",
        timestamp_ms=1_000.0,
        label=1,
        event_ms=1_000.0,
        direction="exit",
    )
    unobservable = TruthEvent(
        world_id="event-unit",
        family="unit",
        actor_id="actor-a",
        direction="exit",
        timestamp_ms=1_000.0,
    )
    observable = TruthEvent(
        world_id="event-unit",
        family="unit",
        actor_id="actor-b",
        direction="exit",
        timestamp_ms=1_100.0,
    )

    metrics = _event_metrics(
        [(sample, 1)],
        truth_events=(unobservable, observable),
        observable_event_keys=frozenset({observable.key}),
        event_association_ms=500.0,
    )

    # Total scoring is still anonymous and credits the closer physical event.
    assert metrics["confusion"] == {"tp": 1, "fp": 0, "fn": 1}
    assert metrics["recall"] == 0.5
    # Observable recall answers the separate question: did an emitted event
    # cover the subset the representation could honestly observe?
    assert metrics["observable_truth_events"] == 1
    assert metrics["observable_recall"] == 1.0
    assert len(metrics["missed_truth_preview"]) == 1
    assert metrics["missed_truth_preview"][0]["crossing_event_ms"] == 1_100.0


def test_labelled_window_oracle_does_not_repair_ambiguous_runtime_inputs() -> None:
    end = _sample(
        boundary="end",
        camera_role="outside",
        timestamp_ms=900.0,
        label=1,
        event_ms=1_000.0,
        direction="entry",
    )
    start = _sample(
        boundary="start",
        camera_role="inside",
        timestamp_ms=1_200.0,
        label=1,
        event_ms=1_000.0,
        direction="entry",
    )
    ambiguous = RuntimeDecisionSample(
        world_id="event-unit",
        sample_id="event-unit:inside:99:start",
        family="unit",
        camera_role="inside",
        local_track_id=99,
        boundary="start",
        evidence_timestamp_ms=1_250.0,
        window_start_ms=250.0,
        decision_timestamp_ms=1_250.0,
        decision_frame_index=12,
        features=torch.zeros((3, 80), dtype=torch.float32),
        context_features=torch.zeros((3, CONTEXT_STEP_DIM), dtype=torch.float32),
    )
    truth = TruthEvent(
        world_id="event-unit",
        family="unit",
        actor_id="actor-7",
        direction="entry",
        timestamp_ms=1_000.0,
    )
    evaluation = DatasetBuild(
        samples=[end, start],
        runtime_samples=[end, start, ambiguous],
        worlds=1,
        mixed_actor_tracks=1,
        insufficient_observation_tracks=0,
        ambiguous_scorer_windows=1,
        redundant_event_endpoint_labels=0,
        conflicting_identical_boundaries=0,
        censored_track_ends=0,
        missing_terminal_boundaries=0,
        truth_events=1,
        observable_truth_events=1,
        sequence_omitted_truth_events=0,
        truth_event_rows=(truth,),
        observable_event_keys=frozenset({truth.key}),
        unobservable_truth_preview=[],
        sequence_omitted_truth_preview=[],
    )

    metrics = _labelled_window_oracle_event_metrics(evaluation)

    assert metrics["confusion"] == {"tp": 1, "fp": 0, "fn": 0}
    assert metrics["settlement_counts"] == {"paired": 1}
    assert metrics["labelled_windows"] == 2
    assert metrics["runtime_eligible_windows"] == 3
    assert metrics["ambiguous_runtime_windows_abstained"] == 1


def test_same_event_endpoint_fragments_exclude_hidden_ownership_from_loss() -> None:
    first = _sample(
        boundary="end",
        camera_role="outside",
        timestamp_ms=900.0,
        label=1,
        event_ms=1_000.0,
        direction="entry",
    )
    first.sample_id = "event-unit:outside:1:end"
    first.local_track_id = 1
    second = _sample(
        boundary="end",
        camera_role="outside",
        timestamp_ms=1_250.0,
        label=1,
        event_ms=1_000.0,
        direction="entry",
    )
    second.sample_id = "event-unit:outside:2:end"
    second.local_track_id = 2
    destination = _sample(
        boundary="start",
        camera_role="inside",
        timestamp_ms=1_100.0,
        label=1,
        event_ms=1_000.0,
        direction="entry",
    )
    destination.sample_id = "event-unit:inside:3:start"
    destination.local_track_id = 3

    redundant = _redundant_event_endpoint_indices([first, second, destination])

    assert redundant == {1}
    assert first.label == 1
    assert first.crossing_event_ms == 1_000.0
    # Hidden actor truth may exclude a redundant fragment from supervision, but
    # must not turn an otherwise valid crossing witness into a negative label.
    assert second.label == 1
    assert second.crossing_event_ms == 1_000.0
    assert second.crossing_direction == "entry"
    # Source and destination are distinct witnesses and both stay positive.
    assert destination.label == 1
    assert destination.crossing_event_ms == 1_000.0


def test_uncalibrated_pitch_sensitivity_is_opt_in_by_default() -> None:
    parameter = inspect.signature(samples_for_world).parameters["camera_pitch_sensitivity"]
    assert parameter.default is False


def test_sequence_defaults_are_bounded_lifecycle_baselines() -> None:
    assert DEFAULT_SAMPLE_HZ == 10.0
    assert DEFAULT_HISTORY_SECONDS == 5.0
    assert DEFAULT_START_OBSERVE_SECONDS == 1.0
    assert DEFAULT_MIN_SEQUENCE_STEPS == 2


def test_start_decision_requires_observation_horizon_to_elapse() -> None:
    rows = [_row(0, 0.0), _row(1, 1_000.0)]
    windows, counters = _windows(
        rows,
        terminal=TrackBoundary(
            slot_id="A",
            camera_role="inside",
            local_track_id=7,
            kind="censored",
            timestamp_ms=100.0,
            frame_index=1,
        ),
        history_seconds=5.0,
        start_observe_seconds=1.0,
        min_sequence_steps=2,
    )

    assert windows == ()
    assert counters["insufficient_start"] == 1


def test_two_observation_track_can_start_once_horizon_has_elapsed() -> None:
    rows = [_row(0, 0.0), _row(1, 100.0)]
    windows, _counters = _windows(
        rows,
        terminal=TrackBoundary(
            slot_id="A",
            camera_role="inside",
            local_track_id=7,
            kind="censored",
            timestamp_ms=100.0,
            frame_index=1,
        ),
        history_seconds=5.0,
        start_observe_seconds=0.1,
        min_sequence_steps=2,
    )

    assert len(windows) == 1
    assert windows[0].features.shape[0] == 2
    assert windows[0].decision_timestamp_ms == 100.0


def test_identical_start_end_evidence_is_disambiguated_by_causal_boundary_context() -> None:
    rows = [_row(0, 0.0), _row(1, 1_000.0)]
    windows, counters = _windows(
        rows,
        terminal=TrackBoundary(
            slot_id="A",
            camera_role="inside",
            local_track_id=7,
            kind="retired",
            timestamp_ms=1_700.0,
            frame_index=51,
        ),
        history_seconds=5.0,
        start_observe_seconds=1.0,
        min_sequence_steps=2,
    )
    build = _label_lifecycle_windows(
        windows,
        [_label(0), _label(1)],
        world_id="ambiguous-identical",
        family="unit",
        events_by_actor={"actor-7": [("entry", 100.0)]},
        event_association_ms=500.0,
        lifecycle_counters=counters,
    )

    assert len(build.samples) == 2
    assert {sample.boundary for sample in build.samples} == {"start", "end"}
    assert {sample.label for sample in build.samples} == {0, 1}
    assert torch.equal(build.samples[0].features, build.samples[1].features)
    assert build.conflicting_identical_boundaries == 0
    assert build.sequence_omitted_event_keys == set()
    assert build.observable_event_keys == {
        ("ambiguous-identical", "actor-7", "entry", 100.0)
    }


def test_merged_detector_truth_is_diagnostic_only_not_a_training_label() -> None:
    rows = [_row(0, 0.0), _row(1, 100.0)]
    windows, counters = _windows(
        rows,
        terminal=TrackBoundary(
            slot_id="A",
            camera_role="inside",
            local_track_id=7,
            kind="censored",
            timestamp_ms=100.0,
            frame_index=1,
        ),
        start_observe_seconds=0.1,
        min_sequence_steps=2,
    )
    build = _label_lifecycle_windows(
        windows,
        [_label(0, actor_ids=("actor-a", "actor-b")), _label(1, actor_ids=("actor-a", "actor-b"))],
        world_id="merged",
        family="unit",
        events_by_actor={},
        event_association_ms=500.0,
        lifecycle_counters=counters,
    )

    assert build.samples == []
    assert len(build.runtime_samples) == 1
    assert build.runtime_samples[0].sample_id.startswith("merged:")
    assert build.ambiguous_scorer_windows == 1
