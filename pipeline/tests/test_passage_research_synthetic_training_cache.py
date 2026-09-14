from __future__ import annotations

import gzip
import json

import pytest
from pathlib import Path

from pipeline.validation.experiments.passage_research.physical_harness import _tracker_args
from pipeline.validation.experiments.passage_research.synthetic_curriculum import (
    CurriculumCounts,
    build_curriculum,
)
from pipeline.validation.experiments.passage_research.synthetic_scene_event_model import load_cache
from pipeline.validation.experiments.passage_research.synthetic_training_cache import (
    DEFAULT_CACHE_ORDER_PROFILE,
    DEFAULT_CAMERA_GEOMETRY_PROFILE,
    DEFAULT_CAMERA_TIMING_PROFILE,
    DEFAULT_TEMPORAL_PHASE_PROFILE,
    DEFAULT_TRACKER,
    FORBIDDEN_RUNTIME_KEYS,
    RUNTIME_OBSERVATION_KEYS,
    _stress_profile,
    apply_temporal_phase,
    assert_runtime_feature_boundary,
    camera_pair_source_skew_ms,
    cameras_for_world,
    iter_cache_records,
    order_curriculum_for_cache,
    write_training_cache,
)


def _tiny_counts() -> CurriculumCounts:
    return CurriculumCounts(
        ordinary=2,
        crowded=1,
        mirrored_crowded=1,
        reverse_edge_negative=1,
        slow_out_and_back=1,
        archive_failure_per_pattern=1,
    )


def _read_jsonl_gzip(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def test_runtime_cache_boundary_strips_all_synthetic_identity_and_truth() -> None:
    items = build_curriculum(split="cache-boundary-unit", counts=_tiny_counts(), base_seed=405)
    records = list(
        iter_cache_records(
            items,
            tracker_args=_tracker_args(DEFAULT_TRACKER),
            stress_profile=_stress_profile("calibrated_v2"),
        )
    )

    assert len(records) == len(items)
    assert any(labels["labels"]["events"] for _runtime, labels in records)
    assert any(not labels["labels"]["events"] for _runtime, labels in records)
    for runtime, labels in records:
        assert_runtime_feature_boundary(runtime)
        runtime_text = json.dumps(runtime, sort_keys=True)
        for forbidden in FORBIDDEN_RUNTIME_KEYS:
            assert f'"{forbidden}"' not in runtime_text
        source_timestamps = runtime["runtime"]["camera_source_timestamps_ms"]
        assert set(source_timestamps) == {"inside", "outside"}
        for role in ("inside", "outside"):
            assert len(source_timestamps[role]) == runtime["runtime"]["frame_count"]
            assert all(isinstance(value, float) for value in source_timestamps[role])
        observations = runtime["runtime"]["observations"]
        observation_keys = {
            (
                observation["camera_role"],
                observation["local_track_id"],
                observation["frame_index"],
            )
            for observation in observations
        }
        for observation in observations:
            assert frozenset(observation) == RUNTIME_OBSERVATION_KEYS
            assert 0.0 <= observation["detection_confidence"] <= 1.0
        for track_label in labels["labels"]["track_observations"]:
            assert set(track_label) == {
                "slot_id",
                "camera_role",
                "local_track_id",
                "timestamp_ms",
                "frame_index",
                "actor_id",
            }
            assert (
                track_label["camera_role"],
                track_label["local_track_id"],
                track_label["frame_index"],
            ) in observation_keys
            assert track_label["actor_id"]
        for event in labels["labels"]["events"]:
            assert set(event) == {
                "actor_id",
                "occurrence",
                "direction",
                "transfer",
                "timestamp_ms",
            }
            assert event["direction"] in {"entry", "exit"}
            assert event["transfer"] == {
                "entry": "B_to_A",
                "exit": "A_to_B",
            }[event["direction"]]


def test_installed_timing_profile_is_deterministic_unbiased_and_not_synchronized() -> None:
    first = camera_pair_source_skew_ms(
        world_seed=12345,
        frame_count=600,
        fps=30.0,
    )
    second = camera_pair_source_skew_ms(
        world_seed=12345,
        frame_count=600,
        fps=30.0,
    )

    assert first == second
    assert any(value > 0.0 for value in first)
    assert any(value < 0.0 for value in first)
    assert max(abs(value) for value in first) <= 45.0
    assert first != [0.0] * len(first)


def test_camera_geometry_profile_is_seeded_per_world_and_keeps_fixed_slots() -> None:
    first = cameras_for_world(world_seed=501)
    repeated = cameras_for_world(world_seed=501)
    other = cameras_for_world(world_seed=502)

    assert first == repeated
    assert {camera.slot_id for camera in first.values()} == {"A", "B"}
    assert first["inside"].slot_id == "A"
    assert first["outside"].slot_id == "B"
    assert first != other


def test_temporal_phase_is_deterministic_and_preserves_relative_actor_timing() -> None:
    items = build_curriculum(split="phase-unit", counts=_tiny_counts(), base_seed=512)
    starts: list[float] = []
    for item in items:
        shifted = apply_temporal_phase(item)
        repeated = apply_temporal_phase(item)
        assert shifted == repeated
        original_world = item.world
        shifted_world = shifted.world
        original_actors = (original_world.actor,) if hasattr(original_world, "actor") else original_world.actors
        shifted_actors = (shifted_world.actor,) if hasattr(shifted_world, "actor") else shifted_world.actors
        original_first = min(float(actor.start_ms) for actor in original_actors)
        shifted_first = min(float(actor.start_ms) for actor in shifted_actors)
        starts.append(shifted_first)
        assert 100.0 <= shifted_first <= 1800.0
        offsets = [float(actor.start_ms) - original_first for actor in original_actors]
        shifted_offsets = [float(actor.start_ms) - shifted_first for actor in shifted_actors]
        assert shifted_offsets == pytest.approx(offsets)
        for before, after in zip(original_actors, shifted_actors):
            assert float(after.end_ms) - float(after.start_ms) == pytest.approx(float(before.end_ms) - float(before.start_ms))
    assert len({round(value, 6) for value in starts}) > 1


def test_cache_order_is_sample_id_hash_order_not_family_blocks() -> None:
    items = build_curriculum(split="order-unit", counts=_tiny_counts(), base_seed=513)
    ordered = order_curriculum_for_cache(items)
    expected = sorted(
        items,
        key=lambda item: __import__("hashlib").sha256(str(item.world.world_id).encode("utf-8")).digest(),
    )
    assert list(ordered) == expected
    assert [item.world.world_id for item in ordered] != [item.world.world_id for item in items]


def test_training_cache_writes_runtime_and_labels_as_separate_deterministic_files(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    kwargs = {
        "split": "cache-write-unit",
        "counts": _tiny_counts(),
        "base_seed": 406,
        "tracker_path": DEFAULT_TRACKER,
        "stress_profile_name": "calibrated_v2",
    }
    first_manifest = write_training_cache(output_dir=first, workers=1, **kwargs)
    second_manifest = write_training_cache(output_dir=second, workers=2, **kwargs)

    assert first_manifest["files"]["runtime"]["content_sha256"] == second_manifest["files"]["runtime"]["content_sha256"]
    assert first_manifest["files"]["labels"]["content_sha256"] == second_manifest["files"]["labels"]["content_sha256"]
    assert (first / "runtime.jsonl.gz").read_bytes() == (second / "runtime.jsonl.gz").read_bytes()
    assert (first / "labels.jsonl.gz").read_bytes() == (second / "labels.jsonl.gz").read_bytes()

    runtime_records = _read_jsonl_gzip(first / "runtime.jsonl.gz")
    label_records = _read_jsonl_gzip(first / "labels.jsonl.gz")
    assert [row["sample_id"] for row in runtime_records] == [
        row["sample_id"] for row in label_records
    ]
    assert first_manifest["worlds"] == len(runtime_records)
    assert first_manifest["runtime_boundary"]["appearance_embeddings"] is False
    assert first_manifest["runtime_boundary"]["synthetic_ids_or_truth"] is False
    assert first_manifest["camera_timing"]["name"] == DEFAULT_CAMERA_TIMING_PROFILE
    assert first_manifest["camera_geometry"]["name"] == DEFAULT_CAMERA_GEOMETRY_PROFILE
    assert first_manifest["temporal_phase"]["name"] == DEFAULT_TEMPORAL_PHASE_PROFILE
    assert first_manifest["cache_order"]["name"] == DEFAULT_CACHE_ORDER_PROFILE
    assert first_manifest["runtime_boundary"]["camera_source_timestamps_per_frame"] is True
    assert first_manifest["label_boundary"]["track_observation_actor_labels"] is True
    assert first_manifest["label_boundary"]["synthetic_actor_ids_are_labels_only"] is True
    assert first_manifest["learned_event_contract"]["product_mapping"] == {
        "A_to_B": "exit",
        "B_to_A": "entry",
    }

    loaded = load_cache(first)
    assert loaded.manifest["schema_version"] == 3
    assert len(loaded.runtime_records) == first_manifest["worlds"]
    assert len(loaded.label_records) == first_manifest["worlds"]
