from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from pipeline.validation.experiments.passage_research.synthetic_appearance_sidecar import (
    MeasuredAppearanceBank,
    _distinct_identity_assignment,
    _schedule_world,
    build_sidecar,
    load_appearance_sidecar,
    load_measured_appearance_bank,
)
from pipeline.validation.experiments.passage_research.synthetic_scene_event_model import CacheData


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _observation(
    *,
    role: str,
    track_id: int,
    frame_index: int,
    timestamp_ms: float,
    endpoint_relevant: bool = True,
) -> dict:
    if endpoint_relevant:
        bbox = [10, 10, 50, 100]
    else:
        bbox = [10, 10, 20, 20]
    return {
        "slot_id": "A" if role == "inside" else "B",
        "camera_role": role,
        "local_track_id": track_id,
        "timestamp_ms": timestamp_ms,
        "frame_index": frame_index,
        "bbox": bbox,
        "frame_size": [100, 100],
        "detection_confidence": 0.9,
        "association": {"stage": "high", "cost": 0.1, "margin": 0.2, "reciprocal": True},
    }


def _track_label(row: dict, actor_id: str) -> dict:
    return {
        "slot_id": row["slot_id"],
        "camera_role": row["camera_role"],
        "local_track_id": row["local_track_id"],
        "timestamp_ms": row["timestamp_ms"],
        "frame_index": row["frame_index"],
        "actor_id": actor_id,
    }


def _bank(tmp_path: Path) -> MeasuredAppearanceBank:
    # Three identities, two cameras, two measured frames, four dimensions.
    embeddings = np.asarray(
        [
            [[[1, 0, 0, 0], [0.9, 0.1, 0, 0]], [[1, 0, 0, 0], [0.8, 0.2, 0, 0]]],
            [[[0, 1, 0, 0], [0.1, 0.9, 0, 0]], [[0, 1, 0, 0], [0.2, 0.8, 0, 0]]],
            [[[0, 0, 1, 0], [0, 0.1, 0.9, 0]], [[0, 0, 1, 0], [0, 0.2, 0.8, 0]]],
        ],
        dtype=np.float32,
    )
    npz_path = tmp_path / "appearance.npz"
    np.savez_compressed(npz_path, embeddings=embeddings)
    manifest_path = tmp_path / "appearance.json"
    manifest_path.write_text(
        json.dumps(
            {
                "npz_sha256": _sha256(npz_path),
                "model_sha256": "personvit-model",
            }
        ),
        encoding="utf-8",
    )
    return load_measured_appearance_bank(npz_path, manifest_path)


def test_measured_bank_is_normalized_and_hash_checked(tmp_path: Path) -> None:
    bank = _bank(tmp_path)
    assert bank.embeddings.shape == (3, 2, 2, 4)
    np.testing.assert_allclose(np.linalg.norm(bank.embeddings, axis=-1), 1.0, atol=1e-6)
    assert bank.model_sha256 == "personvit-model"


def test_identity_assignment_is_deterministic_and_distinct() -> None:
    first = _distinct_identity_assignment("world-a", ["actor-b", "actor-a"], 8)
    second = _distinct_identity_assignment("world-a", ["actor-a", "actor-b"], 8)
    assert first == second
    assert set(first) == {"actor-a", "actor-b"}
    assert len(set(first.values())) == 2


def test_scheduler_bootstraps_then_uses_sparse_hot_cadence_and_actor_switch(tmp_path: Path) -> None:
    bank = _bank(tmp_path)
    observations = [
        _observation(role="outside", track_id=7, frame_index=index, timestamp_ms=float(timestamp))
        for index, timestamp in enumerate((0, 33, 66, 100, 133, 166, 200, 233, 266, 300))
    ]
    # The same raw tracker lineage switches physical actors before the final
    # due embedding. The sidecar must then expose the new measured appearance,
    # rather than silently treating the raw track ID as person identity.
    labels = [
        _track_label(row, "actor-a" if row["timestamp_ms"] < 200 else "actor-b")
        for row in observations
    ]
    runtime = {
        "sample_id": "world-switch",
        "runtime": {"observations": observations},
    }
    truth = {
        "sample_id": "world-switch",
        "labels": {"events": [], "track_observations": labels},
    }
    rows, stats = _schedule_world(runtime, truth, bank)
    selected_times = [row["timestamp_ms"] for row in rows]
    assert selected_times == [0.0, 100.0, 200.0, 300.0]
    assert stats["bootstrap"] == 1
    assert stats["hot"] == 3
    # Alternating measured frames may change within one actor, but a physical
    # actor switch must not reuse actor-a's exact appearance sequence.
    assert not np.allclose(rows[1]["embedding"], rows[2]["embedding"])


def test_scheduler_accepts_truthfully_empty_tracker_world(tmp_path: Path) -> None:
    bank = _bank(tmp_path)
    rows, stats = _schedule_world(
        {"sample_id": "empty-world", "runtime": {"observations": []}},
        {
            "sample_id": "empty-world",
            "labels": {"events": [], "track_observations": []},
        },
        bank,
    )
    assert rows == []
    assert stats["selected"] == 0
    assert stats["runtime_observations"] == 0


def test_sidecar_serializes_no_actor_or_market_identity_and_round_trips(tmp_path: Path) -> None:
    bank = _bank(tmp_path)
    outside = _observation(role="outside", track_id=1, frame_index=0, timestamp_ms=0.0)
    inside = _observation(role="inside", track_id=2, frame_index=1, timestamp_ms=100.0)
    labels = [_track_label(outside, "secret-actor-a"), _track_label(inside, "secret-actor-a")]
    cache = CacheData(
        manifest={
            "schema_version": 3,
            "split": "unit-sidecar",
            "files": {
                "runtime": {"content_sha256": "runtime-sha"},
                "labels": {"content_sha256": "labels-sha"},
            },
        },
        runtime_records=[
            {
                "sample_id": "world-1",
                "runtime": {"observations": [outside, inside]},
            }
        ],
        label_records=[
            {
                "sample_id": "world-1",
                "labels": {"events": [], "track_observations": labels},
            }
        ],
    )
    output_npz = tmp_path / "sidecar.npz"
    output_manifest = tmp_path / "sidecar.json"
    manifest = build_sidecar(
        cache,
        cache_dir=tmp_path / "cache",
        bank=bank,
        output_npz=output_npz,
        output_manifest=output_manifest,
    )
    serialized_manifest = output_manifest.read_text(encoding="utf-8")
    assert "secret-actor-a" not in serialized_manifest
    assert manifest["runtime_boundary"]["contains_actor_ids"] is False
    assert manifest["runtime_boundary"]["contains_market_person_ids"] is False
    with np.load(output_npz, allow_pickle=False) as payload:
        assert set(payload.files) == {
            "sample_ids",
            "offsets",
            "slot_codes",
            "local_track_ids",
            "frame_indices",
            "timestamps_ms",
            "embeddings",
        }
        for name in payload.files:
            assert "actor" not in name
            assert "person" not in name
    loaded = load_appearance_sidecar(output_npz, output_manifest)
    assert loaded.sample_ids == ("world-1",)
    assert loaded.sample_slice(0) == slice(0, 2)
    assert loaded.embeddings.shape == (2, 4)
