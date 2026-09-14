from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from pipeline.validation.experiments.passage_research.candidate_transfer_eval import (
    _acceptance,
    _baseline_comparison,
    _checked_path,
    _coverage_acceptance,
    _diagnostic_coverage,
    _generated_appearance_cache_path,
    _load_appearance_caches,
    _world_camera_context,
)
from pipeline.validation.experiments.passage_research import candidate_transfer_eval


def test_transfer_cache_accepts_preregistered_three_frame_gallery(tmp_path: Path) -> None:
    path = tmp_path / "appearance.npz"
    np.savez_compressed(
        path,
        embeddings=np.zeros((4, 2, 3, 384), dtype=np.float32),
        person_ids=np.arange(4, dtype=np.int32),
    )

    embeddings, provenance = _load_appearance_caches([path])

    assert embeddings.shape == (4, 2, 3, 384)
    assert provenance[0]["shape"] == [4, 2, 3, 384]


def test_transfer_cache_rejects_mixed_gallery_rules(tmp_path: Path) -> None:
    three = tmp_path / "three.npz"
    five = tmp_path / "five.npz"
    np.savez_compressed(three, embeddings=np.zeros((2, 2, 3, 384), dtype=np.float32))
    np.savez_compressed(five, embeddings=np.zeros((2, 2, 5, 384), dtype=np.float32))

    with pytest.raises(RuntimeError, match="same frames-per-camera rule"):
        _load_appearance_caches([three, five])


def test_frozen_plan_hash_check_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "artifact.json"
    path.write_text("first", encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    path.write_text("changed", encoding="utf-8")

    with pytest.raises(RuntimeError, match="hash changed"):
        _checked_path({"path": str(path), "sha256": digest}, label="artifact")


def test_generated_appearance_cache_binds_frozen_inputs_to_output(tmp_path: Path) -> None:
    selection = tmp_path / "selection.json"
    builder = tmp_path / "builder.py"
    model = tmp_path / "model.onnx"
    cache = tmp_path / "appearance.npz"
    manifest_path = tmp_path / "appearance_manifest.json"
    selection.write_text("{}", encoding="utf-8")
    builder.write_text("# frozen builder\n", encoding="utf-8")
    model.write_bytes(b"model")
    np.savez_compressed(cache, embeddings=np.zeros((4, 2, 5, 384), dtype=np.float32))

    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path.write_text(
        json.dumps(
            {
                "builder": {"path": str(builder), "sha256": digest(builder)},
                "selection_plan_sha256": digest(selection),
                "model_sha256": digest(model),
                "npz_sha256": digest(cache),
                "identity_count": 4,
                "frames_per_camera": 5,
                "embedding_shape": [4, 2, 5, 384],
            }
        ),
        encoding="utf-8",
    )
    contract = {
        "selection_plan": {"path": str(selection), "sha256": digest(selection)},
        "builder": {"path": str(builder), "sha256": digest(builder)},
        "model": {"path": str(model), "sha256": digest(model)},
        "output_npz_path": str(cache),
        "output_manifest_path": str(manifest_path),
        "expected_identity_count": 4,
        "expected_frames_per_camera": 5,
        "expected_embedding_shape": [4, 2, 5, 384],
    }

    assert _generated_appearance_cache_path(contract, label="test cache") == cache
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["identity_count"] = 3
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="identity_count"):
        _generated_appearance_cache_path(contract, label="test cache")


def test_transfer_acceptance_is_predeclared_and_fail_closed() -> None:
    score = {
        "recall": 0.90,
        "precision": 1.0,
        "false_events": 0,
        "wrong_actor_pair_events": 0,
        "contaminated_endpoint_events": 0,
        "negative_worlds_with_false_event": 0,
        "false_event_wilson_upper95": 0.04,
    }
    criteria = {
        "minimum_recall": 0.80,
        "minimum_precision": 0.98,
        "maximum_wrong_actor_pair_events": 0,
        "maximum_contaminated_endpoint_events": 0,
        "maximum_false_event_wilson_upper95": 0.05,
    }

    assert _acceptance(score, criteria)["decision"] == "pass"
    score["recall"] = 0.79
    assert _acceptance(score, criteria)["decision"] == "fail"


def test_transfer_coverage_gate_requires_candidate_mechanism_to_be_exercised() -> None:
    criteria = {
        "minimum_source_lineage_appearance_rechecks": 1,
        "minimum_source_lineage_rechecks_allowed": 1,
    }
    coverage = {
        "stable_source_turnover_releases": 0,
        "worlds_with_stable_source_turnover_release": 0,
        "worlds_with_tracker_actor_contamination": 0,
        "source_lineage_appearance_rechecks": 2,
        "source_lineage_rechecks_allowed": 1,
        "source_lineage_rechecks_suppressed": 1,
    }

    assert _coverage_acceptance(coverage, criteria)["decision"] == "pass"
    coverage["source_lineage_rechecks_allowed"] = 0
    assert _coverage_acceptance(coverage, criteria)["decision"] == "fail"


def test_v34_coverage_counts_support_and_causal_contradictions() -> None:
    coverage = _diagnostic_coverage(
        [
            {
                "support_observations": [{"stable_track_id": 1}, {"stable_track_id": 1}],
                "source_contradictions": [{"track_id": 1}],
                "pair_diagnostics": [],
            },
            {
                "support_observations": [],
                "source_contradictions": [{"track_id": 2}],
                "pair_diagnostics": [],
            },
        ]
    )

    assert coverage["support_observations"] == 2
    assert coverage["worlds_with_support_observation"] == 1
    assert coverage["source_return_contradictions"] == 2
    assert coverage["worlds_with_source_return_contradiction"] == 2
    criteria = {
        "minimum_support_observations": 1,
        "minimum_worlds_with_support_observation": 1,
        "minimum_source_return_contradictions": 1,
        "minimum_worlds_with_source_return_contradiction": 1,
    }
    assert _coverage_acceptance(coverage, criteria)["decision"] == "pass"


def test_paired_baseline_gate_requires_real_gain_without_safety_regression() -> None:
    baseline = {
        "matched_events": 80,
        "recall": 0.90,
        "false_events": 0,
        "wrong_actor_pair_events": 0,
        "contaminated_endpoint_events": 0,
    }
    candidate = {
        "matched_events": 83,
        "recall": 0.94,
        "false_events": 0,
        "wrong_actor_pair_events": 0,
        "contaminated_endpoint_events": 0,
    }
    criteria = {
        "minimum_matched_event_gain": 1,
        "minimum_recall_gain": 0.01,
        "maximum_false_event_increase": 0,
        "maximum_wrong_actor_pair_event_increase": 0,
        "maximum_contaminated_endpoint_event_increase": 0,
    }

    result = _baseline_comparison(candidate, baseline, criteria)
    assert result["decision"] == "pass"
    assert result["deltas"]["matched_events"] == 3

    candidate["false_events"] = 1
    assert _baseline_comparison(candidate, baseline, criteria)["decision"] == "fail"


def test_camera_uncertainty_recalibrates_handoff_geometry_from_sampled_cameras(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    installed = {"inside": "installed-a", "outside": "installed-b"}
    sampled = {"inside": "sampled-a", "outside": "sampled-b"}
    calls: list[dict[str, str]] = []

    monkeypatch.setattr(
        candidate_transfer_eval,
        "sensitivity_research_cameras",
        lambda _seed: sampled,
    )

    def fake_calibration(cameras: dict[str, str], _scene: object) -> dict[str, object]:
        calls.append(cameras)
        return {"calibrated_from": cameras}

    monkeypatch.setattr(candidate_transfer_eval, "geometry_calibration", fake_calibration)

    world_cameras, calibration = _world_camera_context(
        installed_cameras=installed,
        scene=object(),
        camera_uncertainty="sensitivity_v1",
        world_seed=123,
    )

    assert world_cameras is sampled
    assert calls == [sampled]
    assert calibration == {"calibrated_from": sampled}
