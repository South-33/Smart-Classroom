from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

from smartcampus.passage.track_sequence import (
    DECISION_CONTEXT_DIM,
    DECISION_CONTEXT_FEATURES,
    PassageTrackGRU,
    TRACK_STEP_DIM,
    TRACK_STEP_FEATURES,
)


MODULE_PATH = Path(__file__).parents[1] / "validation" / "passage_runtime_parity.py"
SPEC = importlib.util.spec_from_file_location("passage_runtime_parity", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
PARITY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PARITY)


def _checkpoint(path: Path, *, crossing: bool = True) -> Path:
    model = PassageTrackGRU(hidden_size=32, decision_head="boundary_film_linear")
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.head.bias[1 if crossing else 0] = 4.0
    torch.save(
        {
            "schema_version": 2,
            "mode": "parity-test",
            "input_dim": TRACK_STEP_DIM,
            "decision_context_dim": DECISION_CONTEXT_DIM,
            "decision_context_features": list(DECISION_CONTEXT_FEATURES),
            "decision_head": "boundary_film_linear",
            "hidden_size": model.hidden_size,
            "classes": list(PassageTrackGRU.CLASS_NAMES),
            "features": list(TRACK_STEP_FEATURES),
            "state_dict": model.state_dict(),
        },
        path,
    )
    return path


def test_probe_exercises_full_runtime_without_prospective_media(tmp_path: Path) -> None:
    result = PARITY.run_probe(
        model_path=_checkpoint(tmp_path / "model.pt"),
        candidate_id="parity-test",
    )

    assert result["mode"] == "passage-runtime-parity-probe"
    assert result["scenario"]["prospective_media_used"] is False
    assert result["scenario"]["camera_pixels_used"] is False
    assert result["scenario"]["identity_features_used"] is False
    assert result["counts"]["decision_history_total"] >= 6
    assert result["counts"]["retirement_total"] == 4
    assert {row["boundary"] for row in result["decisions"]} == {"start", "end"}
    assert {row["camera_role"] for row in result["decisions"]} == {"inside", "outside"}


def test_identical_probes_compare_cleanly(tmp_path: Path) -> None:
    model = _checkpoint(tmp_path / "model.pt")
    left = PARITY.run_probe(model_path=model, candidate_id="same")
    right = PARITY.run_probe(model_path=model, candidate_id="same")

    comparison = PARITY.compare_probes(left, right)

    assert comparison["passed"] is True
    assert comparison["mismatch_count"] == 0


def test_comparison_allows_small_probability_drift_but_rejects_semantic_drift(
    tmp_path: Path,
) -> None:
    model = _checkpoint(tmp_path / "model.pt")
    left = PARITY.run_probe(model_path=model, candidate_id="same")
    right = PARITY.run_probe(model_path=model, candidate_id="same")
    right["decisions"][0]["crossing_probability"] += 1e-5

    tolerant = PARITY.compare_probes(left, right, probability_tolerance=2e-5)
    assert tolerant["passed"] is True

    right["decisions"][0]["prediction"] = 0
    strict = PARITY.compare_probes(left, right, probability_tolerance=2e-5)
    assert strict["passed"] is False
    assert any("prediction" in value for value in strict["mismatches"])


def test_comparison_rejects_different_model_hash(tmp_path: Path) -> None:
    left = PARITY.run_probe(
        model_path=_checkpoint(tmp_path / "left.pt", crossing=True),
        candidate_id="same",
    )
    right = PARITY.run_probe(
        model_path=_checkpoint(tmp_path / "right.pt", crossing=False),
        candidate_id="same",
    )

    comparison = PARITY.compare_probes(left, right)

    assert comparison["passed"] is False
    assert any("model.sha256" in value for value in comparison["mismatches"])
