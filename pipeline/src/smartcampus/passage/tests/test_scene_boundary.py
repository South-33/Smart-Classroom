from __future__ import annotations

from pathlib import Path

import pytest
import torch

from smartcampus.passage.scene_boundary import (
    BOUNDARIES,
    CHECKPOINT_VERSION,
    DECISION_DELAY_MS,
    DUPLICATE_GUARD_MS,
    MAX_PEOPLE,
    PEAK_REFRACTORY_MS,
    PERSON_DIM,
    PRODUCTION_THRESHOLD,
    RESCUE_POLICY,
    SCENE_SAMPLE_HZ,
    SETTLEMENT_MS,
    TARGET_MODE,
    SceneBoundaryModel,
    load_scene_boundary_checkpoint,
)


def _scene_checkpoint(
    path: Path,
    *,
    threshold: float = PRODUCTION_THRESHOLD,
    rescue_policy: str = RESCUE_POLICY,
) -> Path:
    model = SceneBoundaryModel()
    torch.save(
        {
            "checkpoint_version": CHECKPOINT_VERSION,
            "rescue_policy": rescue_policy,
            "threshold": threshold,
            "architecture": {
                "camera_local": True,
                "anonymous_scene_boundary_pairing": True,
                "causal_prefix_invariant": True,
                "temporal_normalization": "per_timestep_layernorm",
                "person_dim": PERSON_DIM,
                "max_people": MAX_PEOPLE,
                "sample_hz": SCENE_SAMPLE_HZ,
                "decision_delay_ms": DECISION_DELAY_MS,
                "boundaries": BOUNDARIES,
                "peak_refractory_ms": PEAK_REFRACTORY_MS,
                "settlement_ms": SETTLEMENT_MS,
                "duplicate_guard_ms": DUPLICATE_GUARD_MS,
                "target_mode": TARGET_MODE,
                "accept_scene_settlements": ["paired"],
            },
            "state_dict": model.state_dict(),
        },
        path,
    )
    return path


def test_scene_boundary_checkpoint_binds_promoted_runtime_policy(tmp_path: Path) -> None:
    model, metadata, sha256 = load_scene_boundary_checkpoint(
        _scene_checkpoint(tmp_path / "scene.pt")
    )

    assert isinstance(model, SceneBoundaryModel)
    assert metadata["checkpoint_version"] == CHECKPOINT_VERSION
    assert metadata["rescue_policy"] == RESCUE_POLICY
    assert metadata["threshold"] == pytest.approx(PRODUCTION_THRESHOLD)
    assert metadata["architecture"]["target_mode"] == TARGET_MODE
    assert len(sha256) == 64


def test_scene_boundary_incremental_forward_matches_full_causal_sequence() -> None:
    torch.manual_seed(917)
    model = SceneBoundaryModel().eval()
    steps = 47
    people = torch.randn(1, steps, MAX_PEOPLE, PERSON_DIM)
    mask = torch.rand(1, steps, MAX_PEOPLE) > 0.35
    frame_meta = torch.randn(1, steps, 4)

    with torch.inference_mode():
        full = model(people, mask, frame_meta)[0]
        state = model.new_step_state()
        incremental = torch.stack(
            [
                model.forward_step(people[0, index], mask[0, index], frame_meta[0, index], state)
                for index in range(steps)
            ]
        )

    torch.testing.assert_close(incremental, full, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    ("threshold", "rescue_policy", "message"),
    (
        (0.92, RESCUE_POLICY, "threshold"),
        (PRODUCTION_THRESHOLD, "all", "rescue_policy"),
    ),
)
def test_scene_boundary_checkpoint_rejects_unqualified_policy(
    tmp_path: Path,
    threshold: float,
    rescue_policy: str,
    message: str,
) -> None:
    path = _scene_checkpoint(
        tmp_path / "scene.pt",
        threshold=threshold,
        rescue_policy=rescue_policy,
    )

    with pytest.raises(ValueError, match=message):
        load_scene_boundary_checkpoint(path)
