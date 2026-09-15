from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from smartcampus.passage.features import SCENE_FEATURE_SCHEMA_VERSION, SceneFeatureConfig, SceneFeatureSample
from smartcampus.passage.model import (
    ARCHITECTURE,
    PassageModelRuntime,
    PassageNetGRU,
    decode_passage_events,
    load_passage_model,
)


def _metadata(config: SceneFeatureConfig, hidden_size: int, transition: np.ndarray) -> dict[str, object]:
    feature_names_sha256 = hashlib.sha256(
        "\n".join(config.feature_names).encode("utf-8")
    ).hexdigest()
    return {
        "schema_version": 2,
        "architecture": ARCHITECTURE,
        "input_size": config.feature_count,
        "hidden_size": hidden_size,
        "feature_config": {
            "sample_hz": 15.0,
            "history_ms": 4000.0,
            "decision_delay_ms": 1000.0,
            "grid_rows": config.grid_rows,
            "grid_cols": config.grid_cols,
            "count_scale": config.count_scale,
            "velocity_scale_per_second": config.velocity_scale_per_second,
            "scale_change_scale_per_second": config.scale_change_scale_per_second,
            "track_age_scale_ms": config.track_age_scale_ms,
            "missing_age_scale_ms": config.missing_age_scale_ms,
            "source_age_scale_ms": config.source_age_scale_ms,
            "include_track_memory": config.include_track_memory,
            "adjacent_negative_radius": 2,
            "regular_negative_anchors": 4,
        },
        "feature_schema": {
            "version": SCENE_FEATURE_SCHEMA_VERSION,
            "feature_count": config.feature_count,
            "feature_names_sha256": feature_names_sha256,
        },
        "state_transition_model": {"matrix": transition.tolist()},
    }


def test_incremental_runtime_matches_full_causal_decode(tmp_path: Path) -> None:
    torch.manual_seed(17)
    config = SceneFeatureConfig(grid_rows=1, grid_cols=1)
    hidden_size = 7
    transition = np.asarray(
        [
            [0.82, 0.09, 0.09, 0.0, 0.0],
            [0.0, 0.85, 0.0, 0.075, 0.075],
            [0.0, 0.0, 0.85, 0.075, 0.075],
            [0.0, 0.075, 0.075, 0.85, 0.0],
            [0.0, 0.075, 0.075, 0.0, 0.85],
        ],
        dtype=np.float64,
    )
    model = PassageNetGRU(input_size=config.feature_count, hidden_size=hidden_size).eval()
    model_path = tmp_path / "passage.pt"
    torch.save(model.state_dict(), model_path)
    Path(f"{model_path}.json").write_text(
        json.dumps(_metadata(config, hidden_size, transition)),
        encoding="utf-8",
    )
    loaded = load_passage_model(model_path)

    features = torch.randn(13, config.feature_count)
    timestamps = np.arange(13, dtype=np.float64) * (1000.0 / 15.0)
    with torch.inference_mode():
        logits = loaded.model(features.unsqueeze(0))[0]
    batch_events = decode_passage_events(
        logits,
        timestamps,
        decision_delay_ms=loaded.config.decision_delay_ms,
        transition_matrix=loaded.transition_matrix,
    )

    runtime = PassageModelRuntime(loaded)
    incremental_events = []
    for timestamp_ms, row in zip(timestamps, features, strict=True):
        event = runtime.observe(
            SceneFeatureSample(
                timestamp_ms=float(timestamp_ms),
                values=tuple(float(value) for value in row.tolist()),
            )
        )
        if event is not None:
            incremental_events.append(
                {
                    "transfer": event.transfer,
                    "direction": event.direction,
                    "timestamp_ms": event.timestamp_ms,
                }
            )

    assert incremental_events == batch_events


def test_loader_rejects_feature_schema_drift(tmp_path: Path) -> None:
    config = SceneFeatureConfig(grid_rows=1, grid_cols=1)
    model = PassageNetGRU(input_size=config.feature_count, hidden_size=3)
    model_path = tmp_path / "passage.pt"
    torch.save(model.state_dict(), model_path)
    transition = np.eye(5, dtype=np.float64)
    metadata = _metadata(config, 3, transition)
    metadata["feature_schema"]["feature_names_sha256"] = "wrong"  # type: ignore[index]
    Path(f"{model_path}.json").write_text(json.dumps(metadata), encoding="utf-8")

    try:
        load_passage_model(model_path)
    except RuntimeError as exc:
        assert "feature schema" in str(exc)
    else:
        raise AssertionError("feature schema drift must fail closed")


def test_decoder_preserves_same_direction_parity_toggles() -> None:
    logits = torch.full((4, 5), -20.0)
    logits[0, 0] = 20.0
    logits[1, 1] = 20.0
    logits[2, 1] = 20.0
    logits[3, 3] = 20.0

    events = decode_passage_events(
        logits,
        [0.0, 100.0, 200.0, 300.0],
        decision_delay_ms=0.0,
    )

    assert events == [
        {"transfer": "B_to_A", "direction": "entry", "timestamp_ms": 100.0},
        {"transfer": "B_to_A", "direction": "entry", "timestamp_ms": 300.0},
    ]


def test_loader_accepts_visible_only_feature_contract(tmp_path: Path) -> None:
    config = SceneFeatureConfig(grid_rows=1, grid_cols=1, include_track_memory=False)
    model = PassageNetGRU(input_size=config.feature_count, hidden_size=4)
    model_path = tmp_path / "visible-only.pt"
    torch.save(model.state_dict(), model_path)
    transition = np.eye(5, dtype=np.float64)
    Path(f"{model_path}.json").write_text(
        json.dumps(_metadata(config, 4, transition)),
        encoding="utf-8",
    )

    loaded = load_passage_model(model_path)
    assert loaded.config.feature_count == 32
    assert loaded.config.scene_features.include_track_memory is False
