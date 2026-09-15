from __future__ import annotations

import numpy as np
import torch

from smartcampus.passage.features import LIFECYCLE_FEATURES, SceneFeatureSample
from pipeline.validation.experiments.passage_research.synthetic_lifecycle_toggle_model import (
    EVENT_FEATURE_NAMES,
    LifecycleSetToggleGRU,
    lifecycle_event_tensor,
)


def _lifecycle_row(*, kind: str, role: str, velocity_x: float = 0.0) -> tuple[float, ...]:
    values = [0.0] * len(LIFECYCLE_FEATURES)
    values[LIFECYCLE_FEATURES.index(f"kind.{kind}")] = 1.0
    values[LIFECYCLE_FEATURES.index(f"role.{role}")] = 1.0
    values[LIFECYCLE_FEATURES.index("velocity_x")] = velocity_x
    # Deliberately fill excluded absolute geometry with distinctive values.
    values[LIFECYCLE_FEATURES.index("center_x")] = 0.91
    values[LIFECYCLE_FEATURES.index("center_y")] = 0.82
    values[LIFECYCLE_FEATURES.index("area")] = 0.73
    values[LIFECYCLE_FEATURES.index("box_height")] = 0.64
    values[LIFECYCLE_FEATURES.index("foot_y")] = 0.55
    return tuple(values)


def test_lifecycle_candidate_contract_excludes_absolute_geometry_and_bootstrap() -> None:
    assert EVENT_FEATURE_NAMES == (
        "kind.appeared",
        "kind.disappeared",
        "kind.reappeared",
        "role.inside",
        "role.outside",
        "velocity_x",
        "velocity_y",
        "scale_change",
        "track_age",
        "missing_age",
        "tracker_confidence",
        "association_reciprocal",
        "association_cost",
        "association_margin",
    )
    assert not {"center_x", "center_y", "area", "box_height", "foot_y"} & set(
        EVENT_FEATURE_NAMES
    )
    assert "kind.bootstrap" not in EVENT_FEATURE_NAMES


def test_lifecycle_event_tensor_drops_bootstrap_and_selects_only_frozen_features() -> None:
    sample = SceneFeatureSample(
        timestamp_ms=100.0,
        values=(0.0,),
        lifecycle_values=(
            _lifecycle_row(kind="bootstrap", role="inside", velocity_x=0.25),
            _lifecycle_row(kind="appeared", role="outside", velocity_x=-0.5),
        ),
        lifecycle_mask=(True, True),
    )

    events, mask, timestamps = lifecycle_event_tensor((sample,))

    assert timestamps.tolist() == [100.0]
    assert mask.tolist() == [[True]]
    assert events.shape == (1, 1, len(EVENT_FEATURE_NAMES))
    assert events[0, 0, EVENT_FEATURE_NAMES.index("kind.appeared")] == 1.0
    assert events[0, 0, EVENT_FEATURE_NAMES.index("role.outside")] == 1.0
    assert events[0, 0, EVENT_FEATURE_NAMES.index("velocity_x")] == -0.5


def test_lifecycle_model_is_permutation_invariant_within_one_tick() -> None:
    torch.manual_seed(7)
    model = LifecycleSetToggleGRU()
    model.eval()
    first = np.zeros((1, 1, 2, len(EVENT_FEATURE_NAMES)), dtype=np.float32)
    first[0, 0, 0, EVENT_FEATURE_NAMES.index("kind.appeared")] = 1.0
    first[0, 0, 0, EVENT_FEATURE_NAMES.index("role.inside")] = 1.0
    first[0, 0, 1, EVENT_FEATURE_NAMES.index("kind.disappeared")] = 1.0
    first[0, 0, 1, EVENT_FEATURE_NAMES.index("role.outside")] = 1.0
    mask = torch.tensor([[[True, True]]])

    with torch.no_grad():
        logits_a = model(torch.from_numpy(first), mask)
        logits_b = model(torch.from_numpy(first[:, :, ::-1].copy()), mask)

    assert torch.allclose(logits_a, logits_b, atol=1e-7, rtol=0.0)


def test_lifecycle_candidate_parameter_count_stays_tiny() -> None:
    model = LifecycleSetToggleGRU()
    assert sum(parameter.numel() for parameter in model.parameters()) == 5477
