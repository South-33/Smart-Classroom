"""Behavior and streaming-parity tests for physical-time causal temporal taps."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import torch

from pipeline.passage.scene_crossing import (
    CAMERA_META_DIM,
    CAMERA_ROLES,
    MAX_PEOPLE,
    PERSON_DIM,
    PHYSICAL_TIME_CHECKPOINT_VERSION,
    PHYSICAL_TIME_TEMPORAL_INDEXING,
    SAMPLE_PERIOD_MS,
    SceneCrossingDirectionalModel,
    SceneCrossingPhysicalTimeDirectionalModel,
    load_scene_crossing_checkpoint,
)


def _random_sequence(steps: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    people = torch.randn((1, steps, len(CAMERA_ROLES), MAX_PEOPLE, PERSON_DIM), generator=gen)
    mask = torch.rand((1, steps, len(CAMERA_ROLES), MAX_PEOPLE), generator=gen) > 0.65
    meta = torch.rand((1, steps, len(CAMERA_ROLES), CAMERA_META_DIM), generator=gen)
    return people, mask, meta


def test_physical_time_matches_v46_at_uniform_20hz() -> None:
    torch.manual_seed(7)
    base = SceneCrossingDirectionalModel().eval()
    timed = SceneCrossingPhysicalTimeDirectionalModel(base_period_ms=SAMPLE_PERIOD_MS).eval()
    timed.load_state_dict(base.state_dict())

    steps = 80
    people, mask, meta = _random_sequence(steps, seed=11)
    ts = torch.arange(steps, dtype=torch.float32).unsqueeze(0) * SAMPLE_PERIOD_MS
    with torch.inference_mode():
        out_base = base(people, mask, meta)
        out_timed = timed(people, mask, meta, timestamps_ms=ts)
    assert torch.allclose(out_base, out_timed, atol=1e-5, rtol=1e-5)


def test_physical_time_streaming_parity_across_cadences_and_jitter() -> None:
    torch.manual_seed(13)
    model = SceneCrossingPhysicalTimeDirectionalModel(base_period_ms=SAMPLE_PERIOD_MS).eval()
    for name, dt_seq in [
        ("8fps", [125.0] * 60),
        ("15fps", [1000.0 / 15.0] * 90),
        ("jittered", [66.7, 125.0, 50.0, 180.0, 66.7, 90.0] * 12),
    ]:
        steps = len(dt_seq)
        people, mask, meta = _random_sequence(steps, seed=21)
        ts_vals = [1000.0]
        for dt in dt_seq[:-1]:
            ts_vals.append(ts_vals[-1] + dt)
        ts = torch.tensor([ts_vals], dtype=torch.float32)

        with torch.inference_mode():
            batched = model(people, mask, meta, timestamps_ms=ts)[0]
            state = model.new_step_state()
            streamed = torch.stack([
                model.forward_step(
                    people[0, t], mask[0, t], meta[0, t], state, timestamp_ms=ts_vals[t]
                )
                for t in range(steps)
            ])
        diff = float((batched - streamed).abs().max().item())
        assert diff < 1e-5, f"{name} streaming/batch max diff={diff}"


def test_physical_time_is_strictly_causal() -> None:
    torch.manual_seed(19)
    model = SceneCrossingPhysicalTimeDirectionalModel(base_period_ms=SAMPLE_PERIOD_MS).eval()
    steps = 50
    people, mask, meta = _random_sequence(steps, seed=31)
    ts = torch.arange(steps, dtype=torch.float32).unsqueeze(0) * 125.0
    people_mod = people.clone()
    people_mod[:, 25:] += 5.0
    with torch.inference_mode():
        a = model(people, mask, meta, timestamps_ms=ts)
        b = model(people_mod, mask, meta, timestamps_ms=ts)
    assert torch.equal(a[:, :25], b[:, :25])


def test_physical_time_checkpoint_roundtrip(tmp_path: Path) -> None:
    _, base_meta, _ = load_scene_crossing_checkpoint(
        "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
    )
    model = SceneCrossingPhysicalTimeDirectionalModel(base_period_ms=SAMPLE_PERIOD_MS).eval()
    payload = deepcopy(base_meta)
    payload["checkpoint_version"] = PHYSICAL_TIME_CHECKPOINT_VERSION
    payload["architecture"]["temporal_indexing"] = PHYSICAL_TIME_TEMPORAL_INDEXING
    payload["architecture"]["temporal_base_period_ms"] = SAMPLE_PERIOD_MS
    payload["state_dict"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    ckpt = tmp_path / "pt_v60.pt"
    torch.save(payload, ckpt)

    loaded, meta, _ = load_scene_crossing_checkpoint(ckpt)
    assert isinstance(loaded, SceneCrossingPhysicalTimeDirectionalModel)
    assert meta["checkpoint_version"] == PHYSICAL_TIME_CHECKPOINT_VERSION
    assert loaded.base_period_ms == SAMPLE_PERIOD_MS
