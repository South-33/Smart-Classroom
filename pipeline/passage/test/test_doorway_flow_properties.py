from __future__ import annotations

import math
from unittest.mock import Mock

import pytest
import torch

from pipeline.passage import doorway_flow
from pipeline.passage.doorway_flow import (
    CausalTCNBlock, DoorwayFlowModel, DoorwayFlowRuntime, META_DIM, TOK_DIM,
)
from pipeline.runtime.types import PersonTrack


def test_causal_tcn_block_step_matches_offline_forward() -> None:
    torch.manual_seed(0)
    for dilation in (1, 2, 4):
        blk = CausalTCNBlock(channels=16, dilation=dilation)
        blk.eval()
        x = torch.randn(1, 16, 20)
        with torch.no_grad():
            y_full = blk(x)
            state = blk.new_step_state(x.device)
            ys = [blk.step(x[:, :, t], state) for t in range(x.shape[-1])]
            y_stream = torch.stack(ys, dim=-1)
        assert torch.allclose(y_full, y_stream, atol=1e-5)


def test_doorway_flow_model_streaming_matches_offline_forward() -> None:
    torch.manual_seed(1)
    model = DoorwayFlowModel(tok_hidden=8, pool_heads=2, tcn_channels=16, dilations=(1, 2), dropout=0.0)
    model.eval()
    steps = 15
    slots = 6
    in_toks = torch.randn(1, steps, slots, TOK_DIM)
    in_mask = torch.rand(1, steps, slots) > 0.4
    out_toks = torch.randn(1, steps, slots, TOK_DIM)
    out_mask = torch.rand(1, steps, slots) > 0.4
    meta = torch.randn(1, steps, META_DIM)

    with torch.no_grad():
        offline = model(in_toks, in_mask, out_toks, out_mask, meta)
        states = model.new_step_state(in_toks.device)
        streamed = []
        for t in range(steps):
            h = model.encode_frame(
                in_toks[:, t], in_mask[:, t], out_toks[:, t], out_mask[:, t], meta[:, t]
            )
            for blk, st in zip(model.blocks, states, strict=True):
                h = blk.step(h, st)
            streamed.append(model.head(h))
        online = torch.stack(streamed, dim=1)
    assert torch.allclose(offline, online, atol=1e-5)


def test_doorway_flow_invalid_times_do_not_advance_or_poison_the_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(doorway_flow, "_BatchedDoorwayFlowStepper", Mock())
    runtime = DoorwayFlowRuntime(model=DoorwayFlowModel(
        tok_hidden=8, pool_heads=2, tcn_channels=16, dilations=(1,),
    ))

    def step_tick(timestamp_ms: float) -> None:
        assert math.isfinite(timestamp_ms) and timestamp_ms <= 1_000.0

    step = Mock(side_effect=step_tick)
    decode = Mock()
    monkeypatch.setattr(runtime, "_step_tick", step)
    monkeypatch.setattr(runtime, "_decode_peaks", decode)
    for invalid_time in (float("nan"), float("inf"), float("-inf")):
        runtime.observe_stream(
            slot_id="A", camera_role="inside", timestamp_ms=invalid_time, frame_index=0,
            frame_size=(640, 480), person_tracks=(PersonTrack(4, (5, 5, 50, 50), 0.9),),
            tracker_lifecycle={},
        )
        runtime.advance(invalid_time)
        runtime.flush(invalid_time)
    runtime.advance(1e308)
    runtime.advance(1_000.0)
    step.assert_called_once_with(1_000.0)
    decode.assert_not_called()
    assert runtime.snapshot()["sample_total"] == 1
    assert runtime.snapshot()["active_track_buffers"] == 0
