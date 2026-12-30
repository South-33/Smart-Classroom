"""Unit tests for TrackPairCrossingModel and TrackPairRuntime."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from pipeline.passage.scene_crossing import SceneCrossingRuntime
from pipeline.passage.track_pair import (
    MAX_TRACKLET_STEPS,
    PAIR_EXTRA_DIM,
    STEP_DIM,
    SUMMARY_DIM,
    TrackObs,
    TrackPairCrossingModel,
    TrackPairRuntime,
    _Endpoint,
    save_track_pair_checkpoint,
)
from pipeline.runtime.types import PersonTrack


def _track(tid: int, cx: float, cy: float = 0.7, w: float = 0.15, h: float = 0.4) -> PersonTrack:
    fw, fh = 1920, 1080
    x1 = int(round((cx - w * 0.5) * fw))
    y1 = int(round((cy - h * 0.5) * fh))
    x2 = int(round((cx + w * 0.5) * fw))
    y2 = int(round((cy + h * 0.5) * fh))
    return PersonTrack(track_id=tid, bbox=(x1, y1, x2, y2), confidence=0.9)


def test_checkpoint_roundtrip_and_scene_crossing_dispatch(tmp_path: Path) -> None:
    model = TrackPairCrossingModel(hidden_dim=32, embed_dim=32, pair_hidden_dim=64)
    ckpt = tmp_path / "tp.pt"
    sha = save_track_pair_checkpoint(
        ckpt,
        model=model,
        entry_threshold=0.65,
        exit_threshold=0.72,
        training_metadata={"note": "unit_test"},
    )
    assert len(sha) == 64
    runtime = SceneCrossingRuntime(checkpoint_path=ckpt, run_id="unit")
    assert isinstance(runtime, TrackPairRuntime)
    assert abs(runtime.entry_threshold - 0.65) < 1e-6
    assert abs(runtime.exit_threshold - 0.72) < 1e-6


def test_censored_birth_and_end_of_clip_emit_no_fake_events() -> None:
    model = TrackPairCrossingModel(hidden_dim=16, embed_dim=16, pair_hidden_dim=32)
    with torch.no_grad():
        model.pair_head[-1].bias.fill_(10.0)
    rt = TrackPairRuntime(model=model, entry_threshold=0.5, exit_threshold=0.5, run_id="censor")
    for step in range(20):
        ts = step * 100.0
        rt.observe_stream(
            slot_id="A",
            camera_role="inside",
            timestamp_ms=ts,
            frame_index=step,
            frame_size=(1920, 1080),
            person_tracks=(_track(1, 0.3),),
            tracker_lifecycle={},
        )
        rt.observe_stream(
            slot_id="B",
            camera_role="outside",
            timestamp_ms=ts,
            frame_index=step,
            frame_size=(1920, 1080),
            person_tracks=(_track(2, 0.5),),
            tracker_lifecycle={},
        )
        rt.advance(ts)
    rt.flush(10_000.0)
    assert rt.snapshot()["events"] == []


def test_bipartite_one_to_one_handles_close_group_without_duplicates() -> None:
    model = TrackPairCrossingModel(hidden_dim=16, embed_dim=16, pair_hidden_dim=32)
    with torch.no_grad():
        model.pair_head[-1].weight.zero_()
        model.pair_head[-1].bias.fill_(5.0)
    rt = TrackPairRuntime(model=model, entry_threshold=0.5, exit_threshold=0.5, run_id="group")
    for role, slot in (("outside", "B"), ("inside", "A")):
        rt.observe_stream(
            slot_id=slot, camera_role=role, timestamp_ms=0.0, frame_index=0,
            frame_size=(1920, 1080), person_tracks=(), tracker_lifecycle={},
        )
    rt.advance(0.0)
    for step in range(1, 50):
        ts = step * 100.0
        out_tracks = []
        in_tracks = []
        for i in range(3):
            t_cross = 1000.0 + i * 300.0
            if 200.0 <= ts <= t_cross:
                out_tracks.append(_track(10 + i, 0.5 + 0.05 * i))
            if t_cross + 200.0 <= ts <= t_cross + 1500.0:
                in_tracks.append(_track(20 + i, 0.4 + 0.05 * i))
        rt.observe_stream(
            slot_id="B", camera_role="outside", timestamp_ms=ts, frame_index=step,
            frame_size=(1920, 1080), person_tracks=tuple(out_tracks), tracker_lifecycle={},
        )
        rt.observe_stream(
            slot_id="A", camera_role="inside", timestamp_ms=ts, frame_index=step,
            frame_size=(1920, 1080), person_tracks=tuple(in_tracks), tracker_lifecycle={},
        )
        rt.advance(ts)
    rt.flush(10_000.0)
    events = rt.snapshot()["events"]
    assert len(events) == 3
    assert all(e["direction"] == "entry" for e in events)
    assert {e["source"]["track_id"] for e in events} == {10, 11, 12}
    assert {e["arrival"]["track_id"] for e in events} == {20, 21, 22}
    for event in events:
        for side, slot, role, anchor in (
            ("source", "B", "outside", "src_anchor_ms"),
            ("arrival", "A", "inside", "dst_anchor_ms"),
        ):
            endpoint = event[side]
            assert (endpoint["slot_id"], endpoint["camera_role"]) == (slot, role)
            assert endpoint["evidence_timestamp_ms"] == event[anchor]


def test_model_shapes() -> None:
    model = TrackPairCrossingModel()
    b = 4
    s_steps = torch.randn(b, MAX_TRACKLET_STEPS, STEP_DIM)
    s_mask = torch.ones(b, MAX_TRACKLET_STEPS, dtype=torch.bool)
    s_sum = torch.randn(b, SUMMARY_DIM)
    d_steps = torch.randn(b, MAX_TRACKLET_STEPS, STEP_DIM)
    d_mask = torch.ones(b, MAX_TRACKLET_STEPS, dtype=torch.bool)
    d_sum = torch.randn(b, SUMMARY_DIM)
    extra = torch.randn(b, PAIR_EXTRA_DIM)
    p, s, d = model(s_steps, s_mask, s_sum, d_steps, d_mask, d_sum, extra)
    assert p.shape == (b,)
    assert s.shape == (b,)
    assert d.shape == (b,)


def test_dual_passage_checkpoint_dispatch(tmp_path: Path) -> None:
    from pipeline.passage.dual_passage import (
        DualPassageRuntime,
        save_dual_passage_checkpoint,
        upgrade_scene_payload_to_physical_time,
    )
    from pipeline.passage.scene_crossing import SceneCrossingRuntime

    scene_ckpt = Path("pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt")
    if not scene_ckpt.is_file():
        return
    tp_model = TrackPairCrossingModel(hidden_dim=16, embed_dim=16, pair_hidden_dim=32)
    tp_path = tmp_path / "tp.pt"
    save_track_pair_checkpoint(
        tp_path,
        model=tp_model,
        entry_threshold=0.5,
        exit_threshold=0.5,
        training_metadata={},
    )
    tp_payload = torch.load(tp_path, map_location="cpu", weights_only=True)
    sc_payload = upgrade_scene_payload_to_physical_time(
        torch.load(scene_ckpt, map_location="cpu", weights_only=True)
    )
    dual_path = tmp_path / "dual.pt"
    save_dual_passage_checkpoint(
        dual_path,
        track_pair_payload=tp_payload,
        scene_payload=sc_payload,
        fusion={
            "entry": {"pair_corroborated_th": 0.4, "scene_corroborate_th": 0.2, "pair_solo_th": 0.9, "scene_solo_th": 0.75},
            "exit": {"pair_corroborated_th": 0.4, "scene_corroborate_th": 0.2, "pair_solo_th": 0.9, "scene_solo_th": 0.75},
        },
    )
    rt = SceneCrossingRuntime(checkpoint_path=dual_path, run_id="test-dual")
    assert isinstance(rt, DualPassageRuntime)
    rt.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=0.0,
        frame_index=0,
        frame_size=(1920, 1080),
        person_tracks=[],
        tracker_lifecycle={},
    )
    rt.advance(0.0)
    rt.flush(100.0)
    snap = rt.snapshot()
    assert snap["mode"] == "dual_passage"
    assert snap["enabled"] is True


def test_doorway_flow_streaming_parity_and_tri_dispatch(tmp_path: Path) -> None:
    from pipeline.passage.doorway_flow import (
        DoorwayFlowModel,
        DoorwayFlowRuntime,
        MAX_SLOTS,
        META_DIM,
        TOK_DIM,
        save_doorway_flow_checkpoint,
    )
    from pipeline.passage.dual_passage import (
        DualPassageRuntime,
        save_dual_passage_checkpoint,
        upgrade_scene_payload_to_physical_time,
    )
    from pipeline.passage.scene_crossing import SceneCrossingRuntime

    torch.manual_seed(0)
    df_model = DoorwayFlowModel(tok_hidden=16, pool_heads=2, tcn_channels=32, dilations=(1, 2), dropout=0.0)
    df_model.eval()
    it = torch.randn(1, 12, MAX_SLOTS, TOK_DIM)
    im = torch.zeros(1, 12, MAX_SLOTS, dtype=torch.bool)
    im[:, :, :2] = True
    ot = torch.randn(1, 12, MAX_SLOTS, TOK_DIM)
    om = torch.zeros(1, 12, MAX_SLOTS, dtype=torch.bool)
    om[:, :, :2] = True
    mt = torch.randn(1, 12, META_DIM)
    with torch.inference_mode():
        full = df_model(it, im, ot, om, mt)[0]
        st = df_model.new_step_state(torch.device("cpu"))
        stepped = []
        for t in range(12):
            emb = df_model.encode_frame(it[:, t], im[:, t], ot[:, t], om[:, t], mt[:, t])[0]
            stepped.append(df_model.step_tcn(emb, st))
        stepped_t = torch.stack(stepped, dim=0)
    assert float((full - stepped_t).abs().max().item()) < 1e-4

    df_path = tmp_path / "df.pt"
    save_doorway_flow_checkpoint(df_path, model=df_model, entry_threshold=0.5, exit_threshold=0.5)
    df_rt = SceneCrossingRuntime(checkpoint_path=df_path, run_id="test-df")
    assert isinstance(df_rt, DoorwayFlowRuntime)

    scene_ckpt = Path("pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt")
    if not scene_ckpt.is_file():
        return
    tp_path = tmp_path / "tp.pt"
    save_track_pair_checkpoint(
        tp_path,
        model=TrackPairCrossingModel(hidden_dim=16, embed_dim=16, pair_hidden_dim=32),
        entry_threshold=0.5,
        exit_threshold=0.5,
        training_metadata={},
    )
    tri_path = tmp_path / "tri.pt"
    save_dual_passage_checkpoint(
        tri_path,
        track_pair_payload=torch.load(tp_path, map_location="cpu", weights_only=True),
        scene_payload=upgrade_scene_payload_to_physical_time(
            torch.load(scene_ckpt, map_location="cpu", weights_only=True)
        ),
        flow_payload=torch.load(df_path, map_location="cpu", weights_only=True),
        fusion={
            "entry": {
                "pair_corroborated_th": 0.4,
                "scene_corroborate_th": 0.2,
                "pair_solo_th": 0.9,
                "scene_solo_th": 0.75,
                "flow_corroborate_th": 0.6,
                "scene_flow_sc_th": 0.5,
                "scene_flow_df_th": 0.6,
            },
            "exit": {
                "pair_corroborated_th": 0.4,
                "scene_corroborate_th": 0.2,
                "pair_solo_th": 0.9,
                "scene_solo_th": 0.75,
                "flow_corroborate_th": 0.6,
                "scene_flow_sc_th": 0.5,
                "scene_flow_df_th": 0.6,
            },
        },
    )
    tri_rt = SceneCrossingRuntime(checkpoint_path=tri_path, run_id="test-tri")
    assert isinstance(tri_rt, DualPassageRuntime)
    assert tri_rt.flow is not None
    tri_rt.advance(0.0)
    tri_rt.flush(100.0)
    assert tri_rt.snapshot()["mode"] == "dual_passage"


def test_trailing_limb_fragment_suppressed_and_birth_cleaned() -> None:
    model = TrackPairCrossingModel(hidden_dim=16, embed_dim=16, pair_hidden_dim=32).eval()
    rt = TrackPairRuntime(model=model, entry_threshold=0.5, exit_threshold=0.5, run_id="frag")
    frame_size = (960, 540)
    for ts in (0.0, 100.0, 200.0, 300.0, 400.0):
        rt.observe_stream(
            slot_id="A",
            camera_role="inside",
            timestamp_ms=ts,
            frame_index=int(ts // 100),
            frame_size=frame_size,
            person_tracks=(PersonTrack(track_id=10, bbox=(100.0, 100.0, 220.0, 420.0), confidence=0.9),),
            tracker_lifecycle={},
        )
    for ts in (700.0, 800.0, 900.0):
        rt.observe_stream(
            slot_id="A",
            camera_role="inside",
            timestamp_ms=ts,
            frame_index=int(ts // 100),
            frame_size=frame_size,
            person_tracks=(PersonTrack(track_id=11, bbox=(120.0, 180.0, 200.0, 380.0), confidence=0.8),),
            tracker_lifecycle={},
        )
    rt.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=1300.0,
        frame_index=13,
        frame_size=frame_size,
        person_tracks=(),
        tracker_lifecycle={},
    )
    assert any(ep.track_id == 10 for ep in rt._src_endpoints.values())
    assert not any(ep.track_id == 11 for ep in rt._src_endpoints.values())
    assert not any(ep.track_id == 11 for ep in rt._dst_endpoints.values())


def test_replays_share_only_frozen_kernels_not_event_state(tmp_path: Path) -> None:
    """Identical bytes have one cache entry, even when moved or reloaded."""
    src = Path("pipeline/passage/tri_passage_v7.pt")
    dst = tmp_path / "renamed.pt"
    dst.write_bytes(src.read_bytes())
    first = SceneCrossingRuntime(checkpoint_path=src, run_id="first")
    first.advance(0.0)
    second = SceneCrossingRuntime(checkpoint_path=dst, run_id="second")
    assert second.snapshot()["sample_total"] == 0
    assert first.scene.model_state is not second.scene.model_state
    assert first.scene.model_state.kernel is second.scene.model_state.kernel
    assert first.flow._stepper is not second.flow._stepper
    assert first.flow._stepper._tcn_kernel is second.flow._stepper._tcn_kernel
    assert first.track_pair._enc_kernel is second.track_pair._enc_kernel
    assert first.scene.model_sha256 == first.flow.model_sha256 == first.model_sha256

    payload = torch.load(dst, map_location="cpu", weights_only=True)
    next(iter(payload["flow_payload"]["state_dict"].values())).zero_()
    torch.save(payload, dst)
    changed = SceneCrossingRuntime(checkpoint_path=dst, run_id="changed")
    assert changed.flow._stepper._tcn_kernel is not second.flow._stepper._tcn_kernel


def test_batched_doorway_flow_stepper_parity_and_idle_gating() -> None:
    from pipeline.passage.doorway_flow import (
        DoorwayFlowModel,
        _BatchedDoorwayFlowStepper,
    )

    torch.manual_seed(5)
    members = [DoorwayFlowModel(tok_hidden=16, pool_heads=2, tcn_channels=32, dilations=(1, 2), dropout=0.0).eval() for _ in range(2)]
    states = [m.new_step_state(torch.device("cpu")) for m in members]
    stepper = _BatchedDoorwayFlowStepper(members, torch.device("cpu"))
    rng = np.random.default_rng(19)
    max_diff = 0.0
    for step in range(25):
        n_in, n_out = (int(rng.integers(0, 4)), int(rng.integers(0, 4))) if step < 8 else (0, 0)
        it = np.zeros((24, 14), dtype=np.float32)
        im = np.zeros((24,), dtype=np.bool_)
        ot = np.zeros((24, 14), dtype=np.float32)
        om = np.zeros((24,), dtype=np.bool_)
        if n_in > 0:
            it[:n_in] = rng.normal(size=(n_in, 14)).astype(np.float32)
            im[:n_in] = True
        if n_out > 0:
            ot[:n_out] = rng.normal(size=(n_out, 14)).astype(np.float32)
            om[:n_out] = True
        mt = np.array([1.0 if n_in else 0.0, 1.0 if n_out else 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        with torch.inference_mode():
            e_b, x_b = stepper.step(it, n_in, ot, n_out, mt)
            lsum = None
            for m, st in zip(members, states, strict=True):
                o = m.step_tcn(
                    m.encode_frame(
                        torch.from_numpy(it)[None],
                        torch.from_numpy(im)[None],
                        torch.from_numpy(ot)[None],
                        torch.from_numpy(om)[None],
                        torch.from_numpy(mt)[None],
                    )[0],
                    st,
                )
                lsum = o if lsum is None else lsum + o
            assert lsum is not None
            ref = torch.sigmoid(lsum / len(members)).tolist()
        max_diff = max(max_diff, abs(e_b - ref[0]), abs(x_b - ref[1]))
    assert max_diff < 1e-5
    assert stepper._idle_probs is not None


def test_physical_time_jit_kernel_parity_with_jittered_dt() -> None:
    from pipeline.passage.scene_crossing import (
        CAMERA_META_DIM,
        MAX_PEOPLE,
        PERSON_DIM,
        SceneCrossingPhysicalTimeDirectionalModel,
    )

    torch.manual_seed(13)
    model = SceneCrossingPhysicalTimeDirectionalModel().eval()
    rng = np.random.default_rng(23)
    steps = 24
    people = torch.from_numpy(rng.normal(size=(1, steps, 2, MAX_PEOPLE, PERSON_DIM)).astype(np.float32))
    mask = torch.from_numpy(rng.random(size=(1, steps, 2, MAX_PEOPLE)) < 0.2)
    mask[:, 6:10] = False
    meta = torch.ones((1, steps, 2, CAMERA_META_DIM), dtype=torch.float32) * 0.5
    dts = [0.0] + [float(rng.choice([33.3, 66.7, 95.0, 180.0])) for _ in range(steps - 1)]
    ts = torch.tensor(np.cumsum(dts), dtype=torch.float32).unsqueeze(0)
    with torch.inference_mode():
        ref = model(people, mask, meta, timestamps_ms=ts)[0]
        st = model.new_step_state()
        stream = torch.stack([
            model.forward_step(people[0, i], mask[0, i], meta[0, i], st, timestamp_ms=float(ts[0, i]))
            for i in range(steps)
        ])
    assert float((ref - stream).abs().max().item()) < 1e-4


def test_dual_passage_overflow_gates_second_corroborated_pair() -> None:
    from collections import deque
    from pipeline.passage.dual_passage import DualPassageRuntime

    def _make_stub_runtime(overflow_prob: float) -> DualPassageRuntime:
        rt = DualPassageRuntime.__new__(DualPassageRuntime)
        rt.run_id = "test"
        rt.pair_solo_th = {"entry": 0.92, "exit": 0.92}
        rt.pair_corroborated_th = {"entry": 0.50, "exit": 0.50}
        rt.scene_solo_th = {"entry": 0.85, "exit": 0.85}
        rt.scene_corroborate_th = {"entry": 0.40, "exit": 0.40}
        rt.flow_corroborate_th = {"entry": 0.50, "exit": 0.50}
        rt.scene_flow_sc_th = {"entry": 0.65, "exit": 0.65}
        rt.scene_flow_df_th = {"entry": 0.65, "exit": 0.65}
        rt.corroborate_window_ms = 1_500.0
        rt.solo_dedup_window_ms = 1_200.0
        rt.settle_ms = 1_000.0
        rt._sc_scores = deque([(2_000.0, 0.80, overflow_prob, 0.0, 0.0)], maxlen=300)
        rt._df_scores = deque([(2_000.0, 0.80, 0.0)], maxlen=300)
        rt._tp_recent = deque(maxlen=120)
        rt._tp_seen = 0
        rt._sc_seen = 0
        rt._pending_tp = [
            {"direction": "entry", "timestamp_ms": 1_900.0, "probability": 0.62},
            {"direction": "entry", "timestamp_ms": 2_100.0, "probability": 0.84},
        ]
        rt._pending_sc = []
        rt._df_cand = {"entry": None, "exit": None}
        rt._pending_df = []
        rt._events = []
        rt._event_count = 0
        rt._emitted_keys = []
        rt._tp_emitted_for_sc = []
        rt._sc_emitted_keys = []
        rt._last_ts_ms = 2_200.0
        rt.track_pair = type("_P", (), {"_events": []})()
        rt.scene = type("_S", (), {"_events": []})()
        rt.flow = object()
        rt.scene_solo_wait_ms = 2_600.0
        return rt

    rt_single = _make_stub_runtime(overflow_prob=0.10)
    rt_single._harvest_and_settle(4_000.0, force_flush=True)
    assert len(rt_single._events) == 1
    assert rt_single._events[0]["timestamp_ms"] == 2_100.0
    assert rt_single._events[0]["probability"] == 0.84

    rt_double = _make_stub_runtime(overflow_prob=0.70)
    rt_double._harvest_and_settle(4_000.0, force_flush=True)
    assert len(rt_double._events) == 2
    assert sorted(ev["timestamp_ms"] for ev in rt_double._events) == [1_900.0, 2_100.0]

    rt_joint = _make_stub_runtime(overflow_prob=0.10)
    rt_joint._pending_tp = []
    rt_joint._sc_scores = deque([(2_000.0, 0.62, 0.10, 0.0, 0.0)], maxlen=300)
    rt_joint._update_df_peak_candidates(2_000.0, 0.65, 0.0)
    rt_joint._harvest_and_settle(5_000.0, force_flush=True)
    assert len(rt_joint._events) == 1
    assert rt_joint._events[0]["settlement"] == "tri_flow_scene_joint"
    assert not {"source", "arrival"}.intersection(rt_joint._events[0])


def test_far_zone_tiny_endpoint_guard() -> None:
    """Far-background tiny endpoints are rejected symmetrically while doorway/tall tracks pass."""
    from pipeline.passage.track_pair import pack_tracklet

    def _make_ep(role: str, cx: float, h: float) -> _Endpoint:
        obs = [
            TrackObs(timestamp_ms=100.0, cx=cx, cy=0.60, w=h * 0.4, h=h, y_bottom=0.60 + 0.5 * h),
            TrackObs(timestamp_ms=200.0, cx=cx, cy=0.60, w=h * 0.4, h=h, y_bottom=0.60 + 0.5 * h),
        ]
        steps, mask, summary = pack_tracklet(obs, anchor_ms=200.0, track_first_ms=100.0, camera_role=role, is_start=False)
        return _Endpoint(
            endpoint_id=f"{role}:1:end:200",
            slot_id="A" if role == "inside" else "B",
            camera_role=role,
            track_id="1",
            kind="end",
            anchor_ms=200.0,
            anchor_obs=obs[-1],
            ready_ms=500.0, track_first_ms=100.0,
            steps=steps,
            mask=mask,
            summary=summary,
            last_packed_obs_count=2,
        )

    assert TrackPairRuntime._is_far_zone_tiny_endpoint(_make_ep("inside", cx=0.65, h=0.14)) is True
    assert TrackPairRuntime._is_far_zone_tiny_endpoint(_make_ep("inside", cx=0.20, h=0.14)) is False
    assert TrackPairRuntime._is_far_zone_tiny_endpoint(_make_ep("inside", cx=0.65, h=0.45)) is False
    assert TrackPairRuntime._is_far_zone_tiny_endpoint(_make_ep("outside", cx=0.30, h=0.15)) is True
    assert TrackPairRuntime._is_far_zone_tiny_endpoint(_make_ep("outside", cx=0.85, h=0.15)) is False
    assert TrackPairRuntime._is_far_zone_tiny_endpoint(_make_ep("outside", cx=0.30, h=0.45)) is False


def test_batched_track_pair_kernels_parity() -> None:
    """Batched-ensemble JIT TrackPair encoder and pair scorer match eager members."""
    from pipeline.passage.track_pair import (
        MAX_TRACKLET_STEPS,
        PAIR_EXTRA_DIM,
        STEP_DIM,
        SUMMARY_DIM,
        TrackPairCrossingModel,
        TrackPairEnsembleModel,
        _BatchedPairScoreKernel,
        _BatchedTrackletEncoderKernel,
    )

    torch.manual_seed(42)
    members = [
        TrackPairCrossingModel(hidden_dim=32, embed_dim=32, pair_hidden_dim=64, dropout=0.0).eval()
        for _ in range(3)
    ]
    ens = TrackPairEnsembleModel(members).eval()
    enc_k = _BatchedTrackletEncoderKernel(members).eval()
    sc_k = _BatchedPairScoreKernel(members).eval()

    with torch.inference_mode():
        for bsz in (1, 3, 5):
            steps = torch.randn(bsz, MAX_TRACKLET_STEPS, STEP_DIM)
            mask = torch.zeros(bsz, MAX_TRACKLET_STEPS, dtype=torch.bool)
            for i in range(bsz):
                mask[i, : max(2, (i * 5 + 3) % MAX_TRACKLET_STEPS)] = True
            summary = torch.randn(bsz, SUMMARY_DIM)
            ref_emb = torch.stack([m.encode(steps, mask, summary) for m in members], dim=0)
            got_emb = enc_k(steps, mask, summary)
            assert (ref_emb - got_emb).abs().max().item() < 1e-5

            pe = torch.randn(bsz, PAIR_EXTRA_DIM)
            ref_logits = torch.stack(
                [m.score_embeddings(ref_emb[mi], ref_emb[mi].flip(0), pe)[0] for mi, m in enumerate(members)],
                dim=0,
            ).mean(dim=0)
            ref_probs = torch.sigmoid(ref_logits)
            got_probs = sc_k(got_emb, got_emb.flip(1), pe)
            assert (ref_probs - got_probs).abs().max().item() < 1e-5
            # Ensure TrackPairEnsembleModel forward also agrees
            ens_logits, _, _ = ens(steps, mask, summary, steps.flip(0), mask.flip(0), summary.flip(0), pe)
            assert (torch.sigmoid(ens_logits) - got_probs).abs().max().item() < 1e-5


def test_linear_sum_assignment_exact_rectangular_and_sparse() -> None:
    from itertools import permutations
    import numpy as np
    from pipeline.passage.track_pair import _linear_sum_assignment

    assert _linear_sum_assignment(np.empty((0, 3))) == ([], [])
    assert _linear_sum_assignment(np.empty((3, 0))) == ([], [])

    rng = np.random.default_rng(20261208)
    for n_rows, n_cols in ((1, 1), (1, 5), (5, 1), (3, 3), (3, 5), (5, 3), (4, 6), (6, 4)):
        for _ in range(15):
            cost = rng.uniform(-1.0, 0.2, size=(n_rows, n_cols))
            cost[rng.random((n_rows, n_cols)) < 0.35] = 1e6
            rows, cols = _linear_sum_assignment(cost)
            k = min(n_rows, n_cols)
            assert len(rows) == k and len(cols) == k
            assert len(set(rows)) == k and len(set(cols)) == k
            got = float(cost[rows, cols].sum())
            # Brute-force optimal cost check
            if n_rows <= n_cols:
                best = min(
                    sum(float(cost[r, c]) for r, c in enumerate(perm))
                    for perm in permutations(range(n_cols), n_rows)
                )
            else:
                best = min(
                    sum(float(cost[r, c]) for c, r in enumerate(perm))
                    for perm in permutations(range(n_rows), n_cols)
                )
            assert abs(got - best) <= 1e-9


def test_dynamic_endpoint_expire_and_long_gap_emission(tmp_path: Path) -> None:
    """TrackPair with pair_max_gap_ms=5200 must retain src endpoints across a 4.0s pause."""
    torch.manual_seed(7)
    model = TrackPairCrossingModel(hidden_dim=16, embed_dim=16, pair_hidden_dim=32, dropout=0.0)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        # Positive bias on pair head so every valid pair scores > 0.85
        for mod in model.modules():
            if isinstance(mod, torch.nn.Linear) and mod.out_features == 1:
                mod.bias.fill_(3.0)
    ckpt = tmp_path / "tp_long_gap.pt"
    save_track_pair_checkpoint(
        ckpt,
        model=model,
        entry_threshold=0.5,
        exit_threshold=0.5,
        pair_min_gap_ms=-500.0,
        pair_max_gap_ms=5200.0,
        training_metadata={"unit_test": True},
    )
    payload = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert float(payload["architecture"]["pair_max_gap_ms"]) == 5200.0

    rt = TrackPairRuntime(
        model=model,
        entry_threshold=0.5,
        exit_threshold=0.5,
        run_id="long-gap-test",
    )
    rt.pair_max_gap_ms = 5200.0
    rt.exit_pair_max_gap_ms = 5200.0
    assert rt.endpoint_expire_ms >= 5200.0 + 600.0 + 700.0 + 700.0

    # Establish initial empty frames so births are not censored
    for t_ms in (0.0, 100.0):
        rt.observe_stream(slot_id="A", camera_role="inside", timestamp_ms=t_ms, frame_index=int(t_ms / 100), frame_size=(640, 480), person_tracks=[], tracker_lifecycle={})
        rt.observe_stream(slot_id="B", camera_role="outside", timestamp_ms=t_ms, frame_index=int(t_ms / 100), frame_size=(640, 480), person_tracks=[], tracker_lifecycle={})
        rt.advance(t_ms)

    # Person exits inside at t=200..1000ms, pauses 4.0s in doorway, appears outside at t=5000..6500ms
    for step in range(2, 75):
        t_ms = step * 100.0
        in_tracks = [PersonTrack(track_id=10, bbox=(280.0, 200.0, 360.0, 420.0), confidence=0.95)] if 200.0 <= t_ms <= 1000.0 else []
        out_tracks = [PersonTrack(track_id=20, bbox=(280.0, 200.0, 360.0, 420.0), confidence=0.95)] if 5000.0 <= t_ms <= 6500.0 else []
        rt.observe_stream(slot_id="A", camera_role="inside", timestamp_ms=t_ms, frame_index=step, frame_size=(640, 480), person_tracks=in_tracks, tracker_lifecycle={})
        rt.observe_stream(slot_id="B", camera_role="outside", timestamp_ms=t_ms, frame_index=step, frame_size=(640, 480), person_tracks=out_tracks, tracker_lifecycle={})
        rt.advance(t_ms)
    rt.flush(7500.0)
    events = rt.snapshot()["events"]
    assert len(events) == 1
    ev = events[0]
    assert ev["direction"] == "exit"
    assert abs(float(ev["src_anchor_ms"]) - 1000.0) < 1e-3
    assert abs(float(ev["dst_anchor_ms"]) - 5000.0) < 1e-3
    assert abs(float(ev["gap_ms"]) - 4000.0) < 1e-3


def test_doorway_flow_5block_streaming_parity(tmp_path: Path) -> None:
    import numpy as np
    from pipeline.passage.doorway_flow import (
        DoorwayFlowFeatureBuilder,
        DoorwayFlowModel,
        DoorwayFlowRuntime,
        save_doorway_flow_checkpoint,
    )

    torch.manual_seed(11)
    model = DoorwayFlowModel(tok_hidden=16, pool_heads=2, tcn_channels=24, dilations=(1, 2, 4, 8, 16), dropout=0.0)
    assert model.receptive_ticks == 1 + 4 * (1 + 2 + 4 + 8 + 16)
    ckpt = tmp_path / "df_5block.pt"
    save_doorway_flow_checkpoint(
        ckpt,
        model=model,
        entry_threshold=0.5,
        exit_threshold=0.5,
        training_metadata={"unit_test": True},
    )
    rt = DoorwayFlowRuntime(checkpoint_path=ckpt, run_id="df5", device="cpu")

    # Stream 40 frames at 30 FPS and verify builder matches offline forward pass
    b_off = DoorwayFlowFeatureBuilder()
    in_t, in_m, out_t, out_m, mt = [], [], [], [], []
    next_tick = 0.0
    last_rt_probs = None
    for f in range(40):
        t_ms = f * (1000.0 / 30.0)
        tr = [PersonTrack(track_id=1, bbox=(100.0 + f * 3.0, 150.0, 180.0 + f * 3.0, 380.0), confidence=0.9)] if f < 25 else []
        rt.observe_stream(slot_id="A", camera_role="inside", timestamp_ms=t_ms, frame_index=f, frame_size=(640, 480), person_tracks=tr, tracker_lifecycle={})
        rt.observe_stream(slot_id="B", camera_role="outside", timestamp_ms=t_ms, frame_index=f, frame_size=(640, 480), person_tracks=[], tracker_lifecycle={})
        rt.advance(t_ms)
        b_off.observe(camera_role="inside", timestamp_ms=t_ms, frame_size=(640, 480), person_tracks=tr)
        b_off.observe(camera_role="outside", timestamp_ms=t_ms, frame_size=(640, 480), person_tracks=[])
        while next_tick <= t_ms + 1e-6:
            it, im, ot, om, m_vec = b_off.sample_tick(next_tick)
            in_t.append(it); in_m.append(im); out_t.append(ot); out_m.append(om); mt.append(m_vec)
            next_tick += 1000.0 / 15.0
        if rt._latest_scores is not None:
            last_rt_probs = (rt._latest_scores["entry_probability"], rt._latest_scores["exit_probability"])
    assert last_rt_probs is not None
    with torch.inference_mode():
        logits = model(
            torch.from_numpy(np.stack(in_t))[None],
            torch.from_numpy(np.stack(in_m))[None],
            torch.from_numpy(np.stack(out_t))[None],
            torch.from_numpy(np.stack(out_m))[None],
            torch.from_numpy(np.stack(mt))[None],
        )
        off_probs = torch.sigmoid(logits[0, -1]).tolist()
    assert abs(off_probs[0] - last_rt_probs[0]) < 1e-4
    assert abs(off_probs[1] - last_rt_probs[1]) < 1e-4


def test_dual_passage_two_tier_long_gap_and_span_dedup() -> None:
    from collections import deque
    from pipeline.passage.dual_passage import DualPassageRuntime

    class _StubSub:
        def __init__(self) -> None:
            self._events: list[dict[str, object]] = []
            self._event_count = 0

        def snapshot(self) -> dict[str, object]:
            return {"events": list(self._events), "event_history_total": self._event_count}

    rt = DualPassageRuntime.__new__(DualPassageRuntime)
    rt.run_id = "span-dedup"
    rt.track_pair = _StubSub()
    rt.scene = _StubSub()
    rt.flow = None
    rt.pair_corroborated_th = {"entry": 0.45, "exit": 0.45}
    rt.scene_corroborate_th = {"entry": 0.35, "exit": 0.35}
    rt.pair_solo_th = {"entry": 0.92, "exit": 0.92}
    rt.scene_solo_th = {"entry": 0.72, "exit": 0.72}
    rt.scene_weak_pair_sc_th = {"entry": 1.01, "exit": 1.01}
    rt.flow_corroborate_th = {"entry": 1.01, "exit": 1.01}
    rt.scene_flow_sc_th = {"entry": 1.01, "exit": 1.01}
    rt.scene_flow_df_th = {"entry": 1.01, "exit": 1.01}
    rt.long_gap_threshold_ms = 2400.0
    rt.long_gap_pair_corroborated_th = {"entry": 0.80, "exit": 0.80}
    rt.long_gap_pair_solo_th = {"entry": 0.97, "exit": 0.97}
    rt.long_gap_scene_corroborate_th = {"entry": 0.35, "exit": 0.35}
    rt.long_gap_flow_corroborate_th = {"entry": 1.01, "exit": 1.01}
    rt.weak_pair_th = 0.15
    rt.corroborate_window_ms = 1500.0
    rt.solo_dedup_window_ms = 1500.0
    rt.scene_solo_wait_ms = 2600.0
    rt._sc_scores = deque([(1800.0, 0.0, 0.0, 0.50, 0.0)], maxlen=600)
    rt._df_scores = deque(maxlen=600)
    rt._tp_recent = deque(maxlen=120)
    rt._tp_seen = 0
    rt._sc_seen = 0
    rt._pending_tp = []
    rt._pending_sc = []
    rt._df_cand = {"entry": None, "exit": None}
    rt._pending_df = []
    rt._events = deque(maxlen=128)
    rt._sc_dedup_consumed = set()
    rt._event_count = 0

    # 1. Low-prob long-gap pair (p=0.60 < long_gap_pair_corroborated_th=0.80) must be suppressed
    rt.track_pair._events.append(
        {"direction": "exit", "timestamp_ms": 3000.0, "src_anchor_ms": 1200.0, "dst_anchor_ms": 4800.0, "gap_ms": 3600.0, "probability": 0.60, "evidence_ids": ["a", "b"]}
    )
    rt.track_pair._event_count = 1
    rt._harvest_and_settle(7000.0, force_flush=True)
    assert len(rt._events) == 0

    # 2. If SceneCrossing solo already emitted at t=2000ms during a 3.6s pause, a later high-prob TrackPair [1200, 4800] must be deduped
    rt._emit(direction="exit", timestamp_ms=2000.0, emitted_at_ms=4600.0, probability=0.85, evidence_ids=["sc1"], settlement="dual_scene_solo")
    rt.track_pair._events.append(
        {"direction": "exit", "timestamp_ms": 3000.0, "src_anchor_ms": 1200.0, "dst_anchor_ms": 4800.0, "gap_ms": 3600.0, "probability": 0.99, "evidence_ids": ["a2", "b2"]}
    )
    rt.track_pair._event_count = 2
    rt._harvest_and_settle(7500.0, force_flush=True)
    assert len(rt._events) == 1


def test_recorded_30fps_runtime_tape_parses_subframes_and_main_frames() -> None:
    from pipeline.passage.training.runtime_tape import recorded_30fps_runtime_tape

    rows = [
        {
            "sample_index": 0,
            "subframe": True,
            "captured_at_ns": 1_000_000_000,
            "at_seconds": 1.0,
            "A": {"frame_index": 0, "captured_at_ns": 1_000_000_000, "tracks": [{"track_id": 1, "bbox": [10, 20, 110, 220], "confidence": 0.9}]},
            "B": {"frame_index": 0, "captured_at_ns": 1_000_000_000, "tracks": []},
        },
        {
            "sample_index": 0,
            "subframe": False,
            "captured_at_ns": 1_033_333_333,
            "at_seconds": 1.0333,
            "A": {"frame_index": 1, "captured_at_ns": 1_033_333_333, "tracks": [{"track_id": 1, "bbox": [14, 20, 114, 220], "confidence": 0.92}]},
            "B": {"frame_index": 1, "captured_at_ns": 1_033_333_333, "tracks": []},
        },
    ]
    tape = recorded_30fps_runtime_tape(
        rows,
        camera_roles={"A": "inside", "B": "outside"},
        frame_sizes={"A": (1920, 1080), "B": (1920, 1080)},
    )
    assert len(tape.camera_samples) == 4
    assert len(tape.observations) == 2
    assert abs(float(tape.observations[1]["timestamp_ms"]) - float(tape.observations[0]["timestamp_ms"]) - 33.3333) < 0.01


def _endpoint(key: str, role: str, track: int, anchor: float) -> _Endpoint:
    arrival = key.startswith("dst")
    return _Endpoint(
        endpoint_id=key, slot_id="A" if role == "inside" else "B", camera_role=role,
        track_id=track, kind="start" if arrival else "end", anchor_ms=anchor,
        ready_ms=anchor + (600. if arrival else 300.), track_first_ms=anchor if arrival else 0.,
        anchor_obs=TrackObs(anchor, .5, .5, .2, .4, .9),
        steps=np.empty(0), mask=np.empty(0), summary=np.empty(0),
    )


def _sample_outside(rt, ms, tid=None):
    rt.observe_stream(
        slot_id="B", camera_role="outside", timestamp_ms=ms,
        frame_index=int(ms), frame_size=(1920, 1080),
        person_tracks=[] if tid is None else [_track(tid, 0.5)], tracker_lifecycle={},
    )


def _tiny_runtime():
    return TrackPairRuntime(
        model=TrackPairCrossingModel(hidden_dim=16, embed_dim=16, pair_hidden_dim=32, rich_encoder=True),
        entry_threshold=0.5, exit_threshold=0.5, run_id="test-endpoint",
    )


def test_reacquired_single_observation_can_later_form_a_valid_end() -> None:
    rt = _tiny_runtime()
    _sample_outside(rt, 0)
    _sample_outside(rt, 100, 7)
    _sample_outside(rt, 450)
    assert not rt._src_endpoints and not rt._dst_endpoints
    for t in (500, 600, 700):
        _sample_outside(rt, t, 7)
    _sample_outside(rt, 1050)
    assert [e.anchor_ms for e in rt._src_endpoints.values()] == [700]
    assert not rt._dst_endpoints and not rt._events

    # Neither a duplicate nor out-of-order delivery can retract the end.
    _sample_outside(rt, 700, 7)
    _sample_outside(rt, 800, 7)
    _sample_outside(rt, 900, 8)
    assert not rt._dst_endpoints
    assert len(rt._src_endpoints) == 1
    _sample_outside(rt, 1100, 7)
    assert not rt._src_endpoints


def test_suppressed_fragment_invalidates_only_its_pending_scores() -> None:
    rt = _tiny_runtime()
    _sample_outside(rt, 0, 1)
    _sample_outside(rt, 100, 1)
    _sample_outside(rt, 450)
    _sample_outside(rt, 500, 2)
    _sample_outside(rt, 600, 2)
    fragment = next(iter(rt._dst_endpoints))
    rt._src_endpoints["source"] = _endpoint("source", "inside", 9, 0)
    rt._dst_endpoints["dst"] = _endpoint("dst", "outside", 10, 400)
    rt._pair_probs = {("source", fragment): 0.8, ("source", "dst"): 0.7}
    _sample_outside(rt, 950)
    assert fragment not in rt._dst_endpoints
    assert rt._pair_probs == {("source", "dst"): 0.7}
    rt._prune(20_000)
    assert not rt._pair_probs


def test_tiered_settlement_protects_short_gap_from_long_gap_steal() -> None:

    rt = TrackPairRuntime.__new__(TrackPairRuntime)
    rt.run_id = "test-tiered"
    rt.entry_threshold = 0.25
    rt.exit_threshold = 0.25
    rt.pair_max_gap_ms = 5_200.0
    rt.exit_pair_max_gap_ms = 5_200.0
    rt._events = []
    rt._event_count = 0
    rt._tracks = {}
    # Old endpoint src_old (t=1000ms) has higher prob (0.95) to dst (t=5000ms, gap=4000ms)
    # than real short-gap src_new (t=4600ms, gap=400ms, prob=0.70). Pass 1 must let src_new win dst.
    rt._src_endpoints = {
        "src_old": _endpoint("src_old", "outside", 1, 1000.0),
        "src_new": _endpoint("src_new", "outside", 2, 4600.0),
        "src_solo_long": _endpoint("src_solo_long", "outside", 3, 10000.0),
    }
    rt._dst_endpoints = {
        "dst_shared": _endpoint("dst_shared", "inside", 10, 5000.0),
        "dst_solo_long": _endpoint("dst_solo_long", "inside", 11, 13800.0),
    }
    rt._pair_probs = {
        ("src_old", "dst_shared"): 0.95,
        ("src_new", "dst_shared"): 0.70,
        ("src_solo_long", "dst_solo_long"): 0.93,
    }
    rt._settle_direction("entry", now_ms=16000.0, force_flush=False)
    assert len(rt._events) == 2
    ev_by_dst = {e["evidence_ids"][1]: e["evidence_ids"][0] for e in rt._events}
    assert ev_by_dst["dst_shared"] == "src_new"
    assert ev_by_dst["dst_solo_long"] == "src_solo_long"


def test_dual_passage_long_gap_suppressed_by_prior_track_pair_in_span() -> None:
    from collections import deque
    from types import SimpleNamespace
    from pipeline.passage.dual_passage import DualPassageRuntime

    rt = DualPassageRuntime.__new__(DualPassageRuntime)
    rt.run_id = "test-lg-supp"
    rt.pair_corroborated_th = {"entry": 0.55, "exit": 0.25}
    rt.scene_corroborate_th = {"entry": 0.35, "exit": 0.35}
    rt.pair_solo_th = {"entry": 0.92, "exit": 0.92}
    rt.scene_solo_th = {"entry": 0.72, "exit": 0.72}
    rt.scene_weak_pair_sc_th = {"entry": 1.01, "exit": 1.01}
    rt.flow_corroborate_th = {"entry": 0.50, "exit": 0.60}
    rt.scene_flow_sc_th = {"entry": 0.45, "exit": 0.45}
    rt.scene_flow_df_th = {"entry": 0.55, "exit": 0.65}
    rt.long_gap_threshold_ms = {"entry": 2400.0, "exit": 2400.0}
    rt.long_gap_pair_corroborated_th = {"entry": 0.50, "exit": 0.50}
    rt.long_gap_pair_solo_th = {"entry": 0.90, "exit": 0.90}
    rt.long_gap_scene_corroborate_th = {"entry": 0.35, "exit": 0.35}
    rt.long_gap_flow_corroborate_th = {"entry": 0.35, "exit": 0.65}
    rt.corroborate_window_ms = 1500.0
    rt.solo_dedup_window_ms = 1500.0
    rt.scene_solo_wait_ms = 2600.0
    rt.weak_pair_th = 0.15
    rt.flow = None
    rt._sc_scores = deque(maxlen=600)
    rt._df_scores = deque(maxlen=600)
    rt._tp_recent = deque(maxlen=120)
    rt._tp_seen = 0
    rt._sc_seen = 0
    rt._pending_tp = []
    rt._pending_sc = []
    rt._df_cand = {"entry": None, "exit": None}
    rt._pending_df = []
    rt._events = deque(maxlen=500)
    rt._sc_dedup_consumed = set()
    rt._event_count = 0
    rt.scene = SimpleNamespace(_events=[], _event_count=0)
    rt.track_pair = SimpleNamespace(_events=[], _event_count=0)

    # Prior normal exit already emitted at t=10000ms
    rt._emit(direction="exit", timestamp_ms=10000.0, emitted_at_ms=11200.0, probability=0.95, evidence_ids=["in1", "out1"], settlement="dual_corroborated")
    # Ghost long-gap pair [10200, 14200] (gap=4000ms, p=0.95) spans near t=10000ms -> must be suppressed without overflow
    rt.track_pair._events.append(
        {"direction": "exit", "timestamp_ms": 12200.0, "src_anchor_ms": 10200.0, "dst_anchor_ms": 14200.0, "gap_ms": 4000.0, "probability": 0.95, "evidence_ids": ["in2", "out2"]}
    )
    rt.track_pair._event_count = 1
    rt._harvest_and_settle(16500.0, force_flush=True)
    assert len(rt._events) == 1


def test_tiered_settlement_blocks_long_gap_steal_while_short_gap_maturing() -> None:
    from collections import deque

    rt = TrackPairRuntime.__new__(TrackPairRuntime)
    rt.run_id = "test-tier-defer"
    rt.entry_threshold = 0.3
    rt.exit_threshold = 0.25
    rt.pair_max_gap_ms = 5200.0
    rt.exit_pair_max_gap_ms = 5200.0
    rt._events = deque(maxlen=500)
    rt._event_count = 0
    rt._tracks = {}
    rt._src_endpoints = {
        "src_old": _endpoint("src_old", "inside", 1, 1000.0),
        "src_new": _endpoint("src_new", "inside", 2, 4800.0),
    }
    rt._dst_endpoints = {
        "dst_shared": _endpoint("dst_shared", "outside", 3, 5000.0),
    }
    rt._pair_probs = {
        ("src_old", "dst_shared"): 0.96,
        ("src_new", "dst_shared"): 0.85,
    }
    # The arrival was ready at 5600, but the short source was confirmed late.
    rt._src_endpoints["src_new"].ready_ms = 6500.0
    rt._settle_direction("exit", 7000.0, force_flush=False)
    assert len(rt._events) == 0
    assert not rt._dst_endpoints["dst_shared"].consumed
    rt._settle_direction("exit", 7300.0, force_flush=False)
    assert len(rt._events) == 1
    assert rt._events[0]["evidence_ids"] == ["src_new", "dst_shared"]


def test_dual_passage_anchors_long_gap_timestamp_to_scene_peak() -> None:
    from collections import deque
    from types import SimpleNamespace
    from pipeline.passage.dual_passage import DualPassageRuntime
    from pipeline.passage.scene_crossing import DECISION_DELAY_MS

    rt = DualPassageRuntime.__new__(DualPassageRuntime)
    rt.run_id = "test-lg-anchor"
    rt.pair_corroborated_th = {"entry": 0.55, "exit": 0.25}
    rt.scene_corroborate_th = {"entry": 0.35, "exit": 0.35}
    rt.pair_solo_th = {"entry": 0.92, "exit": 0.92}
    rt.scene_solo_th = {"entry": 0.72, "exit": 0.72}
    rt.scene_weak_pair_sc_th = {"entry": 1.01, "exit": 1.01}
    rt.flow_corroborate_th = {"entry": 0.50, "exit": 0.60}
    rt.scene_flow_sc_th = {"entry": 0.45, "exit": 0.45}
    rt.scene_flow_df_th = {"entry": 0.55, "exit": 0.65}
    rt.long_gap_threshold_ms = {"entry": 2400.0, "exit": 2400.0}
    rt.long_gap_pair_corroborated_th = {"entry": 0.75, "exit": 0.50}
    rt.long_gap_pair_solo_th = {"entry": 0.97, "exit": 0.90}
    rt.long_gap_scene_corroborate_th = {"entry": 0.35, "exit": 1.01}
    rt.long_gap_flow_corroborate_th = {"entry": 1.01, "exit": 1.01}
    rt.anchor_long_gap_scene_th = 0.35
    rt.cold_start_ms = 0.0
    rt.cold_start_pair_th = {"entry": 0.92, "exit": 0.92}
    rt._first_advance_ms = 0.0
    rt.corroborate_window_ms = 1500.0
    rt.solo_dedup_window_ms = 1500.0
    rt.scene_solo_wait_ms = 2600.0
    rt.weak_pair_th = 0.15
    rt.flow = None
    rt._sc_scores = deque([(3500.0 + float(DECISION_DELAY_MS), 0.64, 0.10, 0.02, 0.01)], maxlen=600)
    rt._df_scores = deque(maxlen=600)
    rt._tp_recent = deque(maxlen=120)
    rt._tp_seen = 0
    rt._sc_seen = 0
    rt._pending_tp = []
    rt._pending_sc = []
    rt._df_cand = {"entry": None, "exit": None}
    rt._pending_df = []
    rt._events = deque(maxlen=500)
    rt._sc_dedup_consumed = set()
    rt._event_count = 0
    rt.scene = SimpleNamespace(_events=[], _event_count=0)
    rt.track_pair = SimpleNamespace(
        _events=[{
            "direction": "entry",
            "timestamp_ms": 5900.0,
            "src_anchor_ms": 3350.0,
            "dst_anchor_ms": 8450.0,
            "gap_ms": 5100.0,
            "probability": 0.85,
            "evidence_ids": ["outside:25:end:3350", "inside:84:start:8450"],
        }],
        _event_count=1,
    )
    rt._harvest_and_settle(10000.0, force_flush=True)
    assert len(rt._events) == 1
    assert rt._events[0]["timestamp_ms"] == 3500.0


def test_dual_passage_cold_start_pair_solo_only_during_warmup() -> None:
    from collections import deque
    from types import SimpleNamespace
    from pipeline.passage.dual_passage import DualPassageRuntime

    rt = DualPassageRuntime.__new__(DualPassageRuntime)
    rt.run_id = "test-cold-start"
    rt.pair_corroborated_th = {"entry": 0.55, "exit": 0.25}
    rt.scene_corroborate_th = {"entry": 0.35, "exit": 0.35}
    rt.pair_solo_th = {"entry": 0.92, "exit": 0.92}
    rt.scene_solo_th = {"entry": 0.72, "exit": 0.72}
    rt.scene_weak_pair_sc_th = {"entry": 1.01, "exit": 1.01}
    rt.flow_corroborate_th = {"entry": 0.50, "exit": 0.60}
    rt.scene_flow_sc_th = {"entry": 0.45, "exit": 0.45}
    rt.scene_flow_df_th = {"entry": 0.55, "exit": 0.65}
    rt.long_gap_threshold_ms = {"entry": 2400.0, "exit": 2400.0}
    rt.long_gap_pair_corroborated_th = {"entry": 0.75, "exit": 0.50}
    rt.long_gap_pair_solo_th = {"entry": 0.97, "exit": 0.90}
    rt.long_gap_scene_corroborate_th = {"entry": 0.35, "exit": 1.01}
    rt.long_gap_flow_corroborate_th = {"entry": 1.01, "exit": 1.01}
    rt.anchor_long_gap_scene_th = 0.35
    rt.cold_start_ms = 2000.0
    rt.cold_start_pair_th = {"entry": 0.92, "exit": 0.50}
    rt._first_advance_ms = 1000.0
    rt.corroborate_window_ms = 1500.0
    rt.solo_dedup_window_ms = 1500.0
    rt.scene_solo_wait_ms = 2600.0
    rt.weak_pair_th = 0.15
    rt.flow = None
    rt._sc_scores = deque(maxlen=600)
    rt._df_scores = deque(maxlen=600)
    rt._tp_recent = deque(maxlen=120)
    rt._tp_seen = 0
    rt._sc_seen = 0
    rt._pending_tp = []
    rt._pending_sc = []
    rt._df_cand = {"entry": None, "exit": None}
    rt._pending_df = []
    rt._events = deque(maxlen=500)
    rt._sc_dedup_consumed = set()
    rt._event_count = 0
    rt.scene = SimpleNamespace(_events=[], _event_count=0)
    rt.track_pair = SimpleNamespace(
        _events=[
            # Within cold-start (< 2000ms from 1000ms) -> should emit solo at p=0.60
            {"direction": "exit", "timestamp_ms": 1800.0, "src_anchor_ms": 1600.0, "dst_anchor_ms": 2000.0, "gap_ms": 400.0, "probability": 0.60, "evidence_ids": ["in:1", "out:1"]},
            # After cold-start (>= 2000ms from 1000ms) with no SC/DF -> must NOT emit solo at p=0.60
            {"direction": "exit", "timestamp_ms": 5000.0, "src_anchor_ms": 4800.0, "dst_anchor_ms": 5200.0, "gap_ms": 400.0, "probability": 0.60, "evidence_ids": ["in:2", "out:2"]},
        ],
        _event_count=2,
    )
    rt._harvest_and_settle(8000.0, force_flush=True)
    assert len(rt._events) == 1
    assert rt._events[0]["timestamp_ms"] == 1800.0


def test_dual_passage_wide_gap_anchor_dedups_even_when_corroborated() -> None:
    from collections import deque
    from types import SimpleNamespace
    from pipeline.passage.dual_passage import DualPassageRuntime

    rt = DualPassageRuntime.__new__(DualPassageRuntime)
    rt.run_id = "test-anchor-dedup"
    rt.pair_corroborated_th = {"entry": 0.55, "exit": 0.25}
    rt.scene_corroborate_th = {"entry": 0.35, "exit": 0.35}
    rt.pair_solo_th = {"entry": 0.92, "exit": 0.96}
    rt.scene_solo_th = {"entry": 0.72, "exit": 0.72}
    rt.scene_weak_pair_sc_th = {"entry": 1.01, "exit": 1.01}
    rt.flow_corroborate_th = {"entry": 0.50, "exit": 0.60}
    rt.scene_flow_sc_th = {"entry": 0.45, "exit": 0.45}
    rt.scene_flow_df_th = {"entry": 0.55, "exit": 0.65}
    rt.long_gap_threshold_ms = {"entry": 2400.0, "exit": 2400.0}
    rt.long_gap_pair_corroborated_th = {"entry": 0.75, "exit": 0.50}
    rt.long_gap_pair_solo_th = {"entry": 0.97, "exit": 0.90}
    rt.long_gap_scene_corroborate_th = {"entry": 0.35, "exit": 1.01}
    rt.long_gap_flow_corroborate_th = {"entry": 1.01, "exit": 1.01}
    rt.anchor_long_gap_scene_th = 0.35
    rt.cold_start_ms = 2000.0
    rt.cold_start_pair_th = {"entry": 0.92, "exit": 0.50}
    rt._first_advance_ms = 0.0
    rt.corroborate_window_ms = 1500.0
    rt.solo_dedup_window_ms = 1500.0
    rt.scene_solo_wait_ms = 3400.0
    rt.weak_pair_th = 0.15
    rt.flow = None
    rt._sc_scores = deque([(3500.0, 0.85, 0.50, 0.0, 0.0)], maxlen=600)
    rt._df_scores = deque(maxlen=600)
    rt._tp_recent = deque(maxlen=120)
    rt._tp_seen = 0
    rt._sc_seen = 0
    rt._pending_tp = []
    rt._pending_sc = []
    rt._df_cand = {"entry": None, "exit": None}
    rt._pending_df = []
    rt._events = deque([{"direction": "entry", "timestamp_ms": 3400.0, "settlement": "dual_corroborated"}], maxlen=500)
    rt._sc_dedup_consumed = set()
    rt._event_count = 1
    rt.scene = SimpleNamespace(_events=[], _event_count=0)
    rt.track_pair = SimpleNamespace(
        _events=[
            {"direction": "entry", "timestamp_ms": 5000.0, "src_anchor_ms": 2000.0, "dst_anchor_ms": 8000.0, "gap_ms": 6000.0, "probability": 0.95, "evidence_ids": ["out:1", "in:1"]},
        ],
        _event_count=1,
    )
    rt._harvest_and_settle(12000.0, force_flush=True)
    assert len(rt._events) == 1


def test_dual_passage_weak_tp_ignores_already_emitted_pair_and_consumes_once() -> None:
    from collections import deque
    from types import SimpleNamespace
    from pipeline.passage.dual_passage import DualPassageRuntime

    rt = DualPassageRuntime.__new__(DualPassageRuntime)
    rt.run_id = "test-weak-tp-unemitted"
    rt.pair_corroborated_th = {"entry": 0.55, "exit": 0.25}
    rt.scene_corroborate_th = {"entry": 0.35, "exit": 0.35}
    rt.pair_solo_th = {"entry": 0.92, "exit": 0.96}
    rt.scene_solo_th = {"entry": 0.72, "exit": 0.72}
    rt.scene_weak_pair_sc_th = {"entry": 0.60, "exit": 0.60}
    rt.flow_corroborate_th = {"entry": 0.50, "exit": 0.60}
    rt.scene_flow_sc_th = {"entry": 0.45, "exit": 0.45}
    rt.scene_flow_df_th = {"entry": 0.55, "exit": 0.65}
    rt.long_gap_threshold_ms = {"entry": 2400.0, "exit": 2400.0}
    rt.long_gap_pair_corroborated_th = {"entry": 0.75, "exit": 0.50}
    rt.long_gap_pair_solo_th = {"entry": 0.97, "exit": 0.90}
    rt.long_gap_scene_corroborate_th = {"entry": 0.35, "exit": 1.01}
    rt.long_gap_flow_corroborate_th = {"entry": 1.01, "exit": 1.01}
    rt.anchor_long_gap_scene_th = 0.35
    rt.cold_start_ms = 2000.0
    rt.cold_start_pair_th = {"entry": 0.92, "exit": 0.50}
    rt._first_advance_ms = 0.0
    rt.corroborate_window_ms = 1500.0
    rt.solo_dedup_window_ms = 1500.0
    rt.scene_solo_wait_ms = 3400.0
    rt.weak_pair_th = 0.15
    rt.flow = None
    rt._sc_scores = deque([(5000.0, 0.0, 0.0, 0.65, 0.0)], maxlen=600)
    rt._df_scores = deque(maxlen=600)
    rt._tp_recent = deque(maxlen=120)
    rt._tp_seen = 0
    rt._sc_seen = 0
    rt._pending_tp = []
    rt._pending_sc = []
    rt._df_cand = {"entry": None, "exit": None}
    rt._pending_df = []
    rt._events = deque(maxlen=500)
    rt._sc_dedup_consumed = set()
    rt._event_count = 0
    # Already-emitted strong TP at 5000ms must NOT populate _tp_recent and cause
    # a secondary SC peak 1800ms later (outside 1500ms dedup) to emit a duplicate.
    rt.track_pair = SimpleNamespace(
        _events=[
            {"direction": "exit", "timestamp_ms": 5000.0, "src_anchor_ms": 4800.0, "dst_anchor_ms": 5200.0, "gap_ms": 400.0, "probability": 0.98, "evidence_ids": ["in:1", "out:1"]},
        ],
        _event_count=1,
    )
    rt.scene = SimpleNamespace(
        _events=[
            {"direction": "exit", "timestamp_ms": 6800.0, "confidence": 0.65, "evidence_ids": ["sc:1"]},
        ],
        _event_count=1,
    )
    rt._harvest_and_settle(12000.0, force_flush=True)
    assert len(rt._events) == 1
    assert rt._events[0]["timestamp_ms"] == 5000.0
    assert len(rt._tp_recent) == 0
