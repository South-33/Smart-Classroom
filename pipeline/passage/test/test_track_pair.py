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
    TrackPairCrossingModel,
    TrackPairRuntime,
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


def test_far_zone_tiny_endpoint_guard() -> None:
    """Far-background tiny endpoints are rejected symmetrically while doorway/tall tracks pass."""
    from pipeline.passage.track_pair import _Endpoint, TrackObs, pack_tracklet

    def _make_ep(role: str, cx: float, h: float) -> _Endpoint:
        obs = [
            TrackObs(timestamp_ms=100.0, cx=cx, cy=0.60, w=h * 0.4, h=h, y_bottom=0.60 + 0.5 * h),
            TrackObs(timestamp_ms=200.0, cx=cx, cy=0.60, w=h * 0.4, h=h, y_bottom=0.60 + 0.5 * h),
        ]
        steps, mask, summary = pack_tracklet(obs, anchor_ms=200.0, track_first_ms=100.0, camera_role=role, is_start=False)
        return _Endpoint(
            endpoint_id=f"{role}:1:end:200",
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
