from __future__ import annotations

import itertools
import random

import numpy as np
import torch

from pipeline.passage.track_pair import (
    PersonTrack,
    TrackPairCrossingModel,
    TrackPairRuntime,
    _linear_sum_assignment,
)


def _positive_model() -> TrackPairCrossingModel:
    model = TrackPairCrossingModel(hidden_dim=16, embed_dim=16)
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        model.pair_head[-1].bias.fill_(2.0)
    return model


def test_linear_sum_assignment_matches_brute_force_on_random_matrices() -> None:
    rng = random.Random(20261216)
    for trial in range(150):
        rows = rng.randint(0, 6)
        cols = rng.randint(0, 6)
        if rows == 0 or cols == 0:
            row_ind, col_ind = _linear_sum_assignment(np.zeros((rows, cols), dtype=np.float64))
            assert row_ind == [] and col_ind == []
            continue
        cost = np.array(
            [
                [rng.choice([-1.0, -0.5, 0.0, 0.5, 1e6, rng.uniform(-2.0, 2.0)]) for _ in range(cols)]
                for _ in range(rows)
            ],
            dtype=np.float64,
        )
        row_ind, col_ind = _linear_sum_assignment(cost)
        k = min(rows, cols)
        assert len(row_ind) == k and len(col_ind) == k
        assert len(set(row_ind)) == k and len(set(col_ind)) == k
        got = sum(cost[r, c] for r, c in zip(row_ind, col_ind, strict=True))
        if rows <= cols:
            best = min(
                sum(cost[r, perm[r]] for r in range(rows))
                for perm in itertools.permutations(range(cols), rows)
            )
        else:
            best = min(
                sum(cost[perm[c], c] for c in range(cols))
                for perm in itertools.permutations(range(rows), cols)
            )
        assert abs(got - best) <= 1e-9, f"trial {trial}: got {got} != best {best}"


def test_track_pair_runtime_invariants_and_bounded_state_on_random_streams() -> None:
    rng = random.Random(98765)
    model = _positive_model()
    total_events = 0

    for trial in range(25):
        rt = TrackPairRuntime(
            model=model,
            candidate_id="prop",
            run_id=f"run-{trial}",
            entry_threshold=0.5,
            exit_threshold=0.5,
            device=torch.device("cpu"),
        )
        rt.observe_stream(
            slot_id="cam_a",
            camera_role="inside",
            timestamp_ms=0.0,
            frame_index=0,
            frame_size=(640, 480),
            person_tracks=[],
            tracker_lifecycle={},
        )
        rt.observe_stream(
            slot_id="cam_b",
            camera_role="outside",
            timestamp_ms=0.0,
            frame_index=0,
            frame_size=(640, 480),
            person_tracks=[],
            tracker_lifecycle={},
        )

        t_in = 0.0
        t_out = 0.0
        for step in range(1, 70):
            dt = rng.choice([50.0, 100.0, 200.0, 500.0, 1200.0])
            role = rng.choice(["inside", "outside"])
            if role == "inside":
                t_in += dt
                ts = t_in
                slot = "cam_a"
            else:
                t_out += dt
                ts = t_out
                slot = "cam_b"

            tracks = []
            for _ in range(rng.randint(0, 3)):
                tid = rng.randint(1, 5)
                cx = rng.uniform(80, 560)
                cy = rng.uniform(120, 400)
                w = rng.uniform(60, 140)
                h = rng.uniform(140, 260)
                tracks.append(
                    PersonTrack(
                        track_id=tid,
                        bbox=(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2),
                        confidence=0.9,
                    )
                )

            rt.observe_stream(
                slot_id=slot,
                camera_role=role,
                timestamp_ms=ts,
                frame_index=step,
                frame_size=(640, 480),
                person_tracks=tracks,
                tracker_lifecycle={},
            )
            if rng.random() < 0.1:
                rt.observe_stream(
                    slot_id=slot,
                    camera_role=role,
                    timestamp_ms=float("nan"),
                    frame_index=step,
                    frame_size=(640, 480),
                    person_tracks=tracks,
                    tracker_lifecycle={},
                )
                rt.advance(float("nan"))
            rt.advance(max(t_in, t_out))

        far_future = max(t_in, t_out) + rt.endpoint_expire_ms + 5_000.0
        rt.advance(far_future)
        snap = rt.snapshot()
        events = snap["events"]
        total_events += len(events)

        used_endpoints: set[str] = set()
        for ev in events:
            src_id, dst_id = ev["evidence_ids"]
            assert src_id not in used_endpoints
            assert dst_id not in used_endpoints
            used_endpoints.add(src_id)
            used_endpoints.add(dst_id)
            assert ev["emitted_at_ms"] >= max(ev["src_anchor_ms"], ev["dst_anchor_ms"]) - 1e-3
            if ev["direction"] == "entry":
                assert ev["source"]["camera_role"] == "outside"
                assert ev["arrival"]["camera_role"] == "inside"
            else:
                assert ev["source"]["camera_role"] == "inside"
                assert ev["arrival"]["camera_role"] == "outside"

        assert snap["pending_boundary_evidence"] == 0
        assert snap["active_track_buffers"] == 0
        assert len(rt._pair_probs) == 0

    assert total_events > 0
