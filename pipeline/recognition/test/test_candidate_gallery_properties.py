from __future__ import annotations

import random
from pathlib import Path

import numpy as np

from pipeline.recognition.candidate_gallery import (
    CandidateFaceStore,
    ReviewAction,
    replay_review_topology,
)


def _textured_face(seed: int) -> np.ndarray:
    texture = np.random.default_rng(seed).integers(-45, 46, (112, 112))
    gray = np.clip(40 + seed % 150 + texture, 0, 255).astype(np.uint8)
    return np.repeat(gray[..., None], 3, axis=2)


def _unit_vec(seed: int) -> np.ndarray:
    vec = np.random.default_rng(seed).standard_normal(16).astype(np.float32)
    vec /= np.linalg.norm(vec)
    return vec


def test_replay_review_topology_preserves_partition_and_cannot_link_invariants() -> None:
    rng = random.Random(20261216)
    action_types = ("link", "split", "cannot_link", "allow_link", "bogus")

    for trial in range(200):
        ids = ["y", "z", "a", "split:1:y", *[f"e{i}" for i in range(rng.randint(1, 5))]]
        all_candidates = ids + ["stale_x"]
        actions: list[ReviewAction] = []
        for step in range(rng.randint(5, 30)):
            act = rng.choice(action_types)
            first = rng.choice(all_candidates)
            other = None if (act == "split" or rng.random() < 0.1) else rng.choice(all_candidates)
            seq = rng.choice([0, 1, 2, step])
            actions.append(
                ReviewAction(
                    sequence=seq,
                    created_at=float(step),
                    action=act,
                    encounter_id=first,
                    other_encounter_id=other,
                )
            )

        result = replay_review_topology(ids, actions)
        profiles = result["profiles"]
        cannot_link_pairs = {frozenset(pair) for pair in result["cannot_link_pairs"]}
        graph = result["encounter_graph"]
        replay = result["action_replay"]

        flattened = [member for members in profiles for member in members]
        assert len(flattened) == len(set(flattened)), f"trial {trial}: duplicate member across profiles"
        assert set(flattened) == set(ids), f"trial {trial}: partition lost members"
        for members in profiles:
            assert len(members) >= 1
            for idx, first in enumerate(members):
                for second in members[idx + 1 :]:
                    assert frozenset((first, second)) not in cannot_link_pairs

        assert set(graph.keys()) == set(ids)
        for members in profiles:
            pids = {graph[member]["profile_id"] for member in members}
            assert len(pids) == 1
            for member in members:
                assert graph[member]["profile_size"] == len(members)
                expected_cl = sum(member in pair for pair in cannot_link_pairs)
                assert graph[member]["cannot_link_count"] == expected_cl

        assert replay["actions"] == len(actions)
        assert replay["applied"] + replay["stale"] + replay["invalid"] == replay["actions"]


def test_candidate_store_rejects_duplicates_and_non_finite_timestamps(tmp_path: Path) -> None:
    store = CandidateFaceStore(
        tmp_path / "cand.sqlite",
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=1.0,
        max_captures=50,
        max_captures_per_encounter=6,
    )
    try:
        face = _textured_face(7)
        emb = _unit_vec(7)
        d1 = store.record(
            run_id="r1",
            slot_id="A",
            camera_role="inside",
            track_id=1,
            track_epoch_frame_index=101,
            frame_index=10,
            timestamp_ms=1000.0,
            embedding=emb,
            embedding_norm=20.0,
            aligned_face=face,
            pad_status="live",
            pad_live_score=0.99,
            decision_status="unknown",
            best_score=0.1,
            face_bbox=(10, 10, 90, 90),
            track_bbox=(0, 0, 120, 280),
            quality_metrics={"inter_eye_distance_px": 40, "capture_view": "center"},
            association_ambiguous=False,
        )
        d2 = store.record(
            run_id="r1",
            slot_id="A",
            camera_role="inside",
            track_id=1,
            track_epoch_frame_index=101,
            frame_index=10,
            timestamp_ms=5000.0,
            embedding=emb,
            embedding_norm=20.0,
            aligned_face=face,
            pad_status="live",
            pad_live_score=0.99,
            decision_status="unknown",
            best_score=0.1,
            face_bbox=(10, 10, 90, 90),
            track_bbox=(0, 0, 120, 280),
            quality_metrics={"inter_eye_distance_px": 40, "capture_view": "center"},
            association_ambiguous=False,
        )
        assert d1.status == "queued"
        assert d2.status == "duplicate"
        enc_id = next(iter(store._samples_by_encounter))
        assert len(store._samples_by_encounter[enc_id]) == 1
        assert store._encounter_counts[enc_id] == 1
        store.flush()
        assert len(store._samples_by_encounter[enc_id]) == 1

        for bad_ts in (float("nan"), float("inf"), float("-inf")):
            decision = store.record(
                run_id="r1",
                slot_id="A",
                camera_role="inside",
                track_id=2,
                track_epoch_frame_index=102,
                frame_index=20,
                timestamp_ms=bad_ts,
                embedding=emb,
                embedding_norm=20.0,
                aligned_face=face,
                pad_status="live",
                pad_live_score=0.99,
                decision_status="unknown",
                best_score=0.1,
                face_bbox=(10, 10, 90, 90),
                track_bbox=(0, 0, 120, 280),
                quality_metrics={"inter_eye_distance_px": 40, "capture_view": "center"},
                association_ambiguous=False,
            )
            assert decision.status == "invalid_timestamp"

        ok1 = store.record(
            run_id="r1",
            slot_id="A",
            camera_role="inside",
            track_id=2,
            track_epoch_frame_index=102,
            frame_index=21,
            timestamp_ms=1000.0,
            embedding=emb,
            embedding_norm=20.0,
            aligned_face=face,
            pad_status="live",
            pad_live_score=0.99,
            decision_status="unknown",
            best_score=0.1,
            face_bbox=(10, 10, 90, 90),
            track_bbox=(0, 0, 120, 280),
            quality_metrics={"inter_eye_distance_px": 40, "capture_view": "center"},
            association_ambiguous=False,
        )
        rate_limited = store.record(
            run_id="r1",
            slot_id="A",
            camera_role="inside",
            track_id=2,
            track_epoch_frame_index=102,
            frame_index=22,
            timestamp_ms=1050.0,
            embedding=emb,
            embedding_norm=20.0,
            aligned_face=face,
            pad_status="live",
            pad_live_score=0.99,
            decision_status="unknown",
            best_score=0.1,
            face_bbox=(10, 10, 90, 90),
            track_bbox=(0, 0, 120, 280),
            quality_metrics={"inter_eye_distance_px": 40, "capture_view": "center"},
            association_ambiguous=False,
        )
        assert ok1.status == "queued"
        assert rate_limited.status == "rate"
    finally:
        store.close()


def test_candidate_store_randomized_capture_stream_preserves_bounds_and_seeds(tmp_path: Path) -> None:
    rng = random.Random(314159)
    max_per_enc = 4
    max_total = 18
    store = CandidateFaceStore(
        tmp_path / "fuzz.sqlite",
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=0.5,
        max_captures=max_total,
        max_captures_per_encounter=max_per_enc,
    )
    try:
        base_vecs = {tid: _unit_vec(100 + tid) for tid in range(1, 6)}
        first_two_seeds: dict[str, list[str]] = {}
        ts = 1000.0
        for step in range(1, 90):
            ts += rng.choice([50.0, 200.0, 600.0, 1200.0])
            tid = rng.randint(1, 5)
            frame_idx = rng.choice([step, max(1, step - 1)])
            view = rng.choice(["center", "left", "right", "unknown"])
            ied = rng.choice([30, 40, 55, 70])
            store.record(
                run_id="r1",
                slot_id="A",
                camera_role="inside",
                track_id=tid,
                track_epoch_frame_index=100 + tid,
                frame_index=frame_idx,
                timestamp_ms=ts,
                embedding=base_vecs[tid],
                embedding_norm=20.0,
                aligned_face=_textured_face(step),
                pad_status="live",
                pad_live_score=0.99,
                decision_status="unknown",
                best_score=0.1,
                face_bbox=(10, 10, 90, 90),
                track_bbox=(0, 0, 120, 280),
                quality_metrics={"inter_eye_distance_px": ied, "capture_view": view},
                association_ambiguous=False,
            )
            for enc_id, samples in store._samples_by_encounter.items():
                assert len(samples) <= max_per_enc
                ids_now = [sample["capture_id"] for sample in samples]
                assert len(ids_now) == len(set(ids_now))
                if enc_id not in first_two_seeds and len(ids_now) >= 2:
                    first_two_seeds[enc_id] = ids_now[:2]
                elif enc_id in first_two_seeds and len(ids_now) >= 2:
                    assert ids_now[:2] == first_two_seeds[enc_id]
            if step % 20 == 0:
                store.flush()
                total_persisted = sum(len(s) for s in store._samples_by_encounter.values())
                assert total_persisted <= max_total

        store.flush()
        total_persisted = sum(len(s) for s in store._samples_by_encounter.values())
        assert total_persisted <= max_total
        for enc_id, samples in store._samples_by_encounter.items():
            assert len(samples) <= max_per_enc
            assert store._encounter_counts[enc_id] == len(samples)
    finally:
        store.close()
