from __future__ import annotations

import json
import numpy as np

from pipeline.recognition.candidate_profiles import CAPTURE_CONTRACT
from pipeline.recognition.half_lifecycle import (
    DEFAULT_CANDIDATE_PATH,
    StagedRules,
    _ReferenceGroups,
    retention_evidence_encounters,
    route_half_lifecycle,
    rules_from_candidate,
)


def _row(
    encounter_id: str,
    capture_id: str,
    seq: int,
    created_at: float,
    vec: np.ndarray,
    *,
    view: str = "center",
    blur: float = 150.0,
    face_bbox: list[float] | None = None,
    person_bbox: list[float] | None = None,
) -> dict[str, object]:
    v = np.asarray(vec, dtype="<f4")
    v = v / np.linalg.norm(v)
    quality: dict[str, object] = {
        "capture_contract": CAPTURE_CONTRACT,
        "face_confidence": 0.99,
        "min_face_side_px": 120.0,
        "inter_eye_distance_px": 45.0,
        "aligned_laplacian_var": blur,
        "aligned_mean_luma": 135.0,
        "aligned_min_half_luma": 110.0,
        "aligned_max_half_luma": 160.0,
        "aligned_black_clip_ratio": 0.0,
        "aligned_white_clip_ratio": 0.0,
        "aligned_chroma_noise_ratio": 1.0,
        "edge_touch_ratio": 0.0,
        "capture_view": view,
    }
    if person_bbox is not None:
        quality["person_bbox"] = person_bbox
    return {
        "encounter_id": encounter_id,
        "capture_id": capture_id,
        "capture_sequence": seq,
        "created_at": created_at,
        "backend_id": "adaface:v1",
        "embedding_dim": len(v),
        "embedding": v.tobytes(),
        "embedding_norm": 25.0,
        "quality_json": json.dumps(quality),
        "face_bbox_json": json.dumps(face_bbox or [100.0, 100.0, 220.0, 220.0]),
    }


def _naive_top_two(matrices: dict[str, np.ndarray], query: np.ndarray) -> list[tuple[str, float]]:
    ranked = [
        (key, float((query @ mat.T).max()))
        for key, mat in matrices.items()
    ]
    ranked.sort(key=lambda item: (-item[1], item[0]))
    return ranked[:2]


def test_reference_groups_matches_naive_exact_under_random_mutations_and_ties() -> None:
    rng = np.random.default_rng(2026)
    groups = _ReferenceGroups()
    naive: dict[str, np.ndarray] = {}
    dim = 16

    base_vecs = [rng.standard_normal(dim).astype(np.float32) for _ in range(6)]
    base_vecs = [v / np.linalg.norm(v) for v in base_vecs]

    for step in range(80):
        key = f"k{int(rng.integers(0, 18)):02d}"
        width = int(rng.choice([1, 2, 3, 4]))
        if step % 5 == 0:
            mat = np.stack([base_vecs[int(rng.integers(0, len(base_vecs)))] for _ in range(width)])
        else:
            mat = rng.standard_normal((width, dim)).astype(np.float32)
            mat /= np.linalg.norm(mat, axis=1, keepdims=True)
        groups.set(key, mat)
        naive[key] = mat

        q_len = int(rng.integers(1, 4))
        query = np.stack([base_vecs[int(rng.integers(0, len(base_vecs)))] for _ in range(q_len)])
        got = groups.top_two(query)
        expected = _naive_top_two(naive, query)
        assert [k for k, _ in got] == [k for k, _ in expected]
        for (_, g_score), (_, e_score) in zip(got, expected, strict=True):
            assert abs(g_score - e_score) <= 1e-6


def test_retention_protects_equal_timestamp_locks_and_provisional_view_enrichment() -> None:
    _, rules = rules_from_candidate(DEFAULT_CANDIDATE_PATH)

    v1 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    equal_time_rows = [
        _row("e1", "c1", 1, 100.0, v1),
        _row("e1", "c2", 2, 100.0, v1),
        _row("e1", "c3", 3, 100.0, v1),
        _row("e2", "c4", 1, 100.0, v1),
    ]
    routed = route_half_lifecycle([equal_time_rows], {}, rules=rules)
    protected = retention_evidence_encounters(equal_time_rows, rules=rules)
    assert {"e1", "e2"} <= protected
    replayed = route_half_lifecycle(
        [[r for r in equal_time_rows if r["encounter_id"] in protected]],
        {},
        rules=rules,
    )
    assert replayed["half_profile_states"] == routed["half_profile_states"]

    s = float(np.sqrt(1.0 - 0.65**2))
    vp1 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    vm2 = np.array([0.65, s, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    ve3 = np.array([0.65, -s, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    enrichment_rows = [
        _row("p1", "c1", 1, 10.0, vp1, view="center", blur=150.0),
        _row("p1", "c2", 2, 10.1, vp1, view="center", blur=150.0),
        _row("m2", "c3", 1, 20.0, vm2, view="center", blur=150.0),
        _row("m2", "c4", 2, 20.1, vm2, view="center", blur=150.0),
        _row("m2", "c5", 3, 20.2, vm2, view="center", blur=150.0),
        _row("e3", "c6", 1, 30.0, ve3, view="left", blur=400.0),
    ]
    routed_enrich = route_half_lifecycle([enrichment_rows], {}, rules=rules)
    protected_enrich = retention_evidence_encounters(enrichment_rows, rules=rules)
    assert {"p1", "m2", "e3"} <= protected_enrich
    replayed_enrich = route_half_lifecycle(
        [[r for r in enrichment_rows if r["encounter_id"] in protected_enrich]],
        {},
        rules=rules,
    )
    assert replayed_enrich["half_profile_states"] == routed_enrich["half_profile_states"]


def test_half_consensus_rescue_respects_full_rival_even_when_margin_is_zero() -> None:
    rules = StagedRules(
        full_match=0.90,
        provisional_match=0.80,
        mature_match=0.80,
        locked_match=0.80,
        margin=0.0,
        novelty_ceiling=0.70,
        norm_floor=20.0,
        consistency=0.60,
        provisional_creation_min=2,
        mature_min=3,
        provisional_consensus_min_strong=2,
        provisional_consensus_peak=0.50,
        provisional_consensus_per_crop=0.50,
    )
    v_full = np.array([0.65, np.sqrt(1.0 - 0.65**2), 0.0, 0.0], dtype=np.float32)
    v_half = np.array([0.55, 0.0, np.sqrt(1.0 - 0.55**2), 0.0], dtype=np.float32)
    v_query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    rows = [
        _row("e1", "c1", 1, 10.0, v_half),
        _row("e1", "c2", 2, 10.1, v_half),
        _row("e2", "c3", 1, 20.0, v_query),
        _row("e2", "c4", 2, 20.1, v_query),
    ]
    routed = route_half_lifecycle([rows], {"registry:0000": [v_full]}, rules=rules)
    e2_trace = routed["trace"][1]
    assert e2_trace["action"] != "match_provisional"
    assert e2_trace["target"] != "half:0001"


def test_randomized_lifecycle_invariants_retention_cache_order_and_anchoring() -> None:
    _, rules = rules_from_candidate(DEFAULT_CANDIDATE_PATH)
    rng = np.random.default_rng(777)
    dim = 8
    cache: dict[bytes, tuple[tuple[str, float], ...]] = {}

    for _ in range(80):
        n_people = int(rng.integers(2, 6))
        people = [rng.standard_normal(dim).astype(np.float32) for _ in range(n_people)]
        people = [p / np.linalg.norm(p) for p in people]
        n_full = int(rng.integers(0, 3))
        full_refs = {f"registry:{i:04d}": [people[i]] for i in range(min(n_full, n_people))}

        rows = []
        cap_to_enc: dict[str, str] = {}
        cap_to_vec: dict[str, np.ndarray] = {}
        for e in range(int(rng.integers(5, 16))):
            person = people[int(rng.integers(0, n_people))]
            t = float(int(rng.integers(0, 5)) * 10.0)
            enc_id = f"e{e:02d}"
            for c in range(int(rng.integers(1, 5))):
                v = person + float(rng.choice([0.05, 0.25, 0.55])) * rng.standard_normal(dim).astype(np.float32)
                v /= np.linalg.norm(v)
                cid = f"c{e:02d}_{c}"
                cap_to_enc[cid] = enc_id
                cap_to_vec[cid] = v
                rows.append(
                    _row(
                        enc_id,
                        cid,
                        c,
                        t,
                        v,
                        view=str(rng.choice(["center", "left", "right"])),
                        blur=float(rng.uniform(50.0, 500.0)),
                    )
                )

        routed = route_half_lifecycle([rows], full_refs, rules=rules)

        shuffled = list(rows)
        rng.shuffle(shuffled)
        routed_shuffled = route_half_lifecycle([shuffled], full_refs, rules=rules)
        assert routed_shuffled["half_profile_states"] == routed["half_profile_states"]
        assert routed_shuffled["trace"] == routed["trace"]

        routed_cached = route_half_lifecycle([rows], full_refs, rules=rules, rank_cache=cache)
        assert routed_cached["half_profile_states"] == routed["half_profile_states"]
        assert routed_cached["trace"] == routed["trace"]

        protected = retention_evidence_encounters(rows, rules=rules)
        for prof in routed["half_profile_states"]:
            if prof["state"] == "locked":
                for cid in prof["reference_capture_ids"]:
                    assert cap_to_enc[cid] in protected
                founding_enc = prof["encounter_ids"][0]
                founding_vecs = [
                    cap_to_vec[cid]
                    for cid in prof["reference_capture_ids"]
                    if cap_to_enc[cid] == founding_enc
                ]
                assert founding_vecs
                founding_mat = np.stack(founding_vecs)
                for cid in prof["reference_capture_ids"]:
                    if cap_to_enc[cid] != founding_enc:
                        sim = float((cap_to_vec[cid].reshape(1, -1) @ founding_mat.T).max())
                        assert sim >= float(rules.locked_view_root_anchor_floor) - 1e-6
