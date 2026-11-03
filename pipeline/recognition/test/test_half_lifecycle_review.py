from __future__ import annotations

import json
import math

import numpy as np

from pipeline.recognition.candidate_profiles import CAPTURE_CONTRACT
from pipeline.recognition.half_lifecycle_review import review_plan


def _row(index: int, angle: float, *, encounter: str) -> dict:
    vector = np.array(
        [math.cos(math.radians(angle)), math.sin(math.radians(angle))],
        dtype="<f4",
    )
    return {
        "capture_id": f"S{index:04d}",
        "encounter_id": encounter,
        "created_at": float(index),
        "capture_sequence": index,
        "run_id": "run-a",
        "slot_id": "A",
        "timestamp_ms": float(index * 1000),
        "embedding": vector.tobytes(),
        "embedding_dim": 2,
        "embedding_norm": 25.0,
        "backend_id": "test",
        "face_bbox_json": "[0,0,112,112]",
        "face_sha256": f"sha-{index}",
        "quality_json": json.dumps({
            "aligned_laplacian_var": 80,
            "aligned_mean_luma": 110,
            "aligned_min_half_luma": 110,
            "aligned_max_half_luma": 110,
            "aligned_black_clip_ratio": 0,
            "aligned_white_clip_ratio": 0,
            "aligned_chroma_noise_ratio": 0,
            "inter_eye_distance_px": 45,
            "capture_view": "center",
            "capture_contract": CAPTURE_CONTRACT,
        }),
    }


def test_review_plan_ranks_locked_low_score_profiles_and_cross_profile_risk() -> None:
    rows = [
        _row(1, 0, encounter="a-root"),
        _row(2, 2, encounter="a-root"),
        _row(3, 1, encounter="a-return"),
        _row(4, 15, encounter="b-root"),
        _row(5, 16, encounter="b-root"),
    ]
    lifecycle = {
        "half_profile_states": [
            {
                "profile_id": "half:0001",
                "state": "locked",
                "encounter_ids": ["a-root", "a-return"],
                "reference_capture_ids": ["S0001", "S0002"],
            },
            {
                "profile_id": "half:0002",
                "state": "provisional",
                "encounter_ids": ["b-root"],
                "reference_capture_ids": ["S0004", "S0005"],
            },
        ],
        "trace": [
            {
                "encounter_id": "a-root",
                "target": "half:0001",
                "created_here": True,
                "action": "create_provisional",
                "reason": "consistent_novel_capture_bundle",
                "strong": 2,
                "half_best": [],
                "full_best": [],
            },
            {
                "encounter_id": "a-return",
                "target": "half:0001",
                "created_here": False,
                "action": "lock_half",
                "reason": "independent_return_confirms_mature_profile",
                "strong": 1,
                "half_best": [["half:0001", 0.47]],
                "full_best": [],
            },
            {
                "encounter_id": "b-root",
                "target": "half:0002",
                "created_here": True,
                "action": "create_provisional",
                "reason": "consistent_novel_capture_bundle",
                "strong": 2,
                "half_best": [["half:0001", 0.2]],
                "full_best": [],
            },
        ],
    }

    plan = review_plan(rows, lifecycle)

    assert [profile["profile_id"] for profile in plan["profiles"]] == [
        "half:0001",
        "half:0002",
    ]
    assert plan["profiles"][0]["minimum_return_score"] == 0.47
    assert plan["profiles"][0]["representative_capture_ids"] == [
        "S0001",
        "S0003",
    ]
    assert plan["pair_risks"][0]["left_profile_id"] == "half:0001"
    assert plan["pair_risks"][0]["right_profile_id"] == "half:0002"
    assert plan["pair_risks"][0]["maximum_similarity"] > 0.9
    assert plan["pair_risks"][0]["physical_overlap"] is False
    assert plan["nearest_pair_risks"] == plan["pair_risks"]


def test_review_plan_marks_same_exposure_profiles_as_physically_different() -> None:
    left_first = _row(1, 0, encounter="left")
    left_last = _row(2, 2, encounter="left")
    right_first = _row(3, 90, encounter="right")
    right_last = _row(4, 92, encounter="right")
    left_first["timestamp_ms"] = 1000.0
    left_last["timestamp_ms"] = 3000.0
    right_first["timestamp_ms"] = 2000.0
    right_last["timestamp_ms"] = 4000.0
    lifecycle = {
        "half_profile_states": [
            {
                "profile_id": "half:0001",
                "state": "provisional",
                "encounter_ids": ["left"],
                "reference_capture_ids": ["S0001", "S0002"],
            },
            {
                "profile_id": "half:0002",
                "state": "provisional",
                "encounter_ids": ["right"],
                "reference_capture_ids": ["S0003", "S0004"],
            },
        ],
        "trace": [],
    }

    plan = review_plan(
        [left_first, left_last, right_first, right_last],
        lifecycle,
    )

    assert len(plan["pair_risks"]) == 1
    risk = plan["pair_risks"][0]
    assert risk["physical_overlap"] is True
    assert risk["overlap_examples"] == [
        {
            "left_encounter_id": "left",
            "right_encounter_id": "right",
            "run_id": "run-a",
            "slot_id": "A",
        }
    ]


def test_review_plan_surfaces_unresolved_near_miss_without_routing_it() -> None:
    rows = [
        _row(1, 0, encounter="root"),
        _row(2, 2, encounter="root"),
        _row(3, 4, encounter="near-miss"),
    ]
    lifecycle = {
        "half_profile_states": [
            {
                "profile_id": "half:0001",
                "state": "locked",
                "encounter_ids": ["root"],
                "reference_capture_ids": ["S0001", "S0002"],
            }
        ],
        "trace": [
            {
                "encounter_id": "root",
                "target": "half:0001",
                "created_here": True,
                "action": "create_provisional",
                "reason": "consistent_novel_capture_bundle",
                "strong": 2,
                "half_best": [],
                "full_best": [],
            },
            {
                "encounter_id": "near-miss",
                "target": None,
                "created_here": False,
                "action": "unresolved",
                "reason": "half_identity_gray_zone",
                "strong": 1,
                "half_best": [["half:0001", 0.61]],
                "full_best": [["registry:0000", 0.12]],
            },
        ],
    }

    plan = review_plan(rows, lifecycle)

    assert plan["unresolved_risks"] == [
        {
            "encounter_id": "near-miss",
            "reason": "half_identity_gray_zone",
            "strong": 1,
            "representative_capture_id": "S0003",
            "top_half_profile_id": "half:0001",
            "top_half_score": 0.61,
            "half_best": [("half:0001", 0.61)],
            "full_best": [("registry:0000", 0.12)],
        }
    ]
