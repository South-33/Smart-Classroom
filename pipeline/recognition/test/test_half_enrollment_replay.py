"""Candidate replay behavior; no human truth, live stores or model inference."""
import hashlib
import json
import math

import numpy as np

from pipeline.recognition.candidate_profiles import CAPTURE_CONTRACT
from pipeline.recognition.pilot_gallery_eval import replay_half_enrollment


def _row(index, angle, *, encounter=None, norm=25):
    vector = np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle))], dtype="<f4")
    return {"capture_id": str(index), "encounter_id": encounter or str(index), "embedding": vector.tobytes(),
            "embedding_dim": 2, "embedding_norm": norm, "backend_id": "test", "face_bbox_json": "[0,0,112,112]",
            "face_sha256": hashlib.sha256(str(index).encode()).hexdigest(),
            "quality_json": json.dumps({"aligned_laplacian_var": 80, "aligned_mean_luma": 110,
                "aligned_min_half_luma": 110, "aligned_max_half_luma": 110,
                "aligned_black_clip_ratio": 0, "aligned_white_clip_ratio": 0,
                "aligned_chroma_noise_ratio": 0, "inter_eye_distance_px": 45,
                "capture_view": "center", "capture_contract": CAPTURE_CONTRACT})}


def test_replay_competes_full_and_half_together_without_future_repair():
    seeds = {"full:known": [np.array([1., 0.])]}
    rows = [_row(0, 90), _row(1, 85), _row(2, 3)]
    predictions, kept, _ = replay_half_enrollment(rows, seeds)
    assert [p["group_id"] for p in predictions] == ["half:0", "half:0", "full:known"]
    future = rows + [_row(3, 40)]
    assert replay_half_enrollment(future, seeds)[0][:3] == predictions
    assert kept["half:0"] == [0, 1]
    assert np.array_equal(seeds["full:known"][0], [1., 0.])


def test_replay_defers_competing_identities_low_quality_and_track_contradictions():
    duplicate_seeds = {"full:a": [np.array([1., 0.])], "full:b": [np.array([1., 0.])]}
    predictions, kept, trace = replay_half_enrollment([_row(0, 0)], duplicate_seeds)
    assert predictions[0]["group_id"].startswith("unresolved:") and not kept
    assert trace[0]["reason"] == "ambiguous"
    seeds = {"full:a": [np.array([1., 0.])], "full:b": [np.array([0., 1.])]}
    rows = [_row(0, 0, encounter="track"), _row(1, 90, encounter="track"), _row(2, 90, norm=19)]
    predictions, kept, trace = replay_half_enrollment(rows, seeds)
    assert [x["reason"] for x in trace] == ["match", "track_contradiction", "quality"]
    assert kept == {"full:a": [0]}
    assert all(p["group_id"].startswith("unresolved:") for p in predictions[1:])


def test_replay_keeps_bounded_views_and_exposes_forced_contamination():
    rows = [_row(i, 0) for i in range(9)]
    predictions, kept, _ = replay_half_enrollment(rows, {})
    assert {p["group_id"] for p in predictions} == {"half:0"}
    assert len(kept["half:0"]) == 5
    rows = [_row(0, 0), _row(1, 90), _row(2, 90)]
    clean = replay_half_enrollment(rows, {})[0]
    poisoned = replay_half_enrollment(rows, {}, forced_admission=(1, "half:0"))[0]
    assert clean[0]["group_id"] != clean[1]["group_id"]
    assert {p["group_id"] for p in poisoned} == {"half:0"}
    assert replay_half_enrollment([], {}) == ([], {}, [])
