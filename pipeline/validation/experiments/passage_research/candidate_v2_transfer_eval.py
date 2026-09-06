"""Frozen V2 passage-candidate transfer on synthetic crowded worlds.

V2 deliberately does not reuse the V1 camera-local PersonViT identity layer.
Raw production SFSORT IDs define local endpoint continuity.  PersonViT remains
pair-specific correspondence evidence, with a longer bounded source history.
The transition detector below implements the frozen one-second state-specific
endpoint envelopes from ``candidate_rawtrack_envelope_history_v2.json``.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from smartcampus.passage.logic import HandoffZone, PassagePolicy
from smartcampus.passage.v30 import EndpointEnvelopeTransitionDetector

from .candidate_transfer_eval import _direction_slice
from .crowded_harness import (
    _wilson_upper,
    _tracker_args,
    generate_crowded_detection_stream,
    generate_crowded_worlds,
    geometry_calibration,
    installed_research_cameras,
    passage_policy,
    run_crowded_world,
    score_crowded_results,
)
from .physical_harness import Scene, calibrated_observation_stress_v2


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()




def _load_identity_slice(path: Path, *, start: int, stop_inclusive: int) -> tuple[np.ndarray, dict[str, Any]]:
    payload = np.load(path)
    embeddings = np.asarray(payload["embeddings"], dtype=np.float32)
    if (
        embeddings.ndim != 4
        or embeddings.shape[1] != 2
        or embeddings.shape[2] < 2
        or embeddings.shape[3] != 384
    ):
        raise RuntimeError(f"unexpected appearance cache shape {embeddings.shape}")
    selected = embeddings[start : stop_inclusive + 1]
    if len(selected) != stop_inclusive - start + 1:
        raise RuntimeError("appearance identity slice is incomplete")
    ids = None
    if "ids" in payload.files:
        ids = [str(value) for value in payload["ids"][start : stop_inclusive + 1]]
    elif "person_ids" in payload.files:
        ids = [int(value) for value in payload["person_ids"][start : stop_inclusive + 1]]
    return selected, {
        "path": str(path),
        "sha256": _sha256(path),
        "source_shape": list(embeddings.shape),
        "slice": [start, stop_inclusive],
        "selected_shape": list(selected.shape),
        "ids": ids,
    }


def _policy_from_candidate(base: PassagePolicy, candidate: Mapping[str, Any]) -> PassagePolicy:
    pairing = candidate["passage_pairing"]
    return dataclasses.replace(
        base,
        minimum_transition_ms=float(pairing["minimum_transition_ms"]),
        maximum_transition_ms=float(pairing["maximum_transition_ms"]),
        maximum_lateral_delta=float(pairing["maximum_lateral_delta"]),
        minimum_confidence=float(pairing["minimum_confidence"]),
        pending_ttl_ms=float(pairing["pending_ttl_ms"]),
    )


def _transition_from_candidate(
    candidate: Mapping[str, Any],
    *,
    fallback_zones: Mapping[str, HandoffZone] | None = None,
) -> EndpointEnvelopeTransitionDetector:
    endpoint = candidate["endpoint_detector"]
    emerge = endpoint["emerge_any_role"]
    inside = endpoint["inside_approach"]
    outside = endpoint["outside_approach"]
    return EndpointEnvelopeTransitionDetector(
        history_window_ms=float(endpoint["history_window_ms"]),
        missing_after_ms=float(endpoint["missing_after_ms"]),
        minimum_observations=int(endpoint["minimum_observations"]),
        emerge_min_height=float(emerge["minimum_max_box_height"]),
        emerge_min_foot_y=float(emerge["minimum_max_foot_y"]),
        inside_approach_min_height=float(inside["minimum_max_box_height"]),
        inside_approach_min_foot_y=float(inside["minimum_max_foot_y"]),
        inside_approach_min_box_aspect_ratio=float(
            inside.get("minimum_max_box_aspect_ratio", 0.0)
        ),
        inside_approach_min_last_box_aspect_ratio=float(
            inside.get("minimum_last_box_aspect_ratio", 0.0)
        ),
        outside_approach_min_height=float(outside["minimum_max_box_height"]),
        outside_approach_min_foot_y=float(outside["minimum_max_foot_y"]),
        outside_approach_min_center_x=float(outside["minimum_max_center_x"]),
        fallback_zones=fallback_zones,
    )


def evaluate(
    *,
    candidate_path: Path,
    transfer_plan_path: Path,
    config_path: Path,
    tracker_path: Path,
) -> dict[str, Any]:
    candidate = json.loads(candidate_path.read_text(encoding="utf-8-sig"))
    plan = json.loads(transfer_plan_path.read_text(encoding="utf-8-sig"))
    if not candidate.get("do_not_tune_on_transfer"):
        raise RuntimeError("candidate is not frozen for transfer")
    if str(plan["candidate"]["candidate_id"]) != str(candidate["candidate_id"]):
        raise RuntimeError("transfer plan candidate mismatch")

    appearance_plan = plan["appearance_cache"]
    start, stop = [int(value) for value in appearance_plan["identity_indices"]]
    embeddings, appearance_provenance = _load_identity_slice(
        Path(appearance_plan["path"]), start=start, stop_inclusive=stop
    )
    crowded_plan = plan["crowded"]
    count = int(crowded_plan["count"])
    if len(embeddings) < count * 2:
        raise RuntimeError(f"{count} crowded worlds require {count * 2} identities")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    cameras = installed_research_cameras()
    scene = Scene()
    calibration = geometry_calibration(cameras, scene)
    policy = _policy_from_candidate(passage_policy(config), candidate)
    tracker_args = _tracker_args(tracker_path)
    split = str(crowded_plan["split"])
    worlds = generate_crowded_worlds(count, split=split)
    stress = calibrated_observation_stress_v2()
    pairing = candidate["passage_pairing"]
    appearance = candidate["appearance_gallery"]

    results: list[dict[str, Any]] = []
    stream_manifest: list[dict[str, Any]] = []
    for world_index, world in enumerate(worlds):
        bank = {
            actor.actor_id: {
                "outside": embeddings[world_index * 2 + actor_index, 0],
                "inside": embeddings[world_index * 2 + actor_index, 1],
            }
            for actor_index, actor in enumerate(world.actors)
        }
        stream = generate_crowded_detection_stream(
            world,
            cameras=cameras,
            scene=scene,
            stress_profile=stress,
        )
        stream_manifest.append(
            {
                "world_id": world.world_id,
                "digest_sha256": stream["digest_sha256"],
                "max_simultaneous_detections": stream["max_simultaneous_detections"],
                "occlusion_drops": stream["occlusion_drops"],
                "stress": stream.get("stress"),
            }
        )
        results.append(
            run_crowded_world(
                world,
                cameras=cameras,
                zones=calibration.zones,
                doorway_lines=None,
                policy=policy,
                tracker_args=tracker_args,
                detection_stream=stream,
                synthetic_appearance_bank=bank,
                stabilize_local_appearance=False,
                transition_detector=_transition_from_candidate(candidate),
                passage_appearance_match_threshold=float(pairing["personvit_match_threshold"]),
                passage_appearance_top_k=int(pairing["personvit_top_k"]),
                passage_appearance_weight=float(pairing["appearance_weight"]),
                # Synthetic worlds are shorter than the frozen 10-second source
                # history.  A large size cap therefore implements the same
                # bounded-history semantics without evicting in-world samples.
                passage_appearance_gallery_size=1000,
                passage_appearance_novelty_similarity=float(appearance["novelty_similarity"]),
                passage_decision_delay_ms=float(pairing["decision_delay_ms"]),
                passage_reject_active_source=bool(pairing["reject_active_source"]),
            )
        )

    score = score_crowded_results(results)
    predictions = score["matched_events"] + score["false_events"]
    false_upper = None if predictions == 0 else _wilson_upper(score["false_events"], predictions)
    compact_score = {
        key: value
        for key, value in score.items()
        if key != "world_scores"
    }
    compact_score["false_event_wilson_upper95"] = false_upper
    checks = {
        "recall": compact_score["recall"] >= float(crowded_plan["required_recall"]),
        "precision": compact_score["precision"] >= float(crowded_plan["required_precision"]),
        "wrong_actor_pairs": compact_score["wrong_actor_pair_events"]
        == int(crowded_plan["required_wrong_actor_pairs"]),
        "false_event_wilson_upper95": false_upper is not None
        and false_upper <= float(crowded_plan["required_false_event_wilson_upper95"]),
    }
    return {
        "schema_version": 1,
        "purpose": "frozen V2 synthetic crowded transfer; no candidate tuning permitted",
        "candidate": {
            "path": str(candidate_path),
            "sha256": _sha256(candidate_path),
            "candidate_id": candidate["candidate_id"],
            "parameters": candidate,
        },
        "transfer_plan": {
            "path": str(transfer_plan_path),
            "sha256": _sha256(transfer_plan_path),
        },
        "appearance_cache": appearance_provenance,
        "split": {"name": split, "count": count, "base_seed": 20260906},
        "observation_stress": "calibrated_v2",
        "score": compact_score,
        "by_direction": {
            "entry": _direction_slice(score, "entry"),
            "exit": _direction_slice(score, "exit"),
        },
        "acceptance_checks": checks,
        "pass": all(checks.values()),
        "streams": stream_manifest,
        "world_scores": score["world_scores"],
        "fidelity_limits": [
            "This is a synthetic checkpoint after V2 was designed from Sep-4 real development data.",
            "iLIDS PersonViT embeddings are measured appearance transfer data, not installed-camera certification.",
            "The calibrated observation profile approximates limited real detector/tracker traces.",
            "Synthetic worlds are shorter than the ten-second source appearance-history bound.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--candidate",
        type=Path,
        default=Path("output/experiments/passage_research/candidate_rawtrack_envelope_history_v2.json"),
    )
    parser.add_argument(
        "--plan",
        type=Path,
        default=Path("output/experiments/passage_research/candidate_v2_synthetic_transfer_plan.json"),
    )
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument(
        "--tracker",
        type=Path,
        default=Path("pipeline/src/smartcampus/person/sfsort.yaml"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/experiments/passage_research/candidate_v2_crowded_transfer_96.json"),
    )
    args = parser.parse_args()
    report = evaluate(
        candidate_path=args.candidate,
        transfer_plan_path=args.plan,
        config_path=args.config,
        tracker_path=args.tracker,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "score": report["score"],
                "by_direction": report["by_direction"],
                "acceptance_checks": report["acceptance_checks"],
                "pass": report["pass"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
