"""Frozen passage-candidate transfer evaluation on new physical worlds.

The evaluator intentionally accepts a candidate manifest instead of exposing
threshold flags. Once the candidate is frozen, transfer runs may change only
the world split, appearance cache, and declared observation-stress mode.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .crowded_harness import (
    Scene,
    _tracker_args,
    _wilson_upper,
    generate_crowded_detection_stream,
    generate_crowded_worlds,
    geometry_calibration,
    installed_research_cameras,
    passage_policy,
    run_crowded_world,
    score_crowded_results,
)
from .physical_harness import (
    calibrated_observation_stress_v1,
    calibrated_observation_stress_v2,
    modest_observation_stress,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_appearance_caches(paths: Sequence[Path]) -> tuple[np.ndarray, list[dict[str, Any]]]:
    arrays: list[np.ndarray] = []
    provenance: list[dict[str, Any]] = []
    for path in paths:
        payload = np.load(path)
        embeddings = np.asarray(payload["embeddings"], dtype=np.float32)
        if embeddings.ndim != 4 or embeddings.shape[1:] != (2, 5, 384):
            raise RuntimeError(f"unexpected appearance cache shape {embeddings.shape} for {path}")
        arrays.append(embeddings)
        provenance.append(
            {
                "path": str(path),
                "sha256": _sha256(path),
                "shape": list(embeddings.shape),
                "person_ids": (
                    [int(value) for value in payload["person_ids"]]
                    if "person_ids" in payload.files
                    else None
                ),
                "camera_ids": (
                    np.asarray(payload["camera_ids"], dtype=np.int16).tolist()
                    if "camera_ids" in payload.files
                    else None
                ),
            }
        )
    return np.concatenate(arrays, axis=0), provenance


def _direction_slice(score: dict[str, Any], direction: str) -> dict[str, Any]:
    matched = 0
    truth = 0
    false_events = 0
    wrong_actor = 0
    delays: list[float] = []
    for world in score["world_scores"]:
        for pair in world["matches"]:
            if pair["truth"]["direction"] != direction:
                continue
            matched += 1
            truth += 1
            delays.append(float(pair["event"]["timestamp_ms"]) - float(pair["truth"]["timestamp_ms"]))
        truth += sum(1 for item in world["misses"] if item["direction"] == direction)
        for event in world["false_events"]:
            if event["direction"] != direction:
                continue
            false_events += 1
            wrong_actor += int(bool(event.get("scorer_wrong_actor_pair")))
    predictions = matched + false_events
    precision = matched / max(1, predictions)
    recall = matched / max(1, truth)
    delay_array = np.asarray(delays, dtype=np.float64)
    return {
        "truth": truth,
        "matched": matched,
        "false_events": false_events,
        "wrong_actor_pair_events": wrong_actor,
        "precision": precision,
        "recall": recall,
        "false_event_wilson_upper95": (
            None if predictions == 0 else _wilson_upper(false_events, predictions)
        ),
        "capture_delay_ms": {
            "median": None if not len(delay_array) else float(np.quantile(delay_array, 0.5)),
            "p90": None if not len(delay_array) else float(np.quantile(delay_array, 0.9)),
            "p95": None if not len(delay_array) else float(np.quantile(delay_array, 0.95)),
        },
    }


def evaluate(
    *,
    candidate_path: Path,
    appearance_paths: Sequence[Path],
    split: str,
    count: int,
    config_path: Path,
    tracker_path: Path,
    observation_stress: str,
) -> dict[str, Any]:
    candidate = json.loads(candidate_path.read_text(encoding="utf-8-sig"))
    if not candidate.get("do_not_tune_on_transfer"):
        raise RuntimeError("candidate manifest is not marked frozen for transfer")
    embeddings, appearance_provenance = _load_appearance_caches(appearance_paths)
    if len(embeddings) < count * 2:
        raise RuntimeError(f"{count} worlds require {count * 2} appearance identities")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    cameras = installed_research_cameras()
    scene = Scene()
    calibration = geometry_calibration(cameras, scene)
    policy = passage_policy(config)
    tracker_args = _tracker_args(tracker_path)
    worlds = generate_crowded_worlds(count, split=split)
    if observation_stress == "ideal":
        stress_profile = None
    elif observation_stress == "modest":
        stress_profile = modest_observation_stress()
    elif observation_stress == "calibrated_v1":
        stress_profile = calibrated_observation_stress_v1()
    elif observation_stress == "calibrated_v2":
        stress_profile = calibrated_observation_stress_v2()
    else:
        raise ValueError(f"unsupported observation stress: {observation_stress}")

    local = candidate["local_appearance"]
    pairing = candidate["passage_pairing"]
    results: list[dict[str, Any]] = []
    stream_manifest: list[dict[str, Any]] = []
    for world_index, world in enumerate(worlds):
        if len(world.actors) != 2:
            raise RuntimeError("frozen transfer contract expects exactly two actors per crowd world")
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
            stress_profile=stress_profile,
        )
        stream_manifest.append(
            {
                "world_id": world.world_id,
                "seed": world.seed,
                "pattern": world.pattern,
                "digest_sha256": stream["digest_sha256"],
                "occlusion_drops": stream["occlusion_drops"],
                "stress_drops": stream.get("stress_drops", {}),
                "appearance_indices": [world_index * 2, world_index * 2 + 1],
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
                appearance_match_threshold=float(local["match_threshold"]),
                appearance_continuation_threshold=float(local["continuation_threshold"]),
                appearance_minimum_margin=float(local["minimum_margin"]),
                appearance_stitch_window_ms=float(local["stitch_window_ms"]),
                appearance_raw_trust_gap_ms=float(local["raw_trust_gap_ms"]),
                appearance_gallery_top_k=int(local["gallery_top_k"]),
                passage_appearance_match_threshold=float(pairing["match_threshold"]),
                passage_appearance_top_k=int(pairing["top_k"]),
                passage_appearance_weight=float(pairing["appearance_weight"]),
                passage_decision_delay_ms=float(pairing["decision_delay_ms"]),
                passage_reject_active_source=bool(pairing["reject_active_source"]),
            )
        )

    score = score_crowded_results(results)
    predictions = score["matched_events"] + score["false_events"]
    compact_score = {
        key: score[key]
        for key in (
            "worlds",
            "expected_events",
            "matched_events",
            "false_events",
            "precision",
            "recall",
            "f1",
            "wrong_actor_pair_events",
            "contaminated_endpoint_events",
            "negative_worlds",
            "negative_worlds_with_false_event",
            "negative_world_false_rate_wilson_upper95",
            "by_pattern",
        )
    }
    compact_score["false_event_wilson_upper95"] = (
        None if predictions == 0 else _wilson_upper(score["false_events"], predictions)
    )
    return {
        "schema_version": 1,
        "purpose": "frozen candidate transfer evaluation; no parameter tuning permitted",
        "candidate": {
            "path": str(candidate_path),
            "sha256": _sha256(candidate_path),
            "candidate_id": candidate["candidate_id"],
            "parameters": {
                "local_appearance": local,
                "passage_pairing": pairing,
            },
        },
        "split": {"name": split, "count": count, "base_seed": 20260906},
        "appearance_caches": appearance_provenance,
        "observation_stress": observation_stress,
        "score": compact_score,
        "by_direction": {
            "entry": _direction_slice(score, "entry"),
            "exit": _direction_slice(score, "exit"),
        },
        "streams": stream_manifest,
        "world_scores": score["world_scores"],
        "fidelity_limits": [
            "Market-1501 appearance identities are transfer data, not installed-camera certification footage.",
            "Crowd detector boxes are synthetic articulated-body observations with a deterministic person-occlusion proxy.",
            (
                "The calibrated observation profile is fitted to limited saved YOLO/tracker traces; it is development fidelity evidence, not installed-camera certification."
                if observation_stress in {"calibrated_v1", "calibrated_v2"}
                else (
                    "The modest stress envelope is not calibrated to production YOLO error rates."
                    if observation_stress == "modest"
                    else "Ideal crowd detector rows are not production-YOLO-equivalent observations."
                )
            ),
            "Inside installed-camera calibration remains approximate rather than a verified current intrinsic/extrinsic solution.",
            "Laptop execution does not qualify Jetson latency or resource use.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--appearance-npz", type=Path, action="append", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument(
        "--observation-stress",
        choices=("ideal", "modest", "calibrated_v1", "calibrated_v2"),
        default="ideal",
    )
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument(
        "--tracker",
        type=Path,
        default=Path("pipeline/src/smartcampus/person/sfsort.yaml"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(
        candidate_path=args.candidate,
        appearance_paths=args.appearance_npz,
        split=args.split,
        count=args.count,
        config_path=args.config,
        tracker_path=args.tracker,
        observation_stress=args.observation_stress,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"score": report["score"], "by_direction": report["by_direction"]}, indent=2))


if __name__ == "__main__":
    main()
