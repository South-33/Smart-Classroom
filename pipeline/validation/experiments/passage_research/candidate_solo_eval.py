"""Frozen finalist evaluation on solo crossings or solo noncrossings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Literal, Sequence, cast

from .candidate_transfer_eval import _direction_slice, _load_appearance_caches, _sha256
from .crowded_harness import (
    CrowdPattern,
    CrowdedWorld,
    Scene,
    _tracker_args,
    _wilson_upper,
    generate_crowded_detection_stream,
    geometry_calibration,
    installed_research_cameras,
    run_crowded_world,
    score_crowded_results,
)
from .physical_harness import (
    calibrated_observation_stress_v1,
    calibrated_observation_stress_v2,
    generate_worlds,
    modest_observation_stress,
)
from .research_candidate_profile import (
    base_policy_for_candidate,
    crowded_runtime_kwargs,
    load_research_candidate,
    policy_from_candidate,
)


SliceMode = Literal["crossings", "noncrossings"]


def _solo_worlds(*, count: int, split: str, mode: SliceMode) -> list[CrowdedWorld]:
    wanted = {"entry", "exit"} if mode == "crossings" else {
        "hall_passby",
        "hall_retreat",
        "inside_passby",
    }
    # The physical generator cycles 2 crossing and 3 noncrossing scenarios in
    # every five worlds. Generate just enough deterministic source worlds and
    # retain the requested slice without changing their individual seeds.
    source_count = ((count * 5 + len(wanted) - 1) // len(wanted)) + 5
    selected = [
        world
        for world in generate_worlds(source_count, split=split)
        if world.actor.scenario in wanted
    ][:count]
    if len(selected) != count:
        raise RuntimeError(f"could only build {len(selected)} {mode} worlds, expected {count}")
    return [
        CrowdedWorld(
            world_id=world.world_id,
            split=world.split,
            seed=world.seed,
            pattern=cast(CrowdPattern, f"solo_{world.actor.scenario}"),
            actors=(world.actor,),
        )
        for world in selected
    ]


def evaluate_solo(
    *,
    candidate_path: Path,
    appearance_paths: Sequence[Path],
    appearance_offset: int,
    split: str,
    count: int,
    mode: SliceMode,
    config_path: Path,
    tracker_path: Path,
    observation_stress: str,
) -> dict[str, Any]:
    candidate, candidate_provenance = load_research_candidate(
        candidate_path,
        require_frozen=True,
    )
    embeddings, appearance_provenance = _load_appearance_caches(appearance_paths)
    if appearance_offset < 0 or appearance_offset + count > len(embeddings):
        raise RuntimeError("appearance offset/count exceed available transfer identities")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    cameras = installed_research_cameras()
    scene = Scene()
    calibration = geometry_calibration(cameras, scene)
    policy = policy_from_candidate(base_policy_for_candidate(config, candidate), candidate)
    tracker_args = _tracker_args(tracker_path)
    worlds = _solo_worlds(count=count, split=split, mode=mode)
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
    results: list[dict[str, Any]] = []
    streams: list[dict[str, Any]] = []
    duration_seconds = 0.0
    for world_index, world in enumerate(worlds):
        actor = world.actors[0]
        identity_index = appearance_offset + world_index
        bank = {
            actor.actor_id: {
                "outside": embeddings[identity_index, 0],
                "inside": embeddings[identity_index, 1],
            }
        }
        stream = generate_crowded_detection_stream(
            world,
            cameras=cameras,
            scene=scene,
            stress_profile=stress_profile,
        )
        duration_seconds += len(stream["frames"]) / float(stream["fps"])
        streams.append(
            {
                "world_id": world.world_id,
                "seed": world.seed,
                "scenario": actor.scenario,
                "digest_sha256": stream["digest_sha256"],
                "appearance_index": identity_index,
                "stress_drops": stream.get("stress_drops", {}),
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
                **crowded_runtime_kwargs(
                    candidate,
                    fallback_zones=calibration.zones,
                ),
            )
        )

    score = score_crowded_results(results)
    predictions = score["matched_events"] + score["false_events"]
    compact = {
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
    compact["false_event_wilson_upper95"] = (
        None if predictions == 0 else _wilson_upper(score["false_events"], predictions)
    )
    hours = duration_seconds / 3600.0
    return {
        "schema_version": 1,
        "purpose": f"frozen finalist solo {mode} evaluation; no tuning permitted",
        "candidate": {
            "path": str(candidate_path),
            "sha256": _sha256(candidate_path),
            "candidate_id": candidate["candidate_id"],
            "profile_provenance": candidate_provenance,
        },
        "slice": {
            "mode": mode,
            "split": split,
            "count": count,
            "appearance_offset": appearance_offset,
        },
        "appearance_caches": appearance_provenance,
        "observation_stress": observation_stress,
        "score": compact,
        "by_direction": {
            "entry": _direction_slice(score, "entry"),
            "exit": _direction_slice(score, "exit"),
        },
        "negative_exposure": {
            "camera_pair_hours": hours if mode == "noncrossings" else 0.0,
            "false_events_per_camera_pair_hour": (
                None if mode != "noncrossings" or hours <= 0 else score["false_events"] / hours
            ),
        },
        "streams": streams,
        "world_scores": score["world_scores"],
        "fidelity_limits": [
            "Solo motion is synthetic articulated geometry, not recorded installed-camera motion.",
            "Market-1501 appearance is transfer evidence, not site-specific identity evidence.",
            (
                "Detector observations use a limited real-trace-calibrated development profile, not production-YOLO-equivalent certification."
                if observation_stress in {"calibrated_v1", "calibrated_v2"}
                else "Detector observations remain ideal or fixed uncalibrated stress, not production-YOLO-equivalent."
            ),
            "Current inside-camera calibration remains approximate.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--appearance-npz", type=Path, action="append", required=True)
    parser.add_argument("--appearance-offset", type=int, default=0)
    parser.add_argument("--split", required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--mode", choices=("crossings", "noncrossings"), required=True)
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
    report = evaluate_solo(
        candidate_path=args.candidate,
        appearance_paths=args.appearance_npz,
        appearance_offset=args.appearance_offset,
        split=args.split,
        count=args.count,
        mode=args.mode,
        config_path=args.config,
        tracker_path=args.tracker,
        observation_stress=args.observation_stress,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"score": report["score"], "by_direction": report["by_direction"], "negative_exposure": report["negative_exposure"]}, indent=2))


if __name__ == "__main__":
    main()
