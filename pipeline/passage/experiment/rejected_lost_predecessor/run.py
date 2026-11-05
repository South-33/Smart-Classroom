"""Synthetic-only gate for TrackTrack rejected lost-predecessor diagnostics.

TrackTrack assignment remains frozen. This experiment only asks whether the
diagnostic sidecar on a newly created local track identifies its physical
same-camera predecessor precisely enough to justify Passage continuity routing.
Synthetic actor IDs are scorer-only and never enter the gate.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import argparse
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

from pipeline.passage.training.curriculum import CurriculumCounts, build_curriculum
from pipeline.passage.training.resource_policy import (
    exclusive_heavy_job,
    initialize_cpu_worker,
    recommended_dataset_workers,
)
from pipeline.passage.training.scene_crossing import _apply_source_fps_domain_randomization
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import samples_for_world
from pipeline.passage.training import synthetic as synthetic_runtime
from pipeline.passage.training.worlds import _tracker_args
from pipeline.tracking.native_tracktrack import NativeTrackTrack


ROOT = Path(__file__).resolve().parents[4]
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/rejected-lost-predecessor-v1-freeze-20261105.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/rejected-lost-predecessor-v1-result-20261105.json"
TRACKER_PATH = ROOT / "pipeline/tracking/tracktrack.yaml"

PROTOCOL = {
    "parity_seed": 2026122920,
    "parity_worlds": 8,
    "calibration_seed": 2026122921,
    "independent_dev_seed": 2026122922,
    "calibration_worlds": 24,
    "independent_dev_worlds": 48,
    "source_fps": [15.0, 20.0, 30.0],
    "eligible_max_age_ms": 2_000.0,
    "min_dev_precision": 0.99,
    "min_dev_coverage": 0.15,
    "min_dev_correct_links": 8,
    "max_dev_wrong_links": 1,
    "min_sequential_exit_correct_links": 2,
    "max_sequential_control_wrong_links": 0,
}

SOURCE_PATHS = (
    "pipeline/tracking/native_tracktrack.cpp",
    "pipeline/tracking/native_tracktrack.py",
    "pipeline/tracking/tracktrack.yaml",
    "pipeline/passage/training/crowded_worlds.py",
    "pipeline/passage/training/crowd_motion.py",
    "pipeline/passage/training/curriculum.py",
    "pipeline/passage/training/scene_crossing.py",
    "pipeline/passage/training/synthetic.py",
    "pipeline/passage/training/train.py",
    "pipeline/passage/training/worlds.py",
)


@dataclass(frozen=True, slots=True)
class TrackBirth:
    slot_id: str
    camera_role: str
    track_id: int
    timestamp_ms: float
    actor: str | None
    predecessor_track_id: int | None
    predecessor_cost: float | None
    predecessor_margin: float | None
    predecessor_reciprocal: bool | None


@dataclass(frozen=True, slots=True)
class Gate:
    max_cost: float
    min_margin: float

    def as_dict(self) -> dict[str, float | bool]:
        return {
            "require_reciprocal": True,
            "max_cost": float(self.max_cost),
            "min_margin": float(self.min_margin),
        }


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _actor(label: Mapping[str, Any]) -> str | None:
    values = label.get("actor_ids")
    if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
        unique = sorted({str(value) for value in values if value is not None})
        return unique[0] if len(unique) == 1 else None
    value = label.get("actor_id")
    return None if value is None else str(value)


def _items(prefix: str, *, seed: int, count: int) -> list[Any]:
    counts = CurriculumCounts(
        ordinary=0,
        crowded=0,
        mirrored_crowded=0,
        reverse_edge_negative=0,
        slow_out_and_back=0,
        archive_failure_per_pattern=0,
        near_jamb_transfer=0,
        inside_edge_entry_transfer=0,
        multi_crossing=0,
        continuous_stream=0,
        local_multiplicity=0,
        handoff_robustness=0,
        dense_crowd=int(count),
        tangential_edge_transfer=0,
    )
    items = build_curriculum(
        split=f"rejected-lost-predecessor-{prefix}",
        counts=counts,
        base_seed=int(seed),
    )
    return [
        _apply_source_fps_domain_randomization(item, PROTOCOL["source_fps"])
        for item in items
    ]


def _sample_build(item: Any, *, native: bool) -> Any:
    if not native:
        return samples_for_world(item, retain_scorer_labels=True, include_pose=False)

    # The shared synthetic replay intentionally defaults to the Python
    # TrackTrack reference. This experiment needs the accepted native core
    # because the rejected-predecessor sidecar is diagnostic-only native
    # metadata. Rebind only this worker process; tracker assignment remains
    # exact-parity with the Python reference and production configuration is
    # unchanged.
    resetter = NativeTrackTrack(_tracker_args(TRACKER_PATH))
    try:
        resetter.reset()
    finally:
        resetter.close()
    reference_tracker = synthetic_runtime.TRACKTRACK
    synthetic_runtime.TRACKTRACK = NativeTrackTrack
    try:
        return samples_for_world(item, retain_scorer_labels=True, include_pose=False)
    finally:
        synthetic_runtime.TRACKTRACK = reference_tracker


def _parity_signature(build: Any) -> tuple[Any, ...]:
    if build.tape is None:
        raise RuntimeError("predecessor parity world did not retain runtime tape")
    observations = tuple(
        (
            str(row["slot_id"]),
            str(row["camera_role"]),
            int(row["local_track_id"]),
            float(row["timestamp_ms"]),
            int(row["frame_index"]),
            tuple(int(value) for value in row["bbox"]),
            tuple(int(value) for value in row["frame_size"]),
            float(row["detection_confidence"]),
        )
        for row in build.tape.observations
    )
    labels = tuple(
        json.dumps(dict(row), sort_keys=True, separators=(",", ":"))
        for row in build.scorer_labels
    )
    return (
        observations,
        tuple(build.tape.boundaries),
        frozenset(build.tape.censored_births),
        tuple(build.tape.camera_samples),
        labels,
    )


def _native_reference_parity() -> dict[str, Any]:
    items = _items(
        "native-reference-parity",
        seed=int(PROTOCOL["parity_seed"]),
        count=int(PROTOCOL["parity_worlds"]),
    )
    hint_observations = 0
    for item in items:
        reference = _sample_build(item, native=False)
        native = _sample_build(item, native=True)
        if _parity_signature(reference) != _parity_signature(native):
            raise RuntimeError(
                f"native/reference predecessor parity failed: {item.world.world_id}"
            )
        if native.tape is None:
            raise RuntimeError("native predecessor parity tape disappeared")
        hint_observations += sum(
            (row.get("association") or {}).get("birth_predecessor_track_id")
            is not None
            for row in native.tape.observations
        )
    if hint_observations <= 0:
        raise RuntimeError("native parity worlds did not exercise predecessor diagnostics")
    return {
        "worlds": len(items),
        "exact_observation_lifecycle_and_scorer_parity": True,
        "predecessor_hint_observations": int(hint_observations),
    }


def _world_rows(item: Any) -> dict[str, Any]:
    build = _sample_build(item, native=True)
    if build.tape is None:
        raise RuntimeError("predecessor probe world did not retain runtime tape")
    if len(build.tape.observations) != len(build.scorer_labels):
        raise RuntimeError("runtime/scorer observation alignment changed")

    observations = list(build.tape.observations)
    labels = list(build.scorer_labels)
    actor_by_observation: dict[tuple[str, int, int], str | None] = {}
    for observation, label in zip(observations, labels, strict=True):
        key = (
            str(observation["slot_id"]),
            int(observation["local_track_id"]),
            int(observation["frame_index"]),
        )
        actor_by_observation[key] = _actor(label)

    by_track: dict[tuple[str, str, int], list[tuple[Mapping[str, Any], str | None]]] = defaultdict(list)
    for observation in observations:
        key = (
            str(observation["slot_id"]),
            str(observation["camera_role"]),
            int(observation["local_track_id"]),
        )
        actor = actor_by_observation[
            (key[0], key[2], int(observation["frame_index"]))
        ]
        by_track[key].append((observation, actor))

    births: list[TrackBirth] = []
    last_actor_track: dict[tuple[str, str, str], tuple[int, float]] = {}
    eligible_tracks: set[tuple[str, str, int]] = set()

    ordered_tracks = sorted(
        by_track.items(),
        key=lambda item: min(float(row[0]["timestamp_ms"]) for row in item[1]),
    )
    for (slot_id, camera_role, track_id), rows in ordered_tracks:
        rows.sort(key=lambda row: float(row[0]["timestamp_ms"]))
        first_observation, first_actor = rows[0]
        first_ms = float(first_observation["timestamp_ms"])
        actor_key = None if first_actor is None else (slot_id, camera_role, first_actor)
        if actor_key is not None and actor_key in last_actor_track:
            previous_track_id, previous_ms = last_actor_track[actor_key]
            if (
                previous_track_id != track_id
                and 0.0 <= first_ms - previous_ms <= float(PROTOCOL["eligible_max_age_ms"])
            ):
                eligible_tracks.add((slot_id, camera_role, track_id))

        association = first_observation.get("association")
        association = association if isinstance(association, Mapping) else {}
        predecessor_id = association.get("birth_predecessor_track_id")
        predecessor_cost = association.get("birth_predecessor_cost")
        predecessor_margin = association.get("birth_predecessor_margin")
        predecessor_reciprocal = association.get("birth_predecessor_reciprocal")
        births.append(
            TrackBirth(
                slot_id=slot_id,
                camera_role=camera_role,
                track_id=track_id,
                timestamp_ms=first_ms,
                actor=first_actor,
                predecessor_track_id=(
                    None if predecessor_id is None else int(predecessor_id)
                ),
                predecessor_cost=(
                    None if predecessor_cost is None else float(predecessor_cost)
                ),
                predecessor_margin=(
                    None if predecessor_margin is None else float(predecessor_margin)
                ),
                predecessor_reciprocal=(
                    None
                    if predecessor_reciprocal is None
                    else bool(predecessor_reciprocal)
                ),
            )
        )

        for observation, actor in rows:
            if actor is None:
                continue
            last_actor_track[(slot_id, camera_role, actor)] = (
                track_id,
                float(observation["timestamp_ms"]),
            )

    predecessor_actor: dict[tuple[str, str, int], str | None] = {}
    for key, rows in by_track.items():
        actors = [actor for _row, actor in rows]
        singleton = {actor for actor in actors if actor is not None}
        predecessor_actor[key] = (
            next(iter(singleton))
            if len(singleton) == 1 and all(actor is not None for actor in actors)
            else None
        )

    scored = []
    for birth in births:
        if birth.predecessor_track_id is None:
            continue
        predecessor = predecessor_actor.get(
            (birth.slot_id, birth.camera_role, birth.predecessor_track_id)
        )
        scored.append(
            {
                "birth": birth,
                "correct": birth.actor is not None and predecessor == birth.actor,
            }
        )

    return {
        "world_id": str(item.world.world_id),
        "pattern": str(getattr(item.world, "pattern", "unknown")),
        "births": births,
        "scored": scored,
        "eligible_tracks": eligible_tracks,
    }


def _build(prefix: str, *, seed: int, count: int) -> list[dict[str, Any]]:
    items = _items(prefix, seed=seed, count=count)
    started = time.perf_counter()
    workers = recommended_dataset_workers()
    if workers <= 1:
        rows = [_world_rows(item) for item in items]
    else:
        with ProcessPoolExecutor(
            max_workers=workers, initializer=initialize_cpu_worker
        ) as pool:
            rows = list(pool.map(_world_rows, items, chunksize=1))
    print(
        json.dumps(
            {
                "phase": f"rejected_predecessor_{prefix}_build",
                "worlds": len(rows),
                "seconds": round(time.perf_counter() - started, 3),
            }
        ),
        flush=True,
    )
    return rows


def _passes(birth: TrackBirth, gate: Gate) -> bool:
    if birth.predecessor_track_id is None or birth.predecessor_cost is None:
        return False
    if birth.predecessor_reciprocal is not True:
        return False
    if birth.predecessor_cost > gate.max_cost + 1e-12:
        return False
    margin = math.inf if birth.predecessor_margin is None else birth.predecessor_margin
    return margin + 1e-12 >= gate.min_margin


def _score(worlds: Sequence[Mapping[str, Any]], gate: Gate) -> dict[str, Any]:
    total = {"eligible": 0, "proposals": 0, "correct": 0, "wrong": 0}
    by_pattern: dict[str, dict[str, int]] = defaultdict(
        lambda: {"eligible": 0, "proposals": 0, "correct": 0, "wrong": 0}
    )
    for world in worlds:
        pattern = str(world["pattern"])
        eligible_tracks = set(world["eligible_tracks"])
        total["eligible"] += len(eligible_tracks)
        by_pattern[pattern]["eligible"] += len(eligible_tracks)
        scored_by_track = {
            (
                item["birth"].slot_id,
                item["birth"].camera_role,
                item["birth"].track_id,
            ): item
            for item in world["scored"]
        }
        for key, item in scored_by_track.items():
            birth = item["birth"]
            if not _passes(birth, gate):
                continue
            total["proposals"] += 1
            by_pattern[pattern]["proposals"] += 1
            outcome = "correct" if bool(item["correct"]) else "wrong"
            total[outcome] += 1
            by_pattern[pattern][outcome] += 1

    total["precision"] = (
        1.0 if total["proposals"] == 0 else total["correct"] / total["proposals"]
    )
    total["coverage"] = (
        0.0 if total["eligible"] == 0 else total["correct"] / total["eligible"]
    )
    return {
        **total,
        "by_pattern": {key: dict(value) for key, value in sorted(by_pattern.items())},
    }


def _grid() -> tuple[Gate, ...]:
    return tuple(
        Gate(max_cost=max_cost, min_margin=min_margin)
        for max_cost in (0.60, 0.675, 0.72, 0.78, 0.85, 0.95)
        for min_margin in (0.0, 0.05, 0.10, 0.20, 0.30, 0.40)
    )


def _select(worlds: Sequence[Mapping[str, Any]]) -> tuple[Gate, dict[str, Any]]:
    candidates = [(gate, _score(worlds, gate)) for gate in _grid()]

    def key(item: tuple[Gate, Mapping[str, Any]]) -> tuple[float, ...]:
        gate, score = item
        control_wrong = sum(
            int((score.get("by_pattern") or {}).get(pattern, {}).get("wrong", 0))
            for pattern in ("dense_sequential_turnback", "dense_sequential_no_crossing")
        )
        safe = int(score["wrong"]) == 0 and control_wrong == 0 and int(score["correct"]) >= 4
        return (
            0.0 if safe else 1.0,
            -float(score["precision"]),
            float(score["wrong"]),
            -float(score["correct"]),
            -float(score["coverage"]),
            gate.max_cost,
            -gate.min_margin,
        )

    return min(candidates, key=key)


def _freeze_payload() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "kind": "passage_rejected_lost_predecessor_v1_freeze",
        "date": "2026-11-05",
        "status": "frozen_before_synthetic_calibration_or_independent_dev",
        "question": (
            "Does TrackTrack's rejected lost-track association sidecar identify a new "
            "camera-local track's physical predecessor precisely enough for Passage routing?"
        ),
        "protocol": PROTOCOL,
        "identity_policy": (
            "Gate inputs are TrackTrack motion cost, rival margin and reciprocal status. "
            "The predecessor numeric ID is an equality/routing key only; actor IDs are scorer-only; "
            "appearance, names and cross-camera linkage are forbidden."
        ),
        "tracker_assignment_contract": (
            "Diagnostics are read after the frozen TrackTrack assignment. No threshold, match, "
            "track ID, lifecycle or TAI decision is changed."
        ),
        "owner_sources": {path: sha256_file(ROOT / path) for path in SOURCE_PATHS},
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "helper_sha256": sha256_file(Path(__file__)),
    }


def freeze() -> dict[str, Any]:
    if RESULT.exists():
        raise RuntimeError("predecessor result already exists")
    payload = _freeze_payload()
    _write_json(FREEZE, payload)
    return payload


def run() -> dict[str, Any]:
    if not FREEZE.is_file():
        raise FileNotFoundError("freeze rejected-predecessor protocol before running")
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if frozen.get("helper_sha256") != sha256_file(Path(__file__)):
        raise RuntimeError("rejected-predecessor helper changed after freeze")
    current_sources = {path: sha256_file(ROOT / path) for path in SOURCE_PATHS}
    if frozen.get("owner_sources") != current_sources:
        raise RuntimeError("rejected-predecessor owner sources changed after freeze")
    if RESULT.exists():
        raise RuntimeError("rejected-predecessor result already exists; seeds are consumed")

    started = time.perf_counter()
    with exclusive_heavy_job(ROOT, action="rejected-lost-predecessor-v1"):
        parity = _native_reference_parity()
        calibration = _build(
            "calibration",
            seed=int(PROTOCOL["calibration_seed"]),
            count=int(PROTOCOL["calibration_worlds"]),
        )
        selected, calibration_score = _select(calibration)
        independent = _build(
            "independent-dev",
            seed=int(PROTOCOL["independent_dev_seed"]),
            count=int(PROTOCOL["independent_dev_worlds"]),
        )
        independent_score = _score(independent, selected)

    patterns = independent_score.get("by_pattern") or {}
    target_correct = int(patterns.get("dense_sequential_exit", {}).get("correct", 0))
    control_wrong = sum(
        int(patterns.get(pattern, {}).get("wrong", 0))
        for pattern in ("dense_sequential_turnback", "dense_sequential_no_crossing")
    )
    checks = {
        "precision": float(independent_score["precision"]) >= float(PROTOCOL["min_dev_precision"]),
        "coverage": float(independent_score["coverage"]) >= float(PROTOCOL["min_dev_coverage"]),
        "correct_links": int(independent_score["correct"]) >= int(PROTOCOL["min_dev_correct_links"]),
        "wrong_links": int(independent_score["wrong"]) <= int(PROTOCOL["max_dev_wrong_links"]),
        "sequential_exit_correct_links": target_correct >= int(PROTOCOL["min_sequential_exit_correct_links"]),
        "sequential_control_wrong_links": control_wrong <= int(PROTOCOL["max_sequential_control_wrong_links"]),
    }
    passed = all(checks.values())
    result = {
        "schema_version": 1,
        "kind": "passage_rejected_lost_predecessor_v1_result",
        "date": "2026-11-05",
        "decision": (
            "use_rejected_predecessor_for_next_passage_candidate"
            if passed
            else "reject_rejected_predecessor_before_model_change"
        ),
        "selected_gate": selected.as_dict(),
        "native_reference_parity": parity,
        "calibration": calibration_score,
        "independent_dev": independent_score,
        "acceptance": {"pass": passed, "checks": checks},
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "seconds": time.perf_counter() - started,
        "helper_sha256": sha256_file(Path(__file__)),
        "seed_disposition": "calibration and independent-dev seeds consumed; do not reuse",
    }
    _write_json(RESULT, result)
    return result


def _smoke() -> dict[str, Any]:
    gate = Gate(max_cost=0.78, min_margin=0.10)
    accepted = TrackBirth("A", "inside", 2, 100.0, "x", 1, 0.72, None, True)
    rejected_cost = TrackBirth("A", "inside", 3, 100.0, "x", 1, 0.90, None, True)
    rejected_reciprocal = TrackBirth("A", "inside", 4, 100.0, "x", 1, 0.70, 0.2, False)
    rejected_margin = TrackBirth("A", "inside", 5, 100.0, "x", 1, 0.70, 0.05, True)
    return {
        "accepted": _passes(accepted, gate),
        "rejected_cost": not _passes(rejected_cost, gate),
        "rejected_reciprocal": not _passes(rejected_reciprocal, gate),
        "rejected_margin": not _passes(rejected_margin, gate),
        "no_rival_margin_is_unambiguous": _passes(accepted, gate),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        print(json.dumps(freeze(), indent=2, sort_keys=True))
        return
    if args.smoke:
        smoke = _smoke()
        if not all(smoke.values()):
            raise RuntimeError(smoke)
        print(json.dumps(smoke, indent=2, sort_keys=True))
        return
    print(json.dumps(run(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
