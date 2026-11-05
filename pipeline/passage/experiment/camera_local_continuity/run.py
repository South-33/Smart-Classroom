"""Synthetic-only gate for safe camera-local continuity across tracker ID churn.

The matcher sees only runtime-legal camera-local track boxes, timestamps and
numeric local IDs. Synthetic actor IDs are consulted only after matching to
score whether a proposed predecessor link was physically correct.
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


ROOT = Path(__file__).resolve().parents[4]
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/camera-local-continuity-v1-freeze-20261105.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/camera-local-continuity-v1-result-20261105.json"

PROTOCOL = {
    "calibration_seed": 2026122911,
    "independent_dev_seed": 2026122912,
    "calibration_worlds": 24,
    "independent_dev_worlds": 48,
    "source_fps": [15.0, 20.0, 30.0],
    "eligible_max_age_ms": 1600.0,
    "min_dev_precision": 0.99,
    "min_dev_coverage": 0.20,
    "min_dev_correct_links": 8,
    "max_dev_wrong_links": 1,
}

SOURCE_PATHS = (
    "pipeline/passage/training/crowded_worlds.py",
    "pipeline/passage/training/crowd_motion.py",
    "pipeline/passage/training/curriculum.py",
    "pipeline/passage/training/geometry.py",
    "pipeline/passage/training/motion.py",
    "pipeline/passage/training/scene_crossing.py",
    "pipeline/passage/training/synthetic.py",
    "pipeline/passage/training/train.py",
    "pipeline/passage/training/worlds.py",
    "pipeline/tracking/tracktrack.yaml",
)


@dataclass(frozen=True, slots=True)
class Obs:
    slot_id: str
    camera_role: str
    track_id: int
    timestamp_ms: float
    frame_index: int
    cx: float
    cy: float
    width: float
    height: float
    actors: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Params:
    max_age_ms: float
    max_center_height: float
    max_abs_log_height: float
    min_margin: float

    def as_dict(self) -> dict[str, float]:
        return {
            "max_age_ms": self.max_age_ms,
            "max_center_height": self.max_center_height,
            "max_abs_log_height": self.max_abs_log_height,
            "min_margin": self.min_margin,
        }


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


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
        split=f"camera-local-continuity-{prefix}",
        counts=counts,
        base_seed=int(seed),
    )
    return [
        _apply_source_fps_domain_randomization(item, PROTOCOL["source_fps"])
        for item in items
    ]


def _world_observations(item: Any) -> tuple[str, str, tuple[Obs, ...]]:
    build = samples_for_world(item, retain_scorer_labels=True)
    if build.tape is None:
        raise RuntimeError("continuity probe world did not retain a runtime tape")
    if len(build.tape.observations) != len(build.scorer_labels):
        raise RuntimeError("runtime/scorer observation alignment changed")
    rows: list[Obs] = []
    for observation, label in zip(
        build.tape.observations, build.scorer_labels, strict=True
    ):
        width_px, height_px = (max(1.0, float(value)) for value in observation["frame_size"])
        x1, y1, x2, y2 = (float(value) for value in observation["bbox"])
        actors = label.get("actor_ids")
        if isinstance(actors, Sequence) and not isinstance(actors, (str, bytes)):
            actor_tuple = tuple(sorted({str(value) for value in actors if value is not None}))
        else:
            actor = label.get("actor_id")
            actor_tuple = () if actor is None else (str(actor),)
        rows.append(
            Obs(
                slot_id=str(observation["slot_id"]),
                camera_role=str(observation["camera_role"]),
                track_id=int(observation["local_track_id"]),
                timestamp_ms=float(observation["timestamp_ms"]),
                frame_index=int(observation["frame_index"]),
                cx=(x1 + x2) * 0.5 / width_px,
                cy=(y1 + y2) * 0.5 / height_px,
                width=max(1.0, x2 - x1) / width_px,
                height=max(1.0, y2 - y1) / height_px,
                actors=actor_tuple,
            )
        )
    return str(item.world.world_id), str(getattr(item.world, "pattern", "unknown")), tuple(rows)


def _build(prefix: str, *, seed: int, count: int) -> list[tuple[str, str, tuple[Obs, ...]]]:
    items = _items(prefix, seed=seed, count=count)
    workers = recommended_dataset_workers()
    started = time.perf_counter()
    if workers <= 1:
        rows = [_world_observations(item) for item in items]
    else:
        with ProcessPoolExecutor(
            max_workers=workers, initializer=initialize_cpu_worker
        ) as pool:
            rows = list(pool.map(_world_observations, items, chunksize=1))
    print(
        json.dumps(
            {
                "phase": f"continuity_{prefix}_build",
                "worlds": len(rows),
                "seconds": round(time.perf_counter() - started, 3),
            }
        ),
        flush=True,
    )
    return rows


def _singleton(row: Obs) -> str | None:
    return row.actors[0] if len(row.actors) == 1 else None


def _predict(history: Sequence[Obs], timestamp_ms: float) -> tuple[float, float]:
    latest = history[-1]
    if len(history) < 2:
        return latest.cx, latest.cy
    previous = history[-2]
    dt_ms = latest.timestamp_ms - previous.timestamp_ms
    if dt_ms <= 1e-6 or dt_ms > 500.0:
        return latest.cx, latest.cy
    gap_ms = max(0.0, min(750.0, timestamp_ms - latest.timestamp_ms))
    scale = gap_ms / dt_ms
    dx = max(-0.20, min(0.20, (latest.cx - previous.cx) * scale))
    dy = max(-0.20, min(0.20, (latest.cy - previous.cy) * scale))
    return latest.cx + dx, latest.cy + dy


def _pair_features(history: Sequence[Obs], birth: Obs) -> tuple[float, float, float, float]:
    latest = history[-1]
    predicted_cx, predicted_cy = _predict(history, birth.timestamp_ms)
    height = max(0.05, 0.5 * (latest.height + birth.height))
    center = math.hypot(birth.cx - predicted_cx, birth.cy - predicted_cy) / height
    log_height = abs(math.log(max(birth.height, 1e-6) / max(latest.height, 1e-6)))
    log_width = abs(math.log(max(birth.width, 1e-6) / max(latest.width, 1e-6)))
    age_ms = max(0.0, birth.timestamp_ms - latest.timestamp_ms)
    return center, log_height, log_width, age_ms


def _cost(features: tuple[float, float, float, float], max_age_ms: float) -> float:
    center, log_height, log_width, age_ms = features
    return center + 0.40 * log_height + 0.20 * log_width + 0.15 * age_ms / max_age_ms


def _evaluate_world(
    rows: Sequence[Obs], params: Params, *, eligible_max_age_ms: float
) -> dict[str, int]:
    by_camera: dict[tuple[str, str], list[Obs]] = defaultdict(list)
    for row in rows:
        by_camera[(row.slot_id, row.camera_role)].append(row)

    correct = wrong = eligible = births_total = proposals = 0
    for camera_rows in by_camera.values():
        camera_rows = sorted(
            camera_rows,
            key=lambda row: (
                row.timestamp_ms,
                row.frame_index,
                row.cx,
                row.cy,
                row.width,
                row.height,
            ),
        )
        histories: dict[int, list[Obs]] = defaultdict(list)
        seen: set[int] = set()
        by_timestamp: dict[float, list[Obs]] = defaultdict(list)
        for row in camera_rows:
            by_timestamp[row.timestamp_ms].append(row)

        for timestamp_ms in sorted(by_timestamp):
            current = by_timestamp[timestamp_ms]
            current_ids = {row.track_id for row in current}
            births = [row for row in current if row.track_id not in seen]
            births_total += len(births)

            for birth in births:
                actor = _singleton(birth)
                if actor is None:
                    continue
                for track_id, history in histories.items():
                    if track_id == birth.track_id or track_id in current_ids or not history:
                        continue
                    latest = history[-1]
                    age_ms = birth.timestamp_ms - latest.timestamp_ms
                    if not 0.0 < age_ms <= eligible_max_age_ms:
                        continue
                    if _singleton(latest) == actor:
                        eligible += 1
                        break

            pair_rows: dict[tuple[int, int], tuple[float, tuple[float, float, float, float]]] = {}
            predecessor_ids = [
                track_id
                for track_id, history in histories.items()
                if history
                and track_id not in current_ids
                and 0.0 < timestamp_ms - history[-1].timestamp_ms <= params.max_age_ms
            ]
            for birth in births:
                for predecessor in predecessor_ids:
                    features = _pair_features(histories[predecessor], birth)
                    center, log_height, log_width, age_ms = features
                    if (
                        center > params.max_center_height
                        or log_height > params.max_abs_log_height
                        or log_width > 0.65
                        or age_ms > params.max_age_ms
                    ):
                        continue
                    pair_rows[(birth.track_id, predecessor)] = (
                        _cost(features, params.max_age_ms), features
                    )

            birth_rankings: dict[int, list[tuple[float, int]]] = defaultdict(list)
            predecessor_rankings: dict[int, list[tuple[float, int]]] = defaultdict(list)
            for (birth_id, predecessor), (cost, _features) in pair_rows.items():
                birth_rankings[birth_id].append((cost, predecessor))
                predecessor_rankings[predecessor].append((cost, birth_id))
            for values in birth_rankings.values():
                values.sort(key=lambda value: value[0])
            for values in predecessor_rankings.values():
                values.sort(key=lambda value: value[0])

            birth_by_id = {row.track_id: row for row in births}
            for birth_id, ranking in birth_rankings.items():
                best_cost, predecessor = ranking[0]
                birth_margin = (
                    float("inf") if len(ranking) == 1 else ranking[1][0] - best_cost
                )
                reverse = predecessor_rankings[predecessor]
                if reverse[0][1] != birth_id:
                    continue
                predecessor_margin = (
                    float("inf") if len(reverse) == 1 else reverse[1][0] - reverse[0][0]
                )
                if min(birth_margin, predecessor_margin) + 1e-12 < params.min_margin:
                    continue
                proposals += 1
                birth_actor = _singleton(birth_by_id[birth_id])
                predecessor_actor = _singleton(histories[predecessor][-1])
                if birth_actor is not None and birth_actor == predecessor_actor:
                    correct += 1
                else:
                    wrong += 1

            for row in current:
                histories[row.track_id].append(row)
                if len(histories[row.track_id]) > 4:
                    del histories[row.track_id][:-4]
                seen.add(row.track_id)

    return {
        "births": births_total,
        "eligible": eligible,
        "proposals": proposals,
        "correct": correct,
        "wrong": wrong,
    }


def _score(
    worlds: Sequence[tuple[str, str, tuple[Obs, ...]]], params: Params
) -> dict[str, Any]:
    total = {"births": 0, "eligible": 0, "proposals": 0, "correct": 0, "wrong": 0}
    by_pattern: dict[str, dict[str, int]] = defaultdict(
        lambda: {"births": 0, "eligible": 0, "proposals": 0, "correct": 0, "wrong": 0}
    )
    for _world_id, pattern, rows in worlds:
        result = _evaluate_world(
            rows,
            params,
            eligible_max_age_ms=float(PROTOCOL["eligible_max_age_ms"]),
        )
        for key, value in result.items():
            total[key] += int(value)
            by_pattern[pattern][key] += int(value)
    proposals = total["proposals"]
    eligible = total["eligible"]
    total["precision"] = 1.0 if proposals == 0 else total["correct"] / proposals
    total["coverage"] = 0.0 if eligible == 0 else total["correct"] / eligible
    return {
        **total,
        "by_pattern": {key: dict(value) for key, value in sorted(by_pattern.items())},
    }


def _parameter_grid() -> tuple[Params, ...]:
    return tuple(
        Params(age, center, height, margin)
        for age in (400.0, 700.0, 1000.0, 1300.0, 1600.0)
        for center in (0.25, 0.35, 0.45, 0.60)
        for height in (0.18, 0.28, 0.40)
        for margin in (0.08, 0.15, 0.25)
    )


def _select(worlds: Sequence[tuple[str, str, tuple[Obs, ...]]]) -> tuple[Params, dict[str, Any]]:
    rows = [(params, _score(worlds, params)) for params in _parameter_grid()]

    def key(item: tuple[Params, Mapping[str, Any]]) -> tuple[float, ...]:
        params, score = item
        precision = float(score["precision"])
        safe = precision >= 0.999999 and int(score["proposals"]) >= 4
        return (
            0.0 if safe else 1.0,
            -precision,
            -float(score["correct"]),
            -float(score["coverage"]),
            params.max_age_ms,
            params.max_center_height,
            params.max_abs_log_height,
            -params.min_margin,
        )

    selected, score = min(rows, key=key)
    return selected, score


def _freeze_payload() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "kind": "passage_camera_local_continuity_v1_freeze",
        "date": "2026-11-05",
        "status": "frozen_before_synthetic_calibration_or_independent_dev",
        "question": (
            "Can runtime-legal same-camera geometry and motion join a newly born local track "
            "to a recently absent predecessor with enough precision and coverage to preserve "
            "Passage motion continuity across dense tracker ID churn?"
        ),
        "protocol": PROTOCOL,
        "identity_policy": (
            "Matcher inputs are camera-local numeric IDs, boxes and timestamps only. Numeric ID "
            "values are equality keys, actor IDs are scorer-only, appearance/names are forbidden, "
            "and links never cross cameras."
        ),
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "owner_sources": {
            path: sha256_file(ROOT / path) for path in SOURCE_PATHS
        },
        "helper_sha256": sha256_file(Path(__file__)),
    }


def freeze() -> dict[str, Any]:
    if RESULT.exists():
        raise RuntimeError("continuity result already exists")
    payload = _freeze_payload()
    _write_json(FREEZE, payload)
    return payload


def run() -> dict[str, Any]:
    if not FREEZE.is_file():
        raise FileNotFoundError("freeze continuity protocol before running")
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if frozen.get("helper_sha256") != sha256_file(Path(__file__)):
        raise RuntimeError("continuity helper changed after freeze")
    current_sources = {path: sha256_file(ROOT / path) for path in SOURCE_PATHS}
    if frozen.get("owner_sources") != current_sources:
        raise RuntimeError("continuity owner sources changed after freeze")
    if RESULT.exists():
        raise RuntimeError("continuity result already exists; seeds are consumed")

    started = time.perf_counter()
    with exclusive_heavy_job(ROOT, action="camera-local-continuity-v1"):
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

    checks = {
        "precision": float(independent_score["precision"]) >= float(PROTOCOL["min_dev_precision"]),
        "coverage": float(independent_score["coverage"]) >= float(PROTOCOL["min_dev_coverage"]),
        "correct_links": int(independent_score["correct"]) >= int(PROTOCOL["min_dev_correct_links"]),
        "wrong_links": int(independent_score["wrong"]) <= int(PROTOCOL["max_dev_wrong_links"]),
    }
    passed = all(checks.values())
    payload = {
        "schema_version": 1,
        "kind": "passage_camera_local_continuity_v1_result",
        "date": "2026-11-05",
        "decision": (
            "use_geometry_continuity_for_next_feature_candidate"
            if passed
            else "reject_geometry_continuity_before_model_change"
        ),
        "selected_parameters": selected.as_dict(),
        "calibration": calibration_score,
        "independent_dev": independent_score,
        "acceptance": {"pass": passed, "checks": checks},
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "seconds": time.perf_counter() - started,
        "helper_sha256": sha256_file(Path(__file__)),
        "seed_disposition": "calibration and independent-dev seeds consumed; do not reuse",
    }
    _write_json(RESULT, payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        print(json.dumps(freeze(), indent=2, sort_keys=True))
        return
    if args.smoke:
        params = Params(700.0, 0.35, 0.28, 0.15)
        rows = (
            Obs("A", "inside", 1, 0.0, 0, .4, .5, .2, .4, ("x",)),
            Obs("A", "inside", 1, 100.0, 1, .41, .5, .2, .4, ("x",)),
            Obs("A", "inside", 2, 200.0, 2, .42, .5, .2, .4, ("x",)),
        )
        score = _score((("smoke", "smoke", rows),), params)
        renumbered = tuple(
            Obs(
                row.slot_id,
                row.camera_role,
                {1: 9007, 2: 31}[row.track_id],
                row.timestamp_ms,
                row.frame_index,
                row.cx,
                row.cy,
                row.width,
                row.height,
                row.actors,
            )
            for row in rows
        )
        renumbered_score = _score((("smoke", "smoke", renumbered),), params)
        ambiguous = rows[:2] + (
            Obs("A", "inside", 3, 100.0, 1, .41, .5, .2, .4, ("y",)),
            Obs("A", "inside", 2, 200.0, 2, .42, .5, .2, .4, ("x",)),
        )
        ambiguous_score = _score((("ambiguous", "ambiguous", ambiguous),), params)
        if score != renumbered_score:
            raise RuntimeError("numeric route renumbering changed continuity score")
        if score["correct"] != 1 or score["wrong"] != 0:
            raise RuntimeError(f"continuity positive smoke failed: {score}")
        if ambiguous_score["proposals"] != 0:
            raise RuntimeError(f"ambiguous predecessor smoke linked a route: {ambiguous_score}")
        print(
            json.dumps(
                {
                    "positive": score,
                    "renumber_invariant": score == renumbered_score,
                    "ambiguous_no_link": ambiguous_score,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return
    print(json.dumps(run(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
