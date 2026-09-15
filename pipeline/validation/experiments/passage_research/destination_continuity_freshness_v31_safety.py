"""Falsification screen for destination-continuity freshness on spent V31 worlds.

V31 was rejected because one raw *source* SFSORT lineage could span two close
followers.  The current research branch deliberately avoids that rule and asks
only whether a proposed *destination* continuity token already existed before
the source endpoint.  This script tries to falsify that narrower rule on the
same already-spent 96-world detection corpus.

The working tree now contains near-jamb visibility changes that post-date the
V31 receipt.  To avoid silently changing the corpus, this script loads the
committed pre-near-jamb physical-harness blob used by the frozen receipt and
requires every regenerated detection-stream digest to match before scoring.
The historical detections are then tracked with the current SFSORT, which is the
tracker boundary the successor must actually consume.

This is synthetic development evidence only and is never qualification.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[4]
PIPELINE_SRC = ROOT / "pipeline" / "src"
for IMPORT_ROOT in (ROOT, PIPELINE_SRC):
    if str(IMPORT_ROOT) not in sys.path:
        sys.path.insert(0, str(IMPORT_ROOT))

from . import crowded_harness as crowded
from .crowded_harness import (
    _event_payload,
    _tracker_args,
    generate_crowded_detection_stream,
    generate_crowded_worlds,
    installed_research_cameras,
    run_crowded_world,
    score_crowded_results_anonymous_physical_interval,
)
from .physical_harness import Scene, calibrated_observation_stress_v2
from .spent_trace_passage_replay import _sha256
from .trace_harness import (
    _policy,
    _production_transition_detector,
    _zones,
    replay_trace,
    replay_trace_with_destination_continuity_freshness,
)


DEFAULT_FROZEN_V31_RESULT = Path(
    "output/experiments/passage_research/v31_head_to_head_crowd_calibrated_v2_96.json"
)
DEFAULT_V31_REJECTION = Path(
    "pipeline/validation/experiments/passage_research/frozen/"
    "candidate_v31_occurrence_first_v1_rejection.json"
)
DEFAULT_OUTPUT = Path(
    "output/experiments/passage_research/"
    "_destination_continuity_freshness_v31_spent_safety_v1.json"
)
DEFAULT_TRACKER = Path("pipeline/src/smartcampus/person/sfsort.yaml")

# Git blob for physical_harness.py before the uncommitted near-jamb visibility
# changes in this worktree. World 0 reproduces the frozen V31 detection digest
# exactly when these three projection/stress functions are used.
HISTORICAL_PHYSICAL_HARNESS_BLOB = "5d47b1116d3544631e15b5d869c2509d55813e55"


def _read_json(path: Path) -> Mapping[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _load_historical_physical_harness() -> Any:
    try:
        source = subprocess.check_output(
            ["git", "cat-file", "blob", HISTORICAL_PHYSICAL_HARNESS_BLOB],
            cwd=ROOT,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(
            "cannot load frozen historical physical-harness blob from git"
        ) from exc
    temporary = Path(tempfile.gettempdir()) / (
        f"smartcampus_physical_harness_{HISTORICAL_PHYSICAL_HARNESS_BLOB}.py"
    )
    temporary.write_bytes(source)
    module_name = (
        "smartcampus_historical_physical_harness_"
        + HISTORICAL_PHYSICAL_HARNESS_BLOB[:12]
    )
    spec = importlib.util.spec_from_file_location(module_name, temporary)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot construct historical physical-harness module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _install_historical_detection_projection() -> None:
    """Patch only V31-era projection/stress functions inside this process."""

    historical = _load_historical_physical_harness()
    crowded.project_body = historical.project_body
    crowded.ideal_detection = historical.ideal_detection
    crowded.stressed_detection = historical.stressed_detection


def tracker_observations_to_trace_rows(
    observations: Sequence[Mapping[str, Any]],
    *,
    frame_count: int,
    fps: float,
    cameras: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Strip scorer fields and rebuild a two-slot production-shaped trace."""

    if frame_count <= 0:
        raise ValueError("frame_count must be positive")
    if fps <= 0.0:
        raise ValueError("fps must be positive")
    by_frame: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for observation in observations:
        slot_id = str(observation["slot_id"])
        frame_index = int(observation["frame_index"])
        association = observation.get("association") or {}
        if not isinstance(association, Mapping):
            association = {}
        by_frame.setdefault((slot_id, frame_index), []).append(
            {
                "track_id": int(observation["raw_track_id"]),
                "bbox": [int(value) for value in observation["bbox"][:4]],
                "confidence": float(observation.get("detection_confidence", 1.0)),
                "timestamp_ms": float(observation["timestamp_ms"]),
                "frame_index": frame_index,
                "association_stage": association.get("stage"),
                "association_cost": association.get("cost"),
                "association_margin": association.get("margin"),
                "association_reciprocal": association.get("reciprocal"),
            }
        )

    camera_by_slot = {camera.slot_id: camera for camera in cameras.values()}
    if set(camera_by_slot) != {"A", "B"}:
        raise ValueError("expected installed cameras A and B")
    rows: list[dict[str, Any]] = []
    for frame_index in range(frame_count):
        timestamp_ms = frame_index * 1000.0 / fps
        payloads: dict[str, Any] = {}
        for slot_id in ("A", "B"):
            camera = camera_by_slot[slot_id]
            tracks = sorted(
                by_frame.get((slot_id, frame_index), ()),
                key=lambda item: int(item["track_id"]),
            )
            payloads[slot_id] = {
                "timestamp_ms": timestamp_ms,
                "frame_index": frame_index,
                "frame_size": [int(camera.width), int(camera.height)],
                "tracks": tracks,
            }
        rows.append(
            {
                "timestamp_ms": timestamp_ms,
                "tracks": payloads,
            }
        )
    return rows


def _anonymous_result(
    *,
    world: Any,
    truth: Sequence[Mapping[str, Any]],
    events: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    return {
        "world": dataclasses.asdict(world),
        "truth": [dict(item) for item in truth],
        "events": [dict(item) for item in events],
    }


def _score_summary(score: Mapping[str, Any]) -> dict[str, Any]:
    keys = (
        "worlds",
        "expected_events",
        "matched_events",
        "false_events",
        "precision",
        "recall",
        "f1",
        "negative_worlds",
        "negative_worlds_with_false_event",
    )
    return {key: score.get(key) for key in keys}


def run_screen(
    *,
    frozen_result_path: Path,
    rejection_path: Path,
    config_path: Path,
    tracker_path: Path,
) -> dict[str, Any]:
    frozen = _read_json(frozen_result_path)
    rejection = _read_json(rejection_path)
    split = frozen.get("split") or {}
    if not isinstance(split, Mapping):
        raise ValueError("frozen V31 receipt has no split object")
    split_name = str(split.get("name") or "")
    count = int(split.get("count") or 0)
    base_seed = int(split.get("base_seed") or 0)
    if not split_name or count <= 0:
        raise ValueError("invalid frozen V31 split")
    if str(frozen.get("observation_stress") or "") != "calibrated_v2":
        raise ValueError("V31 receipt no longer names calibrated_v2 stress")

    _install_historical_detection_projection()
    config = dict(_read_json(config_path))
    zones = _zones(config)
    policy = _policy(config)
    cameras = installed_research_cameras()
    scene = Scene()
    tracker_args = _tracker_args(tracker_path)
    worlds = generate_crowded_worlds(count, split=split_name, base_seed=base_seed)
    frozen_streams = {
        str(row["world_id"]): row
        for row in frozen.get("streams") or ()
        if isinstance(row, Mapping)
    }
    if len(frozen_streams) != count:
        raise ValueError("frozen V31 receipt has incomplete stream census")

    baseline_results: list[dict[str, Any]] = []
    freshness_results: list[dict[str, Any]] = []
    world_rows: list[dict[str, Any]] = []
    digest_matches = 0
    for world in worlds:
        stream = generate_crowded_detection_stream(
            world,
            cameras=cameras,
            scene=scene,
            stress_profile=calibrated_observation_stress_v2(),
        )
        expected_stream = frozen_streams.get(world.world_id)
        if expected_stream is None:
            raise RuntimeError(f"missing frozen stream receipt for {world.world_id}")
        expected_digest = str(expected_stream.get("digest_sha256") or "")
        actual_digest = str(stream["digest_sha256"])
        if actual_digest != expected_digest:
            raise RuntimeError(
                f"historical V31 detection digest mismatch for {world.world_id}: "
                f"{actual_digest} != {expected_digest}"
            )
        digest_matches += 1

        tracker_result = run_crowded_world(
            world,
            cameras=cameras,
            zones=zones,
            doorway_lines=None,
            policy=policy,
            tracker_args=tracker_args,
            detection_stream=stream,
            stabilize_local_appearance=False,
            transition_detector=_production_transition_detector(zones),
        )
        trace_rows = tracker_observations_to_trace_rows(
            tracker_result["observations"],
            frame_count=len(stream["frames"]),
            fps=float(stream["fps"]),
            cameras=cameras,
        )
        frame_sizes = {
            role: (int(camera.width), int(camera.height))
            for role, camera in cameras.items()
        }
        _observations, baseline_evidence, baseline_events = replay_trace(
            trace_rows=trace_rows,
            frame_sizes=frame_sizes,
            zones=zones,
            policy=policy,
            transition_detector=_production_transition_detector(zones),
        )
        (
            _freshness_observations,
            freshness_evidence,
            freshness_events,
            freshness_rejections,
        ) = replay_trace_with_destination_continuity_freshness(
            trace_rows=trace_rows,
            frame_sizes=frame_sizes,
            zones=zones,
            policy=policy,
            transition_detector=_production_transition_detector(zones),
        )
        truth = [_event_payload(item) for item in crowded.truth_for_crowded_world(world)]
        baseline_result = _anonymous_result(
            world=world,
            truth=truth,
            events=baseline_events,
        )
        freshness_result = _anonymous_result(
            world=world,
            truth=truth,
            events=freshness_events,
        )
        baseline_results.append(baseline_result)
        freshness_results.append(freshness_result)
        world_rows.append(
            {
                "world_id": world.world_id,
                "pattern": world.pattern,
                "detection_digest_sha256": actual_digest,
                "truth_events": len(truth),
                "tracker_observations": len(tracker_result["observations"]),
                "baseline_evidence": len(baseline_evidence),
                "baseline_events": baseline_events,
                "freshness_evidence": len(freshness_evidence),
                "freshness_events": freshness_events,
                "freshness_rejected_pairs": list(freshness_rejections),
            }
        )

    baseline_score = score_crowded_results_anonymous_physical_interval(baseline_results)
    freshness_score = score_crowded_results_anonymous_physical_interval(freshness_results)
    baseline_world_scores = {
        str(row["world_id"]): row for row in baseline_score.get("world_scores") or ()
    }
    freshness_world_scores = {
        str(row["world_id"]): row for row in freshness_score.get("world_scores") or ()
    }
    diagnosed_indices = [
        int(value)
        for value in ((rejection.get("diagnosis") or {}).get("extra_miss_world_indices") or ())
    ]
    diagnosed_worlds: list[dict[str, Any]] = []
    for index in diagnosed_indices:
        world_id = f"{split_name}-{index:04d}"
        baseline_world = baseline_world_scores[world_id]
        freshness_world = freshness_world_scores[world_id]
        diagnosed_worlds.append(
            {
                "world_index": index,
                "world_id": world_id,
                "baseline_matched": len(baseline_world.get("matches") or ()),
                "baseline_missed": len(baseline_world.get("misses") or ()),
                "freshness_matched": len(freshness_world.get("matches") or ()),
                "freshness_missed": len(freshness_world.get("misses") or ()),
            }
        )

    matched_delta = int(freshness_score["matched_events"]) - int(
        baseline_score["matched_events"]
    )
    false_delta = int(freshness_score["false_events"]) - int(
        baseline_score["false_events"]
    )
    diagnosed_non_regression = all(
        int(row["freshness_matched"]) >= int(row["baseline_matched"])
        for row in diagnosed_worlds
    )
    passed = matched_delta >= 0 and false_delta <= 0 and diagnosed_non_regression
    return {
        "schema_version": 1,
        "mode": "destination_continuity_freshness_v31_spent_safety",
        "qualification_eligible": False,
        "passed_safety_screen": passed,
        "decision_rule_frozen_before_screen": {
            "requirements": [
                "freshness matched events must not decrease versus the raw endpoint baseline",
                "freshness false events must not increase versus the raw endpoint baseline",
                "none of V31's five diagnosed close-follower failure worlds may lose a baseline match",
            ],
            "no_threshold_sweep": True,
            "no_source_lineage_dedup": True,
        },
        "historical_corpus": {
            "frozen_v31_result_path": str(frozen_result_path),
            "frozen_v31_result_sha256": _sha256(frozen_result_path),
            "v31_rejection_path": str(rejection_path),
            "v31_rejection_sha256": _sha256(rejection_path),
            "split": dict(split),
            "historical_physical_harness_blob": HISTORICAL_PHYSICAL_HARNESS_BLOB,
            "detection_stream_digests_verified": digest_matches,
            "detection_stream_digests_expected": count,
        },
        "aggregate": {
            "baseline": _score_summary(baseline_score),
            "destination_continuity_freshness": _score_summary(freshness_score),
            "matched_event_delta": matched_delta,
            "false_event_delta": false_delta,
            "diagnosed_v31_close_follower_non_regression": diagnosed_non_regression,
        },
        "v31_diagnosed_failure_worlds": diagnosed_worlds,
        "worlds": world_rows,
        "limitations": [
            "This is already-spent synthetic development evidence, not qualification.",
            "Detection frames are the exact frozen V31 corpus, but tracking is rerun with the current SFSORT because that is the successor boundary.",
            "The old synthetic camera model remains materially different from installed cameras.",
            "The synthetic stress model still lacks detector-phantom people, the failure class seen in the strongest real endpoint baseline.",
            "A passed screen only falsifies the known V31 source-lineage regression; it does not prove destination continuity is universally safe as a hard veto.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-v31-result", type=Path, default=DEFAULT_FROZEN_V31_RESULT)
    parser.add_argument("--v31-rejection", type=Path, default=DEFAULT_V31_REJECTION)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--tracker", type=Path, default=DEFAULT_TRACKER)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = run_screen(
        frozen_result_path=args.frozen_v31_result,
        rejection_path=args.v31_rejection,
        config_path=args.config,
        tracker_path=args.tracker,
    )
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    print(
        json.dumps(
            {
                "passed_safety_screen": result["passed_safety_screen"],
                "aggregate": result["aggregate"],
                "v31_diagnosed_failure_worlds": result["v31_diagnosed_failure_worlds"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
