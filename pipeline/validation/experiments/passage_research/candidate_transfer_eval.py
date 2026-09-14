"""Hash-locked passage-candidate transfer evaluation on new physical worlds.

Acceptance runs consume one frozen plan that pins the candidate, evidence,
world generator, split, stress mode, config, tracker settings, and evaluator
code. Direct command-line arguments remain available only for development.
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
    generate_archive_failure_family_worlds,
    generate_crowded_detection_stream,
    generate_crowded_worlds,
    generate_reverse_edge_linger_worlds,
    generate_slow_passage_worlds,
    geometry_calibration,
    installed_research_cameras,
    run_crowded_world,
    score_crowded_results,
    score_crowded_results_anonymous_physical_interval,
    score_crowded_results_physical_interval,
)
from .physical_harness import (
    calibrated_observation_stress_v1,
    calibrated_observation_stress_v2,
    modest_observation_stress,
    sensitivity_research_cameras,
)
from .research_candidate_profile import (
    base_policy_for_candidate,
    crowded_runtime_kwargs,
    load_research_candidate,
    policy_from_candidate,
    research_system_extensions,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _world_camera_context(
    *,
    installed_cameras: dict[str, Any],
    scene: Scene,
    camera_uncertainty: str,
    world_seed: int,
) -> tuple[dict[str, Any], Any]:
    """Resolve one world's cameras and calibrate the doorway in that image geometry."""

    if camera_uncertainty == "none":
        world_cameras = installed_cameras
    elif camera_uncertainty == "sensitivity_v1":
        world_cameras = sensitivity_research_cameras(world_seed)
    else:
        raise ValueError(f"unsupported camera uncertainty mode: {camera_uncertainty}")
    return world_cameras, geometry_calibration(world_cameras, scene)


def _load_appearance_caches(paths: Sequence[Path]) -> tuple[np.ndarray, list[dict[str, Any]]]:
    arrays: list[np.ndarray] = []
    provenance: list[dict[str, Any]] = []
    for path in paths:
        payload = np.load(path)
        embeddings = np.asarray(payload["embeddings"], dtype=np.float32)
        if (
            embeddings.ndim != 4
            or embeddings.shape[1] != 2
            or embeddings.shape[2] < 1
            or embeddings.shape[3] != 384
        ):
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
    frame_counts = {int(array.shape[2]) for array in arrays}
    if len(frame_counts) != 1:
        raise RuntimeError(
            "appearance caches in one transfer run must use the same frames-per-camera rule"
        )
    return np.concatenate(arrays, axis=0), provenance


def _checked_path(entry: dict[str, Any], *, label: str) -> Path:
    path_value = str(entry.get("path") or "").strip()
    expected_hash = str(entry.get("sha256") or "").strip().lower()
    if not path_value or len(expected_hash) != 64:
        raise RuntimeError(f"frozen transfer plan has invalid {label} path/hash")
    path = Path(path_value)
    if not path.is_file():
        raise RuntimeError(f"frozen transfer plan {label} is missing: {path}")
    actual_hash = _sha256(path)
    if actual_hash != expected_hash:
        raise RuntimeError(
            f"frozen transfer plan {label} hash changed: expected {expected_hash}, got {actual_hash}"
        )
    return path


def _generated_appearance_cache_path(entry: dict[str, Any], *, label: str) -> Path:
    """Verify a cache built after a transfer plan was frozen.

    The frozen contract pins every input that determines the cache instead of
    pretending the output hash was known before embeddings existed.  The
    generated manifest then binds those inputs to the actual NPZ hash.
    """

    selection_plan = _checked_path(dict(entry["selection_plan"]), label=f"{label} selection plan")
    builder = _checked_path(dict(entry["builder"]), label=f"{label} builder")
    model = _checked_path(dict(entry["model"]), label=f"{label} model")
    output_value = str(entry.get("output_npz_path") or "").strip()
    manifest_value = str(entry.get("output_manifest_path") or "").strip()
    if not output_value or not manifest_value:
        raise RuntimeError(f"frozen transfer plan has invalid {label} output paths")
    output_path = Path(output_value)
    manifest_path = Path(manifest_value)
    if not output_path.is_file():
        raise RuntimeError(f"generated {label} cache is missing: {output_path}")
    if not manifest_path.is_file():
        raise RuntimeError(f"generated {label} manifest is missing: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    builder_info = dict(manifest.get("builder") or {})
    checks = {
        "selection_plan_sha256": (
            str(manifest.get("selection_plan_sha256") or "").lower()
            == _sha256(selection_plan)
        ),
        "builder_sha256": (
            str(builder_info.get("sha256") or "").lower() == _sha256(builder)
        ),
        "model_sha256": str(manifest.get("model_sha256") or "").lower() == _sha256(model),
        "npz_sha256": str(manifest.get("npz_sha256") or "").lower() == _sha256(output_path),
    }
    expected_identity_count = entry.get("expected_identity_count")
    if expected_identity_count is not None:
        checks["identity_count"] = int(manifest.get("identity_count", -1)) == int(
            expected_identity_count
        )
    expected_frames = entry.get("expected_frames_per_camera")
    if expected_frames is not None:
        checks["frames_per_camera"] = int(manifest.get("frames_per_camera", -1)) == int(
            expected_frames
        )
    expected_shape = entry.get("expected_embedding_shape")
    if expected_shape is not None:
        checks["embedding_shape"] = list(manifest.get("embedding_shape") or ()) == [
            int(value) for value in expected_shape
        ]
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"generated {label} provenance mismatch: {', '.join(failed)}")
    return output_path


def _acceptance(score: dict[str, Any], criteria: dict[str, Any]) -> dict[str, Any]:
    checks: dict[str, dict[str, Any]] = {}

    def minimum(name: str, actual: float) -> None:
        if name not in criteria:
            return
        required = float(criteria[name])
        checks[name] = {"required": required, "actual": actual, "passed": actual >= required}

    def maximum(name: str, actual: float | int | None) -> None:
        if name not in criteria:
            return
        required = float(criteria[name])
        passed = actual is not None and float(actual) <= required
        checks[name] = {"required": required, "actual": actual, "passed": passed}

    minimum("minimum_recall", float(score["recall"]))
    minimum("minimum_precision", float(score["precision"]))
    maximum("maximum_false_events", int(score["false_events"]))
    maximum("maximum_wrong_actor_pair_events", int(score["wrong_actor_pair_events"]))
    maximum("maximum_contaminated_endpoint_events", int(score["contaminated_endpoint_events"]))
    maximum(
        "maximum_negative_worlds_with_false_event",
        int(score["negative_worlds_with_false_event"]),
    )
    maximum("maximum_false_event_wilson_upper95", score["false_event_wilson_upper95"])
    if not checks:
        raise RuntimeError("frozen transfer plan has no recognized success criteria")
    return {
        "decision": "pass" if all(item["passed"] for item in checks.values()) else "fail",
        "checks": checks,
    }


def _diagnostic_coverage(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    source_rechecks = []
    for result in results:
        for diagnostic in result.get("pair_diagnostics", ()):
            if diagnostic.get("source_dedup_similarity") is not None:
                source_rechecks.append(diagnostic)
    return {
        "support_observations": sum(len(result.get("support_observations", ())) for result in results),
        "worlds_with_support_observation": sum(
            bool(result.get("support_observations")) for result in results
        ),
        "source_return_contradictions": sum(
            len(result.get("source_contradictions", ())) for result in results
        ),
        "worlds_with_source_return_contradiction": sum(
            bool(result.get("source_contradictions")) for result in results
        ),
        "stable_source_turnover_releases": sum(
            len(result.get("released_stable_source_turnovers", ())) for result in results
        ),
        "worlds_with_stable_source_turnover_release": sum(
            bool(result.get("released_stable_source_turnovers")) for result in results
        ),
        "worlds_with_tracker_actor_contamination": sum(
            bool(result.get("contaminated_tracks")) for result in results
        ),
        "source_lineage_appearance_rechecks": len(source_rechecks),
        "source_lineage_rechecks_suppressed": sum(
            str(item.get("reason") or "").endswith("consumed_source_lineage")
            for item in source_rechecks
        ),
        "source_lineage_rechecks_allowed": sum(
            not str(item.get("reason") or "").endswith("consumed_source_lineage")
            for item in source_rechecks
        ),
        "source_lineage_recheck_similarities": [
            float(item["source_dedup_similarity"]) for item in source_rechecks
        ],
    }


def _coverage_acceptance(
    coverage: dict[str, Any],
    criteria: dict[str, Any],
) -> dict[str, Any]:
    checks: dict[str, dict[str, Any]] = {}
    supported = {
        "minimum_support_observations": "support_observations",
        "minimum_worlds_with_support_observation": "worlds_with_support_observation",
        "minimum_source_return_contradictions": "source_return_contradictions",
        "minimum_worlds_with_source_return_contradiction": "worlds_with_source_return_contradiction",
        "minimum_stable_source_turnover_releases": "stable_source_turnover_releases",
        "minimum_worlds_with_stable_source_turnover_release": "worlds_with_stable_source_turnover_release",
        "minimum_source_lineage_appearance_rechecks": "source_lineage_appearance_rechecks",
        "minimum_source_lineage_rechecks_allowed": "source_lineage_rechecks_allowed",
        "minimum_source_lineage_rechecks_suppressed": "source_lineage_rechecks_suppressed",
        "minimum_worlds_with_tracker_actor_contamination": "worlds_with_tracker_actor_contamination",
    }
    for criterion, field in supported.items():
        if criterion not in criteria:
            continue
        required = int(criteria[criterion])
        actual = int(coverage[field])
        checks[criterion] = {
            "required": required,
            "actual": actual,
            "passed": actual >= required,
        }
    if not checks:
        return {"decision": "not_required", "checks": {}}
    return {
        "decision": "pass" if all(item["passed"] for item in checks.values()) else "fail",
        "checks": checks,
    }


def _baseline_comparison(
    candidate_score: dict[str, Any],
    baseline_score: dict[str, Any],
    criteria: dict[str, Any],
) -> dict[str, Any]:
    """Compare a successor against a frozen baseline on identical transfer streams."""

    deltas = {
        "matched_events": int(candidate_score["matched_events"])
        - int(baseline_score["matched_events"]),
        "recall": float(candidate_score["recall"]) - float(baseline_score["recall"]),
        "false_events": int(candidate_score["false_events"])
        - int(baseline_score["false_events"]),
        "wrong_actor_pair_events": int(candidate_score["wrong_actor_pair_events"])
        - int(baseline_score["wrong_actor_pair_events"]),
        "contaminated_endpoint_events": int(candidate_score["contaminated_endpoint_events"])
        - int(baseline_score["contaminated_endpoint_events"]),
    }
    checks: dict[str, dict[str, Any]] = {}
    minimums = {
        "minimum_matched_event_gain": "matched_events",
        "minimum_recall_gain": "recall",
    }
    maximums = {
        "maximum_false_event_increase": "false_events",
        "maximum_wrong_actor_pair_event_increase": "wrong_actor_pair_events",
        "maximum_contaminated_endpoint_event_increase": "contaminated_endpoint_events",
    }
    for criterion, field in minimums.items():
        if criterion not in criteria:
            continue
        required = float(criteria[criterion])
        actual = float(deltas[field])
        checks[criterion] = {
            "required": required,
            "actual": actual,
            "passed": actual >= required,
        }
    for criterion, field in maximums.items():
        if criterion not in criteria:
            continue
        required = float(criteria[criterion])
        actual = float(deltas[field])
        checks[criterion] = {
            "required": required,
            "actual": actual,
            "passed": actual <= required,
        }
    return {
        "decision": (
            "not_required"
            if not checks
            else "pass" if all(item["passed"] for item in checks.values()) else "fail"
        ),
        "deltas": deltas,
        "checks": checks,
    }


def _compact_score(score: dict[str, Any]) -> dict[str, Any]:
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
    predictions = score["matched_events"] + score["false_events"]
    compact["false_event_wilson_upper95"] = (
        None if predictions == 0 else _wilson_upper(score["false_events"], predictions)
    )
    return compact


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
    base_seed: int = 20260906,
    capture_pair_diagnostics: bool = False,
    appearance_sequence_timing: str = "global_actor",
    appearance_occlusion_mix_strength: float = 0.0,
    appearance_crowd_overlap_drop_threshold: float | None = None,
    use_detection_appearance_tracker: bool = False,
    support_untracked_detections: bool | None = None,
    use_oracle_tracker: bool = False,
    use_oracle_local_identity: bool = False,
    passage_reject_source_return_after_arrival: bool | None = None,
    passage_latch_identity_rejection: bool = False,
    passage_retry_pending_pair_on_gallery_growth: bool = False,
    disable_physical_entry_appearance_override: bool = False,
    passage_decision_delay_ms_override: float | None = None,
    passage_settle_all_evidence: bool = False,
    passage_source_departure_probation: bool = False,
    passage_suppress_recent_local_turnover: bool = False,
    passage_turnover_requires_resurrection: bool = False,
    anonymous_occurrence_only: bool = False,
    physical_arrival_raw_lineage: bool = False,
    physical_arrival_record_discontinuity: bool = False,
    physical_relabel_local_competition: bool = False,
    raw_source_suppress_stable_while_active_even_if_contested: bool | None = None,
    raw_source_release_stable_on_dissimilar_turnover: bool = False,
    include_runtime_results: bool = False,
    diagnostic_world_ids: Sequence[str] = (),
    generator: str = "generate_crowded_worlds",
    camera_uncertainty: str = "none",
    reuse_appearance_identities: bool = False,
) -> dict[str, Any]:
    candidate, candidate_provenance = load_research_candidate(
        candidate_path,
        require_frozen=True,
    )
    candidate_extensions = research_system_extensions(candidate)
    effective_support_untracked_detections = (
        candidate_extensions["support_untracked_detections"]
        if support_untracked_detections is None
        else bool(support_untracked_detections)
    )
    effective_reject_source_return_after_arrival = (
        candidate_extensions["reject_source_return_after_arrival"]
        if passage_reject_source_return_after_arrival is None
        else bool(passage_reject_source_return_after_arrival)
    )
    if physical_arrival_raw_lineage and not anonymous_occurrence_only:
        raise ValueError(
            "raw-lineage physical arrival ownership requires anonymous occurrence mode"
        )
    structural_arrival_modes = sum(
        bool(value)
        for value in (
            physical_arrival_raw_lineage,
            physical_arrival_record_discontinuity,
            physical_relabel_local_competition,
        )
    )
    if (
        physical_arrival_record_discontinuity or physical_relabel_local_competition
    ) and not anonymous_occurrence_only:
        raise ValueError("structural relabel handling requires anonymous occurrence mode")
    if structural_arrival_modes > 1:
        raise ValueError(
            "raw-lineage ownership, record-discontinuity suppression, and local relabel "
            "competition are mutually exclusive"
        )
    embeddings, appearance_provenance = _load_appearance_caches(appearance_paths)
    if appearance_sequence_timing not in {"global_actor", "camera_local_visibility"}:
        raise ValueError(
            "appearance_sequence_timing must be 'global_actor' or 'camera_local_visibility'"
        )

    config = json.loads(config_path.read_text(encoding="utf-8"))
    cameras = installed_research_cameras()
    scene = Scene()
    policy = policy_from_candidate(base_policy_for_candidate(config, candidate), candidate)
    tracker_args = _tracker_args(tracker_path)
    if generator == "generate_crowded_worlds":
        worlds = generate_crowded_worlds(count, split=split, base_seed=base_seed)
    elif generator == "generate_archive_failure_family_worlds":
        worlds = generate_archive_failure_family_worlds(
            count,
            split=split,
            base_seed=base_seed,
        )
    elif generator == "generate_reverse_edge_linger_worlds":
        worlds = generate_reverse_edge_linger_worlds(
            count,
            split=split,
            base_seed=base_seed,
        )
    elif generator == "generate_slow_passage_worlds":
        worlds = generate_slow_passage_worlds(
            count,
            split=split,
            base_seed=base_seed,
        )
    else:
        raise ValueError(f"unsupported world generator: {generator}")
    requested_world_ids = tuple(dict.fromkeys(str(value) for value in diagnostic_world_ids))
    selected_world_ids = set(requested_world_ids)
    if selected_world_ids:
        available_world_ids = {str(world.world_id) for world in worlds}
        missing_world_ids = sorted(selected_world_ids - available_world_ids)
        if missing_world_ids:
            raise ValueError(
                "diagnostic world ids are not present in the generated population: "
                + ", ".join(missing_world_ids)
            )
    required_identities = sum(len(world.actors) for world in worlds)
    if not reuse_appearance_identities and len(embeddings) < required_identities:
        raise RuntimeError(
            f"{len(worlds)} generated worlds require {required_identities} appearance identities, "
            f"but only {len(embeddings)} are available"
        )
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
    stream_manifest: list[dict[str, Any]] = []
    identity_cursor = 0
    for world in worlds:
        # The doorway is fixed in world coordinates but its image-space handoff
        # zones move with the sampled camera pose.  Calibrating once from the
        # installed cameras and then reusing those zones after perturbing a
        # camera silently turns a camera-uncertainty test into a calibration-
        # error test.  Reproject the same synthetic doorway for every world.
        world_cameras, world_calibration = _world_camera_context(
            installed_cameras=cameras,
            scene=scene,
            camera_uncertainty=camera_uncertainty,
            world_seed=world.seed,
        )
        bank: dict[str, dict[str, np.ndarray]] = {}
        appearance_indices: list[int] = []
        for actor in world.actors:
            appearance_index = (
                identity_cursor % len(embeddings)
                if reuse_appearance_identities
                else identity_cursor
            )
            identity_cursor += 1
            appearance_indices.append(appearance_index)
            bank[actor.actor_id] = {
                "outside": embeddings[appearance_index, 0],
                "inside": embeddings[appearance_index, 1],
            }
        # Diagnostic filtering deliberately happens after appearance assignment.
        # This preserves the exact identity indices a world receives in the full
        # generated population while avoiding detector/tracker/runtime work for
        # unrelated worlds.
        if selected_world_ids and str(world.world_id) not in selected_world_ids:
            continue
        stream = generate_crowded_detection_stream(
            world,
            cameras=world_cameras,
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
                "appearance_indices": appearance_indices,
                "appearance_sequence_timing": appearance_sequence_timing,
                "camera_geometry": {
                    role: {
                        "origin": list(camera.origin),
                        "forward": list(camera.forward),
                        "hfov_deg": float(camera.hfov_deg),
                        "hfov_source": camera.hfov_source,
                    }
                    for role, camera in world_cameras.items()
                },
                "handoff_zones": {
                    role: {
                        "minimum_x": float(zone.minimum_x),
                        "maximum_x": float(zone.maximum_x),
                        "minimum_foot_y": float(zone.minimum_foot_y),
                        "maximum_foot_y": float(zone.maximum_foot_y),
                        "minimum_box_height": float(zone.minimum_box_height),
                    }
                    for role, zone in world_calibration.zones.items()
                },
            }
        )
        runtime_kwargs = crowded_runtime_kwargs(
            candidate,
            fallback_zones=world_calibration.zones,
            capture_pair_diagnostics=capture_pair_diagnostics,
        )
        if passage_decision_delay_ms_override is not None:
            runtime_kwargs["passage_decision_delay_ms"] = float(
                passage_decision_delay_ms_override
            )
        if disable_physical_entry_appearance_override:
            runtime_kwargs["passage_physical_entry_gate_appearance_override_threshold"] = None
        if raw_source_suppress_stable_while_active_even_if_contested is not None:
            runtime_kwargs["raw_source_suppress_stable_while_active_even_if_contested"] = bool(
                raw_source_suppress_stable_while_active_even_if_contested
            )
        if passage_suppress_recent_local_turnover:
            runtime_kwargs["passage_suppress_recent_local_turnover"] = True
        if passage_turnover_requires_resurrection:
            runtime_kwargs["passage_turnover_requires_resurrection"] = True
        if anonymous_occurrence_only:
            # Structural research mode: camera-local appearance stabilization
            # remains active, but cross-camera PersonViT is not allowed to veto
            # or assert passage occurrence. The frozen physical motion gates
            # remain active. Identity can be evaluated later as a separate
            # attachment problem.
            runtime_kwargs["passage_physical_occurrence_only"] = True
        if physical_arrival_raw_lineage:
            runtime_kwargs["passage_physical_arrival_raw_lineage"] = True
        if physical_arrival_record_discontinuity:
            runtime_kwargs["passage_physical_arrival_record_discontinuity"] = True
        if physical_relabel_local_competition:
            runtime_kwargs["passage_physical_relabel_local_competition"] = True
        results.append(
            run_crowded_world(
                world,
                cameras=world_cameras,
                zones=world_calibration.zones,
                doorway_lines=None,
                policy=policy,
                tracker_args=tracker_args,
                detection_stream=stream,
                synthetic_appearance_bank=bank,
                appearance_sequence_timing=appearance_sequence_timing,
                use_oracle_tracker=use_oracle_tracker,
                use_oracle_local_identity=use_oracle_local_identity,
                use_detection_appearance_tracker=use_detection_appearance_tracker,
                support_untracked_detections=effective_support_untracked_detections,
                passage_reject_source_return_after_arrival=(
                    effective_reject_source_return_after_arrival
                ),
                passage_latch_identity_rejection=passage_latch_identity_rejection,
                passage_retry_pending_pair_on_gallery_growth=(
                    passage_retry_pending_pair_on_gallery_growth
                ),
                passage_settle_all_evidence=passage_settle_all_evidence,
                passage_source_departure_probation=passage_source_departure_probation,
                raw_source_release_stable_on_dissimilar_turnover=(
                    raw_source_release_stable_on_dissimilar_turnover
                ),
                appearance_occlusion_mix_strength=appearance_occlusion_mix_strength,
                appearance_crowd_overlap_drop_threshold=(
                    appearance_crowd_overlap_drop_threshold
                ),
                **runtime_kwargs,
            )
        )

    score = score_crowded_results(results)
    physical_interval_score = score_crowded_results_physical_interval(results)
    anonymous_physical_interval_score = score_crowded_results_anonymous_physical_interval(results)
    compact_score = _compact_score(score)
    compact_physical_interval_score = _compact_score(physical_interval_score)
    compact_anonymous_physical_interval_score = _compact_score(
        anonymous_physical_interval_score
    )
    appearance_occlusion_stress = None
    if (
        appearance_occlusion_mix_strength > 0.0
        or appearance_crowd_overlap_drop_threshold is not None
    ):
        stress_rows = [
            dict(result.get("appearance_occlusion_stress") or {}) for result in results
        ]
        mixed_observations = sum(int(row.get("mixed_observations", 0)) for row in stress_rows)
        weighted_sum = sum(
            float(row.get("mean_mix_weight", 0.0)) * int(row.get("mixed_observations", 0))
            for row in stress_rows
        )
        actor_pairs: dict[str, int] = {}
        for row in stress_rows:
            for pair, count_value in dict(row.get("actor_pairs") or {}).items():
                actor_pairs[str(pair)] = actor_pairs.get(str(pair), 0) + int(count_value)
        appearance_occlusion_stress = {
            "mix_strength": float(appearance_occlusion_mix_strength),
            "crowd_overlap_drop_threshold": appearance_crowd_overlap_drop_threshold,
            "mixed_observations": mixed_observations,
            "dropped_appearance_observations": sum(
                int(row.get("dropped_appearance_observations", 0)) for row in stress_rows
            ),
            "reused_binding_without_embedding": sum(
                int(row.get("reused_binding_without_embedding", 0)) for row in stress_rows
            ),
            "mean_mix_weight": (
                0.0 if mixed_observations == 0 else weighted_sum / mixed_observations
            ),
            "max_mix_weight": max(
                (float(row.get("max_mix_weight", 0.0)) for row in stress_rows),
                default=0.0,
            ),
            "actor_pairs": actor_pairs,
        }
    research_override_active = any(
        (
            use_detection_appearance_tracker,
            support_untracked_detections is not None,
            passage_reject_source_return_after_arrival is not None,
            passage_latch_identity_rejection,
            passage_retry_pending_pair_on_gallery_growth,
            disable_physical_entry_appearance_override,
            passage_decision_delay_ms_override is not None,
            passage_settle_all_evidence,
            passage_source_departure_probation,
            passage_suppress_recent_local_turnover,
            passage_turnover_requires_resurrection,
            anonymous_occurrence_only,
            physical_arrival_raw_lineage,
            physical_arrival_record_discontinuity,
            physical_relabel_local_competition,
            raw_source_suppress_stable_while_active_even_if_contested is not None,
            raw_source_release_stable_on_dissimilar_turnover,
            bool(selected_world_ids),
            appearance_occlusion_mix_strength > 0.0,
            appearance_crowd_overlap_drop_threshold is not None,
        )
    )
    return {
        "schema_version": 1,
        "purpose": (
            "development-only spent-evidence research override evaluation"
            if research_override_active
            else "frozen candidate transfer evaluation; no parameter tuning permitted"
        ),
        "candidate": {
            "path": str(candidate_path),
            "sha256": _sha256(candidate_path),
            "candidate_id": candidate["candidate_id"],
            "profile_provenance": candidate_provenance,
        },
        "split": {
            "name": split,
            "generator": generator,
            "requested_count": count,
            "generated_world_count": len(worlds),
            "world_count": len(results),
            "base_seed": base_seed,
            "appearance_identity_count": required_identities,
            "diagnostic_world_ids": list(requested_world_ids),
        },
        "appearance_caches": appearance_provenance,
        "appearance_sequence_timing": appearance_sequence_timing,
        "observation_stress": observation_stress,
        "camera_uncertainty": camera_uncertainty,
        "geometry_calibration": "per_world_camera_projection",
        "reuse_appearance_identities": reuse_appearance_identities,
        "local_tracking_mode": (
            "oracle_tracker"
            if use_oracle_tracker
            else (
                "oracle_local_identity"
                if use_oracle_local_identity
                else (
                    "detection_appearance"
                    if use_detection_appearance_tracker
                    else (
                        "production_sfsort_plus_appearance_with_detector_support"
                        if effective_support_untracked_detections
                        else "production_sfsort_plus_appearance"
                    )
                )
            )
        ),
        "support_observation_count": sum(
            len(result.get("support_observations", ())) for result in results
        ),
        "source_contradiction_count": sum(
            len(result.get("source_contradictions", ())) for result in results
        ),
        "source_departure_probation_suppression_count": sum(
            len(result.get("suppressed_source_reappearances", ())) for result in results
        ),
        "source_departure_probation_worlds": [
            {
                "world_id": str(result["world"]["world_id"]),
                "suppressions": list(result.get("suppressed_source_reappearances", ())),
            }
            for result in results
            if result.get("suppressed_source_reappearances")
        ],
        "pending_pair_refresh_attempt_count": sum(
            len(result.get("pending_pair_refresh_attempts", ())) for result in results
        ),
        "pending_pair_refresh_confirmation_count": sum(
            len(result.get("pending_pair_refresh_confirmations", ())) for result in results
        ),
        "pending_pair_refresh_worlds": [
            {
                "world_id": str(result["world"]["world_id"]),
                "attempt_count": len(result.get("pending_pair_refresh_attempts", ())),
                "confirmations": list(result.get("pending_pair_refresh_confirmations", ())),
            }
            for result in results
            if result.get("pending_pair_refresh_attempts")
            or result.get("pending_pair_refresh_confirmations")
        ],
        "identity_rejection_latch_count": sum(
            len(result.get("identity_rejection_latches", ())) for result in results
        ),
        "research_overrides": {
            "support_untracked_detections": support_untracked_detections,
            "passage_decision_delay_ms": passage_decision_delay_ms_override,
            "settle_all_evidence": passage_settle_all_evidence,
            "source_departure_probation": passage_source_departure_probation,
            "suppress_recent_local_turnover": passage_suppress_recent_local_turnover,
            "turnover_requires_resurrection": passage_turnover_requires_resurrection,
            "anonymous_occurrence_only": anonymous_occurrence_only,
            "physical_arrival_raw_lineage": physical_arrival_raw_lineage,
            "physical_arrival_record_discontinuity": (
                physical_arrival_record_discontinuity
            ),
            "physical_relabel_local_competition": physical_relabel_local_competition,
            "raw_source_suppress_stable_while_active_even_if_contested": (
                raw_source_suppress_stable_while_active_even_if_contested
            ),
            "reject_source_return_after_arrival": passage_reject_source_return_after_arrival,
            "latch_identity_rejection": passage_latch_identity_rejection,
            "retry_pending_pair_on_gallery_growth": (
                passage_retry_pending_pair_on_gallery_growth
            ),
            "raw_source_release_stable_on_dissimilar_turnover": (
                raw_source_release_stable_on_dissimilar_turnover
            ),
            "disable_physical_entry_appearance_override": (
                disable_physical_entry_appearance_override
            ),
            "diagnostic_world_ids": list(requested_world_ids),
        },
        "execution_contract": {
            "candidate_path": str(candidate_path),
            "appearance_paths": [str(path) for path in appearance_paths],
            "split": split,
            "count": int(count),
            "base_seed": int(base_seed),
            "observation_stress": observation_stress,
            "appearance_sequence_timing": appearance_sequence_timing,
            "appearance_occlusion_mix_strength": float(appearance_occlusion_mix_strength),
            "appearance_crowd_overlap_drop_threshold": appearance_crowd_overlap_drop_threshold,
            "use_detection_appearance_tracker": bool(use_detection_appearance_tracker),
            "support_untracked_detections": support_untracked_detections,
            "use_oracle_tracker": bool(use_oracle_tracker),
            "use_oracle_local_identity": bool(use_oracle_local_identity),
            "passage_reject_source_return_after_arrival": passage_reject_source_return_after_arrival,
            "passage_latch_identity_rejection": bool(passage_latch_identity_rejection),
            "passage_retry_pending_pair_on_gallery_growth": bool(
                passage_retry_pending_pair_on_gallery_growth
            ),
            "disable_physical_entry_appearance_override": bool(
                disable_physical_entry_appearance_override
            ),
            "passage_decision_delay_ms_override": passage_decision_delay_ms_override,
            "passage_settle_all_evidence": bool(passage_settle_all_evidence),
            "passage_source_departure_probation": bool(passage_source_departure_probation),
            "passage_suppress_recent_local_turnover": bool(
                passage_suppress_recent_local_turnover
            ),
            "passage_turnover_requires_resurrection": bool(
                passage_turnover_requires_resurrection
            ),
            "anonymous_occurrence_only": bool(anonymous_occurrence_only),
            "physical_arrival_raw_lineage": bool(physical_arrival_raw_lineage),
            "physical_arrival_record_discontinuity": bool(
                physical_arrival_record_discontinuity
            ),
            "physical_relabel_local_competition": bool(
                physical_relabel_local_competition
            ),
            "raw_source_suppress_stable_while_active_even_if_contested": (
                raw_source_suppress_stable_while_active_even_if_contested
            ),
            "raw_source_release_stable_on_dissimilar_turnover": bool(
                raw_source_release_stable_on_dissimilar_turnover
            ),
            "diagnostic_world_ids": list(requested_world_ids),
            "generator": generator,
            "camera_uncertainty": camera_uncertainty,
            "reuse_appearance_identities": bool(reuse_appearance_identities),
        },
        "candidate_system_extensions": candidate_extensions,
        "effective_system_extensions": {
            "support_untracked_detections": effective_support_untracked_detections,
            "reject_source_return_after_arrival": (
                effective_reject_source_return_after_arrival
            ),
            "anonymous_occurrence_only": bool(anonymous_occurrence_only),
            "physical_arrival_raw_lineage": bool(physical_arrival_raw_lineage),
            "physical_arrival_record_discontinuity": bool(
                physical_arrival_record_discontinuity
            ),
            "physical_relabel_local_competition": bool(
                physical_relabel_local_competition
            ),
        },
        **(
            {"appearance_occlusion_stress": appearance_occlusion_stress}
            if appearance_occlusion_stress is not None
            else {}
        ),
        "diagnostic_coverage": _diagnostic_coverage(results),
        "score": compact_score,
        "physical_interval_score": compact_physical_interval_score,
        "anonymous_physical_interval_score": compact_anonymous_physical_interval_score,
        "score_semantics": {
            "score": "legacy synthetic scorer: event arrival timestamp within +/-1500 ms of point truth",
            "physical_interval_score": (
                "capture-interval scorer: same-actor, same-direction source-to-arrival interval "
                "overlaps the legacy +/-1500 ms synthetic truth tolerance window"
            ),
            "anonymous_physical_interval_score": (
                "occurrence-only capture-interval scorer: one-to-one direction/cardinality and "
                "source-to-arrival overlap are required; actor identity is diagnostic only"
            ),
        },
        "by_direction": {
            "entry": _direction_slice(score, "entry"),
            "exit": _direction_slice(score, "exit"),
        },
        "physical_interval_by_direction": {
            "entry": _direction_slice(physical_interval_score, "entry"),
            "exit": _direction_slice(physical_interval_score, "exit"),
        },
        "anonymous_physical_interval_by_direction": {
            "entry": _direction_slice(anonymous_physical_interval_score, "entry"),
            "exit": _direction_slice(anonymous_physical_interval_score, "exit"),
        },
        "streams": stream_manifest,
        "world_scores": score["world_scores"],
        "physical_interval_world_scores": physical_interval_score["world_scores"],
        "anonymous_physical_interval_world_scores": (
            anonymous_physical_interval_score["world_scores"]
        ),
        **({"runtime_results": results} if include_runtime_results else {}),
        "fidelity_limits": [
            "External re-identification appearance identities are transfer data, not installed-camera certification footage.",
            "Crowd detector boxes are synthetic articulated-body observations with a deterministic person-occlusion proxy.",
            *(
                [
                    "Per-world camera variation is a broad sensitivity envelope, not a fitted distribution of installed camera geometry or FOV."
                ]
                if camera_uncertainty != "none"
                else []
            ),
            *(
                [
                    "Detection-appearance local tracking is a research-only endpoint admission ablation. It feeds all surviving synthetic person detections through the production appearance stabilizer using one-frame raw IDs; it is not production SFSORT behavior."
                ]
                if use_detection_appearance_tracker
                else []
            ),
            *(
                [
                    "Appearance occlusion stress is an embedding-space contamination proxy driven by image-space overlap; it is not a rendered-pixel or production-PersonViT calibration."
                ]
                if appearance_occlusion_mix_strength > 0.0
                else []
            ),
            *(
                [
                    "Appearance quality gating uses only overlap between surviving person boxes and drops PersonViT measurements at or above the preregistered overlap threshold; the threshold is research-only and not production calibrated."
                ]
                if appearance_crowd_overlap_drop_threshold is not None
                else []
            ),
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


def evaluate_frozen_plan(*, plan_path: Path) -> dict[str, Any]:
    plan = json.loads(plan_path.read_text(encoding="utf-8-sig"))
    if int(plan.get("schema_version", 0)) != 1:
        raise RuntimeError("unsupported frozen transfer plan schema")
    if str(plan.get("status") or "") != "frozen_transfer_plan":
        raise RuntimeError("transfer plan is not marked frozen")
    if not bool(plan.get("created_before_transfer_scoring")):
        raise RuntimeError("transfer plan must state it was created before this transfer scoring")

    candidate_path = _checked_path(dict(plan["candidate"]), label="candidate")
    baseline_path = (
        None
        if plan.get("baseline_candidate") is None
        else _checked_path(dict(plan["baseline_candidate"]), label="baseline candidate")
    )
    appearance_paths = [
        _checked_path(dict(entry), label=f"appearance cache {index}")
        for index, entry in enumerate(plan.get("appearance_caches", ()))
    ]
    appearance_paths.extend(
        _generated_appearance_cache_path(
            dict(entry), label=f"generated appearance cache {index}"
        )
        for index, entry in enumerate(plan.get("generated_appearance_caches", ()))
    )
    if not appearance_paths:
        raise RuntimeError("frozen transfer plan has no appearance caches")
    for index, entry in enumerate(plan.get("appearance_manifests", ())):
        _checked_path(dict(entry), label=f"appearance manifest {index}")
    for index, entry in enumerate(plan.get("supporting_artifacts", ())):
        _checked_path(dict(entry), label=f"supporting artifact {index}")
    config_path = _checked_path(dict(plan["config"]), label="config")
    tracker_path = _checked_path(dict(plan["tracker"]), label="tracker")
    evaluator_path = _checked_path(dict(plan["evaluator"]), label="evaluator")
    harness_path = _checked_path(dict(plan["crowded_harness"]), label="crowded harness")
    if evaluator_path.resolve() != Path(__file__).resolve():
        raise RuntimeError("frozen transfer plan points at a different evaluator file")
    expected_harness = Path(__file__).with_name("crowded_harness.py").resolve()
    if harness_path.resolve() != expected_harness:
        raise RuntimeError("frozen transfer plan points at a different crowded harness file")

    suite = dict(plan["transfer_suite"])
    report = evaluate(
        candidate_path=candidate_path,
        appearance_paths=appearance_paths,
        split=str(suite["split"]),
        count=int(suite["count"]),
        config_path=config_path,
        tracker_path=tracker_path,
        observation_stress=str(suite["observation_stress"]),
        base_seed=int(suite["base_seed"]),
        capture_pair_diagnostics=bool(suite.get("capture_pair_diagnostics", False)),
        appearance_sequence_timing=str(
            suite.get("appearance_sequence_timing", "global_actor")
        ),
        appearance_occlusion_mix_strength=float(
            suite.get("appearance_occlusion_mix_strength", 0.0)
        ),
        appearance_crowd_overlap_drop_threshold=(
            None
            if suite.get("appearance_crowd_overlap_drop_threshold") is None
            else float(suite["appearance_crowd_overlap_drop_threshold"])
        ),
        generator=str(suite["generator"]),
    )
    baseline_report = None
    baseline_acceptance = {"decision": "not_required", "deltas": {}, "checks": {}}
    if baseline_path is not None:
        baseline_report = evaluate(
            candidate_path=baseline_path,
            appearance_paths=appearance_paths,
            split=str(suite["split"]),
            count=int(suite["count"]),
            config_path=config_path,
            tracker_path=tracker_path,
            observation_stress=str(suite["observation_stress"]),
            base_seed=int(suite["base_seed"]),
            capture_pair_diagnostics=bool(suite.get("capture_pair_diagnostics", False)),
            appearance_sequence_timing=str(
                suite.get("appearance_sequence_timing", "global_actor")
            ),
            appearance_occlusion_mix_strength=float(
                suite.get("appearance_occlusion_mix_strength", 0.0)
            ),
            appearance_crowd_overlap_drop_threshold=(
                None
                if suite.get("appearance_crowd_overlap_drop_threshold") is None
                else float(suite["appearance_crowd_overlap_drop_threshold"])
            ),
            generator=str(suite["generator"]),
        )
        if baseline_report["streams"] != report["streams"]:
            raise RuntimeError(
                "paired baseline and successor did not receive identical transfer streams"
            )
        baseline_acceptance = _baseline_comparison(
            report["score"],
            baseline_report["score"],
            dict(plan.get("baseline_criteria", {})),
        )
        report["baseline_comparison"] = {
            "candidate": baseline_report["candidate"],
            "score": baseline_report["score"],
            "by_direction": baseline_report["by_direction"],
            "diagnostic_coverage": baseline_report["diagnostic_coverage"],
            **baseline_acceptance,
        }
    report["frozen_transfer_plan"] = {
        "path": str(plan_path),
        "sha256": _sha256(plan_path),
        "plan_id": str(plan.get("plan_id") or ""),
    }
    metric_acceptance = _acceptance(report["score"], dict(plan["success_criteria"]))
    coverage_acceptance = _coverage_acceptance(
        report["diagnostic_coverage"],
        dict(plan.get("coverage_criteria", {})),
    )
    report["acceptance"] = {
        "decision": (
            "pass"
            if metric_acceptance["decision"] == "pass"
            and coverage_acceptance["decision"] in {"pass", "not_required"}
            and baseline_acceptance["decision"] in {"pass", "not_required"}
            else "fail"
        ),
        "metric_acceptance": metric_acceptance,
        "coverage_acceptance": coverage_acceptance,
        "baseline_acceptance": baseline_acceptance,
    }
    report["policy_after_run"] = str(plan.get("policy_after_run") or "")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--appearance-npz", type=Path, action="append")
    parser.add_argument("--split")
    parser.add_argument("--count", type=int)
    parser.add_argument(
        "--observation-stress",
        choices=("ideal", "modest", "calibrated_v1", "calibrated_v2"),
        default="ideal",
    )
    parser.add_argument(
        "--appearance-sequence-timing",
        choices=("global_actor", "camera_local_visibility"),
        default=None,
    )
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument(
        "--tracker",
        type=Path,
        default=Path("pipeline/src/smartcampus/person/sfsort.yaml"),
    )
    parser.add_argument("--base-seed", type=int, default=20260906)
    parser.add_argument("--capture-pair-diagnostics", action="store_true")
    parser.add_argument("--passage-decision-delay-ms", type=float)
    parser.add_argument("--passage-settle-all-evidence", action="store_true")
    parser.add_argument(
        "--passage-reject-source-return-after-arrival",
        action="store_true",
        default=None,
    )
    parser.add_argument(
        "--passage-suppress-recent-local-turnover",
        action="store_true",
    )
    parser.add_argument(
        "--passage-turnover-requires-resurrection",
        action="store_true",
    )
    parser.add_argument(
        "--anonymous-occurrence-only",
        action="store_true",
        help=(
            "development-only structural screen: use camera-local stabilization but disable "
            "cross-camera appearance pairing for passage occurrence"
        ),
    )
    parser.add_argument(
        "--physical-arrival-raw-lineage",
        action="store_true",
        help=(
            "development-only structural screen: let raw SFSORT lineage own physical "
            "emergence while stable PersonViT IDs remain identity attachments"
        ),
    )
    parser.add_argument(
        "--physical-arrival-record-discontinuity",
        action="store_true",
        help=(
            "development-only structural screen: suppress a stable-ID relabel arrival only "
            "when the continuing raw lineage does not set a new worst reciprocal high-stage "
            "SFSORT association cost"
        ),
    )
    parser.add_argument(
        "--physical-relabel-local-competition",
        action="store_true",
        help=(
            "development-only structural screen: for same-raw stable-ID relabel arrivals, "
            "let a physically valid source compete against local continuation using relative "
            "PersonViT gallery similarity; missing appearance fails open"
        ),
    )
    parser.add_argument(
        "--support-untracked-detections",
        action="store_true",
        default=None,
    )
    parser.add_argument(
        "--camera-uncertainty",
        choices=("none", "sensitivity_v1"),
        default="none",
    )
    parser.add_argument("--reuse-appearance-identities", action="store_true")
    parser.add_argument(
        "--world-id",
        dest="diagnostic_world_ids",
        action="append",
        default=[],
        help=(
            "development-only diagnostic filter; generate the full deterministic population "
            "and preserve appearance assignment, but execute only this world id (repeatable)"
        ),
    )
    parser.add_argument("--include-runtime-results", action="store_true")
    parser.add_argument(
        "--generator",
        choices=(
            "generate_crowded_worlds",
            "generate_archive_failure_family_worlds",
            "generate_reverse_edge_linger_worlds",
            "generate_slow_passage_worlds",
        ),
        default="generate_crowded_worlds",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.plan is not None:
        forbidden = [
            args.candidate,
            args.appearance_npz,
            args.split,
            args.count,
            args.appearance_sequence_timing,
            args.passage_decision_delay_ms,
            args.passage_reject_source_return_after_arrival,
            args.support_untracked_detections,
            args.diagnostic_world_ids or None,
        ]
        if any(value is not None for value in forbidden) or any(
            (
                args.passage_settle_all_evidence,
                args.passage_suppress_recent_local_turnover,
                args.passage_turnover_requires_resurrection,
                args.anonymous_occurrence_only,
                args.physical_arrival_raw_lineage,
                args.physical_arrival_record_discontinuity,
                args.physical_relabel_local_competition,
                args.camera_uncertainty != "none",
                args.reuse_appearance_identities,
                args.include_runtime_results,
            )
        ):
            raise SystemExit("--plan cannot be combined with candidate/split/cache/count overrides")
        report = evaluate_frozen_plan(plan_path=args.plan)
    else:
        if args.candidate is None or not args.appearance_npz or args.split is None or args.count is None:
            raise SystemExit(
                "development mode requires --candidate, --appearance-npz, --split, and --count; "
                "acceptance mode should use --plan"
            )
        report = evaluate(
            candidate_path=args.candidate,
            appearance_paths=args.appearance_npz,
            split=args.split,
            count=args.count,
            config_path=args.config,
            tracker_path=args.tracker,
            observation_stress=args.observation_stress,
            base_seed=args.base_seed,
            capture_pair_diagnostics=args.capture_pair_diagnostics,
            appearance_sequence_timing=(
                args.appearance_sequence_timing or "global_actor"
            ),
            support_untracked_detections=args.support_untracked_detections,
            passage_reject_source_return_after_arrival=(
                args.passage_reject_source_return_after_arrival
            ),
            passage_decision_delay_ms_override=args.passage_decision_delay_ms,
            passage_settle_all_evidence=args.passage_settle_all_evidence,
            passage_suppress_recent_local_turnover=(
                args.passage_suppress_recent_local_turnover
            ),
            passage_turnover_requires_resurrection=(
                args.passage_turnover_requires_resurrection
            ),
            anonymous_occurrence_only=args.anonymous_occurrence_only,
            physical_arrival_raw_lineage=args.physical_arrival_raw_lineage,
            physical_arrival_record_discontinuity=(
                args.physical_arrival_record_discontinuity
            ),
            physical_relabel_local_competition=(
                args.physical_relabel_local_competition
            ),
            diagnostic_world_ids=args.diagnostic_world_ids,
            include_runtime_results=args.include_runtime_results,
            generator=args.generator,
            camera_uncertainty=args.camera_uncertainty,
            reuse_appearance_identities=args.reuse_appearance_identities,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"score": report["score"], "by_direction": report["by_direction"]}, indent=2))


if __name__ == "__main__":
    main()
