"""Read-only evaluation of the frozen staged half-enrollment lifecycle.

Routing never reads reviewer identity labels. Optional truth files are joined
only after each encounter has been routed so they can score purity and returns.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Mapping

from pipeline.recognition.candidate_gallery import _capture_rows
from pipeline.recognition.half_lifecycle import (
    DEFAULT_CANDIDATE_PATH,
    StagedRules,
    build_staged_encounters,
    gallery_embedding_namespace,
    load_full_registry_references,
    route_staged_encounters,
    rules_from_candidate,
)


def load_person_truth(path: Path) -> dict[str, str]:
    """Load source-bound person labels, leaving uncertain rows unresolved."""
    document = json.loads(path.read_text(encoding="utf-8"))
    decisions = document.get("decisions")
    if not isinstance(decisions, list):
        raise ValueError("truth file requires decisions")
    result: dict[str, str] = {}
    for row in decisions:
        if not isinstance(row, dict) or row.get("status") != "person":
            continue
        item_id = row.get("item_id")
        label = row.get("label")
        if not isinstance(item_id, str) or not isinstance(label, str):
            raise ValueError("person truth requires item_id and label")
        prior = result.get(item_id)
        if prior is not None and prior != label:
            raise ValueError("conflicting person truth for one capture")
        result[item_id] = label
    return result


def load_gallery_rows(path: Path) -> list[sqlite3.Row]:
    """Read every retained capture. Truth never selects routing inputs."""
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as database:
        database.row_factory = sqlite3.Row
        database.execute("BEGIN")
        return list(_capture_rows(database))


def load_full_truth_binding(
    binding_path: Path,
    *,
    backend_id: str,
    index_field: str,
) -> dict[str, str]:
    """Map opaque registry route IDs to reviewer person codes after routing."""
    binding = json.loads(binding_path.read_text(encoding="utf-8"))
    if binding.get("embedding_backend") != backend_id:
        raise ValueError("binding backend does not match gallery backend")
    result: dict[str, str] = {}
    for row in binding.get("bindings", []):
        if index_field not in row:
            raise ValueError(f"binding row is missing {index_field!r}")
        code = row.get("person_code")
        if not isinstance(code, str) or not code:
            raise ValueError("binding row requires a person_code")
        route_id = f"registry:{int(row[index_field]):04d}"
        prior = result.get(route_id)
        if prior is not None and prior != code:
            raise ValueError("conflicting reviewer binding for one full identity")
        result[route_id] = code
    return result


def _evidence_counts(
    encounters: list[dict[str, Any]], routed: Mapping[str, Any]
) -> dict[str, Any]:
    """Count retained evidence, not people or unseen opportunities."""
    by_camera: dict[str, Counter] = defaultdict(Counter)
    for event, decision in zip(encounters, routed["trace"], strict=True):
        first = event["rows"][0]
        role = first["camera_role"] if "camera_role" in first.keys() else None
        counts = by_camera[role if role in ("inside", "outside") else "unknown"]
        counts["epochs"] += 1
        if len(event["strong"]) < 2:
            counts["below_two_identity_crops"] += 1
            if decision["action"] == "unresolved":
                counts["unresolved_below_two"] += 1
    return {
        "tracker_epochs": len(encounters),
        "by_camera_role": {role: dict(counts) for role, counts in by_camera.items()},
        "single_crop_epochs": sum(len(e["rows"]) == 1 for e in encounters),
        "identity_grade_crops": sum(len(e["strong"]) for e in encounters),
        "epochs_below_two_identity_crops": sum(len(e["strong"]) < 2 for e in encounters),
        "single_epoch_profiles": sum(
            len(profile["encounter_ids"]) == 1 for profile in routed["half_profile_states"]
        ),
        "profile_states": dict(Counter(p["state"] for p in routed["half_profile_states"])),
        "actions": dict(Counter(t["action"] for t in routed["trace"])),
        "unresolved_reasons": dict(Counter(
            t["reason"] for t in routed["trace"] if t["action"] == "unresolved"
        )),
    }


def _aggregate_only(result: Mapping[str, Any]) -> dict[str, Any]:
    """Keep anonymous counts; never emit capture, profile, or reviewer IDs."""
    return {
        key: result[key] for key in (
            "candidate_id", "routing_input_captures", "full_profiles_loaded",
            "half_profiles", "locked_half_profiles", "saved_evidence",
            "reviewed_person_captures", "unreviewed_or_unresolved_captures",
            "half_profiles_without_reviewed_person", "metrics", "human_attestation",
        )
    }


def replay_staged_half_enrollment(
    datasets: list[list[Mapping[str, Any]]],
    full_references: dict[str, list[Any]],
    *,
    rules: StagedRules,
    truths: list[dict[str, str]] | None = None,
    full_truth_labels: dict[str, str] | None = None,
    creation_min: int | None = None,
    candidate_id: str = "staged-half",
) -> dict[str, Any]:
    """Route all captures first; use optional truth only for evaluation metrics."""
    if truths is not None and len(truths) != len(datasets):
        raise ValueError("truth and dataset counts must match")
    encounters = build_staged_encounters(datasets, rules=rules)
    routed = route_staged_encounters(
        encounters,
        full_references,
        rules=rules,
        creation_min=creation_min,
        candidate_id=candidate_id,
    )
    full_truth_labels = full_truth_labels or {}
    unknown_full_truth_routes = set(full_truth_labels) - set(full_references)
    if unknown_full_truth_routes:
        raise ValueError("truth binding references full identities absent from routing")
    truth_profile = {
        person: f"full:{route_id}"
        for route_id, person in full_truth_labels.items()
    }
    profile_truth = {
        f"full:{route_id}": (
            {full_truth_labels[route_id]}
            if route_id in full_truth_labels
            else set()
        )
        for route_id in full_references
    }
    for profile in routed["half_profile_states"]:
        profile_truth[str(profile["profile_id"])] = set()
    metrics: dict[str, int] = defaultdict(int)
    dataset_metrics: dict[int, dict[str, int]] = defaultdict(
        lambda: defaultdict(int)
    )
    trace: list[dict[str, Any]] = []

    for encounter, decision in zip(encounters, routed["trace"], strict=True):
        dataset_index = int(encounter["dataset_index"])
        if (
            int(decision["dataset_index"]) != dataset_index
            or str(decision["encounter_id"]) != str(encounter["encounter_id"])
        ):
            raise RuntimeError("staged routing order changed during truth scoring")
        truth = {} if truths is None else truths[dataset_index]
        truth_labels = {
            truth[str(row["capture_id"])]
            for row in encounter["rows"]
            if str(row["capture_id"]) in truth
        }
        evidence_truth_labels = {
            truth[str(row["capture_id"])]
            for row, _vector in encounter["strong"]
            if str(row["capture_id"]) in truth
        }
        person = next(iter(truth_labels)) if len(truth_labels) == 1 else None
        was_established = person is not None and person in truth_profile
        expected = None if person is None else truth_profile.get(person)
        target = decision["target"]

        # Truth enters only after the routing decision above is complete.
        if isinstance(target, str) and target.startswith("half:") and evidence_truth_labels:
            profile_truth.setdefault(target, set()).update(evidence_truth_labels)

        if person is not None:
            if not was_established:
                if target is not None:
                    owner = profile_truth.get(target, set())
                    if target.startswith("full:") and not owner:
                        metrics["unscored_full_admissions"] += 1
                        dataset_metrics[dataset_index][
                            "unscored_full_admissions"
                        ] += 1
                    elif owner == {person}:
                        truth_profile[person] = target
                        metrics["established_people"] += 1
                        dataset_metrics[dataset_index]["established_people"] += 1
                    else:
                        metrics["wrong_person_admissions"] += 1
                        dataset_metrics[dataset_index]["wrong_person_admissions"] += 1
            else:
                metrics["return_events"] += 1
                dataset_metrics[dataset_index]["return_events"] += 1
                if target == expected:
                    metrics["correct_returns"] += 1
                    dataset_metrics[dataset_index]["correct_returns"] += 1
                elif target is None:
                    metrics["unresolved_returns"] += 1
                    dataset_metrics[dataset_index]["unresolved_returns"] += 1
                elif target.startswith("half:"):
                    owner = profile_truth.get(target, set())
                    if owner == {person}:
                        metrics["duplicate_returns"] += 1
                        dataset_metrics[dataset_index]["duplicate_returns"] += 1
                    else:
                        metrics["wrong_person_returns"] += 1
                        dataset_metrics[dataset_index]["wrong_person_returns"] += 1
                else:
                    metrics["wrong_person_returns"] += 1
                    dataset_metrics[dataset_index]["wrong_person_returns"] += 1

        trace.append({
            "dataset_index": dataset_index,
            "encounter_id": encounter["encounter_id"],
            "truth": sorted(truth_labels),
            "identity_evidence_truth": sorted(evidence_truth_labels),
            "reviewed_person": person,
            "strong": int(decision["strong"]),
            "action": decision["action"],
            "target": target,
            "created_here": bool(decision["created_here"]),
            "reason": decision["reason"],
            "full_best": decision["full_best"],
            "half_best": decision["half_best"],
        })

    mixed = {
        profile_id: sorted(labels)
        for profile_id, labels in profile_truth.items()
        if profile_id.startswith("half:") and len(labels) > 1
    }
    duplicate_people: dict[str, list[str]] = defaultdict(list)
    for profile_id, labels in profile_truth.items():
        if len(labels) == 1:
            duplicate_people[next(iter(labels))].append(profile_id)
    duplicate_people = {
        person: profiles
        for person, profiles in duplicate_people.items()
        if len(profiles) > 1
    }
    reviewed_person_capture_count = (
        0
        if truths is None
        else sum(
            str(row["capture_id"]) in truths[index]
            for index, rows in enumerate(datasets)
            for row in rows
        )
    )
    profile_states = [
        {
            **profile,
            "reviewed_truth": sorted(
                profile_truth.get(str(profile["profile_id"]), set())
            ),
        }
        for profile in routed["half_profile_states"]
    ]
    return {
        **{key: value for key, value in routed.items() if key not in {"trace", "half_profile_states"}},
        "saved_evidence": _evidence_counts(encounters, routed),
        "full_profiles_with_truth_binding": len(full_truth_labels),
        "reviewed_person_captures": reviewed_person_capture_count,
        "unreviewed_or_unresolved_captures": (
            sum(len(rows) for rows in datasets) - reviewed_person_capture_count
        ),
        "half_profile_states": profile_states,
        "mixed_reviewed_encounters": sum(
            len(row["truth"]) > 1 for row in trace
        ),
        "half_profiles_without_reviewed_person": sum(
            not profile_truth.get(str(profile["profile_id"]), set())
            for profile in routed["half_profile_states"]
        ),
        "mixed_half_profiles": mixed,
        "duplicate_people": duplicate_people,
        "metrics": dict(metrics),
        "dataset_metrics": {
            str(index): dict(values)
            for index, values in dataset_metrics.items()
        },
        "trace": trace,
        "truth_used_for_routing": False,
        "human_attestation": False,
        "caution": (
            "Optional truth labels score routing after the fact. They do not "
            "select captures, create profiles or choose matches. Unreviewed "
            "profiles remain visible and are not counted as pure by omission."
        ),
    }


def _write_private_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as output:
        if os.name != "nt":
            os.fchmod(output.fileno(), 0o600)
        output.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate",
        type=Path,
        default=DEFAULT_CANDIDATE_PATH,
    )
    parser.add_argument("--gallery", type=Path, action="append", required=True)
    parser.add_argument("--truth", type=Path, action="append")
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--binding", type=Path)
    parser.add_argument("--binding-index-field")
    parser.add_argument("--creation-min", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--aggregate-only", action="store_true",
        help="Emit anonymous counts only, including to --output; no source IDs or truth labels.",
    )
    args = parser.parse_args()

    if args.truth is not None and len(args.truth) != len(args.gallery):
        raise ValueError("--truth count must match --gallery count")
    candidate_id, rules = rules_from_candidate(args.candidate)
    datasets = [load_gallery_rows(path) for path in args.gallery]
    backend_id, embedding_dim = gallery_embedding_namespace(datasets)
    truths = (
        None
        if args.truth is None
        else [load_person_truth(path) for path in args.truth]
    )
    if (args.binding is None) != (args.binding_index_field is None):
        raise ValueError("--binding and --binding-index-field must be provided together")
    full_references = load_full_registry_references(
        args.registry,
        backend_id=backend_id,
        embedding_dim=embedding_dim,
    )
    full_truth_labels = (
        {}
        if args.binding is None
        else load_full_truth_binding(
            args.binding,
            backend_id=backend_id,
            index_field=args.binding_index_field,
        )
    )
    result = replay_staged_half_enrollment(
        datasets,
        full_references,
        rules=rules,
        truths=truths,
        full_truth_labels=full_truth_labels,
        creation_min=args.creation_min,
        candidate_id=candidate_id,
    )
    if args.aggregate_only:
        result = _aggregate_only(result)
    if args.output is not None:
        protected = {
            args.candidate.resolve(),
            args.registry.resolve(),
            *(path.resolve() for path in args.gallery),
            *(path.resolve() for path in (args.truth or [])),
            *(
                [args.binding.resolve()]
                if args.binding is not None
                else []
            ),
        }
        if args.output.resolve() in protected:
            raise ValueError("output must not overwrite an input")
        _write_private_json(args.output, result)
    summary = {
        key: value
        for key, value in result.items()
        if key != "trace"
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
