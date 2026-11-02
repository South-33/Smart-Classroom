"""Read-only evaluation of the frozen staged half-enrollment lifecycle.

Routing never reads reviewer identity labels. Optional truth files are joined
only after each encounter has been routed so they can score purity and returns.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Mapping

import numpy as np

from pipeline.recognition.candidate_gallery import _capture_rows
from pipeline.recognition.candidate_profiles import capture_quality


DEFAULT_CANDIDATE_PATH = Path(__file__).with_name("staged_half_candidate_v2.json")


@dataclass(frozen=True, slots=True)
class StagedRules:
    full_match: float
    provisional_match: float
    mature_match: float
    locked_match: float
    margin: float
    novelty_ceiling: float
    norm_floor: float
    consistency: float
    provisional_creation_min: int
    mature_min: int


@dataclass(slots=True)
class HalfProfile:
    profile_id: str
    references: list[np.ndarray]
    reference_capture_ids: list[str]
    state: str = "provisional"
    truth_labels: set[str] = field(default_factory=set)
    encounter_ids: list[str] = field(default_factory=list)


def _unit(values: Any, *, dimension: int | None = None) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float32).reshape(-1)
    if not len(vector) or not np.all(np.isfinite(vector)):
        raise ValueError("embedding must be finite and nonempty")
    if dimension is not None and len(vector) != dimension:
        raise ValueError("embedding dimension changed")
    norm = float(np.linalg.norm(vector))
    if norm <= 0.0:
        raise ValueError("embedding norm must be positive")
    return vector / norm


def _row_vector(row: Mapping[str, Any]) -> np.ndarray:
    return _unit(
        np.frombuffer(
            row["embedding"],
            dtype="<f4",
            count=int(row["embedding_dim"]),
        )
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
    with sqlite3.connect(path) as database:
        database.row_factory = sqlite3.Row
        database.execute("BEGIN")
        return list(_capture_rows(database))


def load_full_registry_references(
    registry_path: Path,
    *,
    backend_id: str,
    embedding_dim: int,
) -> dict[str, list[np.ndarray]]:
    """Load every enabled compatible full identity using opaque route IDs."""
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    stores = [
        item
        for item in registry.get("stores", [])
        if item.get("embedding_backend") == backend_id
    ]
    if len(stores) != 1:
        raise ValueError("registry must resolve exactly one compatible enrollment backend")
    identities = stores[0].get("identities") or []
    result: dict[str, list[np.ndarray]] = {}
    for index, identity in enumerate(identities):
        if not bool(identity.get("enabled", True)):
            continue
        embeddings = identity.get("embeddings") or []
        samples = identity.get("samples") or []
        indices = list(range(len(embeddings)))
        templates = [
            index
            for index, sample in enumerate(samples)
            if bool(sample.get("is_template"))
        ]
        if len(templates) >= 2:
            indices = templates
        vectors = [
            _unit(embeddings[reference_index], dimension=embedding_dim)
            for reference_index in indices
        ]
        if not vectors:
            raise ValueError("enabled full identity has no usable references")
        result[f"registry:{index:04d}"] = vectors
    return result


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


def gallery_embedding_namespace(
    datasets: list[list[Mapping[str, Any]]],
) -> tuple[str, int]:
    namespaces = {
        (str(row["backend_id"]), int(row["embedding_dim"]))
        for rows in datasets
        for row in rows
    }
    if len(namespaces) != 1:
        raise ValueError("staged replay requires one embedding namespace")
    return next(iter(namespaces))


def rules_from_candidate(path: Path) -> tuple[str, StagedRules]:
    document = json.loads(path.read_text(encoding="utf-8"))
    rules = document.get("rules") or {}
    full = rules.get("full_identity") or {}
    half = rules.get("half_identity") or {}
    evidence = rules.get("identity_evidence") or {}
    full_margin = float(full["rival_margin"])
    half_margin = float(half["rival_margin"])
    if abs(full_margin - half_margin) > 1e-9:
        raise ValueError("frozen full and half rival margins must agree")
    staged = StagedRules(
        full_match=float(full["match_threshold"]),
        provisional_match=float(half["provisional_match_threshold"]),
        mature_match=float(half["mature_match_threshold"]),
        locked_match=float(
            half.get("locked_match_threshold", half["mature_match_threshold"])
        ),
        margin=full_margin,
        novelty_ceiling=float(full["novelty_ceiling"]),
        norm_floor=float(evidence["embedding_norm_min"]),
        consistency=float(evidence["chronological_same_track_consistency"]),
        provisional_creation_min=int(half["provisional_creation_min_strong"]),
        mature_min=int(half["mature_single_encounter_min_strong"]),
    )
    if staged.provisional_creation_min < 1 or staged.mature_min < staged.provisional_creation_min:
        raise ValueError("invalid frozen staged profile counts")
    candidate_id = document.get("candidate_id")
    if not isinstance(candidate_id, str) or not candidate_id:
        raise ValueError("frozen candidate requires candidate_id")
    return candidate_id, staged


def build_staged_encounters(
    datasets: list[list[Mapping[str, Any]]],
    *,
    rules: StagedRules,
) -> list[dict[str, Any]]:
    """Build encounter evidence without reading any identity truth."""
    result: list[dict[str, Any]] = []
    dimensions: set[tuple[str, int]] = set()
    for dataset_index, rows in enumerate(datasets):
        grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for row in rows:
            grouped[str(row["encounter_id"])].append(row)
            dimensions.add((str(row["backend_id"]), int(row["embedding_dim"])))
        for encounter_id, encounter_rows in grouped.items():
            encounter_rows.sort(
                key=lambda row: (
                    float(row["created_at"]),
                    int(row["capture_sequence"]),
                )
            )
            accepted: list[tuple[Mapping[str, Any], np.ndarray]] = []
            for row in encounter_rows:
                if not capture_quality(row)["eligible"]:
                    continue
                vector = _row_vector(row)
                if any(
                    float(seed_vector @ vector) < rules.consistency
                    for _seed_row, seed_vector in accepted[:2]
                ):
                    continue
                accepted.append((row, vector))
            strong = [
                (row, vector)
                for row, vector in accepted
                if row["embedding_norm"] is not None
                and float(row["embedding_norm"]) >= rules.norm_floor
            ]
            result.append(
                {
                    "dataset_index": dataset_index,
                    "encounter_id": encounter_id,
                    "created_at": min(
                        float(row["created_at"]) for row in encounter_rows
                    ),
                    "rows": encounter_rows,
                    "strong": strong,
                }
            )
    if len(dimensions) > 1:
        raise ValueError("staged replay requires one embedding namespace")
    result.sort(
        key=lambda item: (
            float(item["created_at"]),
            int(item["dataset_index"]),
            str(item["encounter_id"]),
        )
    )
    return result


def _score(query: np.ndarray, references: list[np.ndarray]) -> float:
    return float((query @ np.stack(references).T).max())


def replay_staged_half_enrollment(
    datasets: list[list[Mapping[str, Any]]],
    full_references: dict[str, list[np.ndarray]],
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
    creation_min = (
        rules.provisional_creation_min
        if creation_min is None
        else int(creation_min)
    )
    if creation_min < rules.provisional_creation_min:
        raise ValueError("creation minimum cannot be looser than the frozen candidate")

    encounters = build_staged_encounters(datasets, rules=rules)
    half: dict[str, HalfProfile] = {}
    next_half = 1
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
    metrics: dict[str, int] = defaultdict(int)
    dataset_metrics: dict[int, dict[str, int]] = defaultdict(
        lambda: defaultdict(int)
    )
    trace: list[dict[str, Any]] = []

    for encounter in encounters:
        dataset_index = int(encounter["dataset_index"])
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
        strong = encounter["strong"]
        query = (
            np.stack([vector for _row, vector in strong])
            if strong
            else None
        )
        target = None
        action = "unresolved"
        reason = "no_identity_grade_capture"
        full_ranked: list[tuple[str, float]] = []
        half_ranked: list[tuple[str, float]] = []
        created_here = False

        if query is not None:
            full_ranked = sorted(
                (
                    (person_code, _score(query, refs))
                    for person_code, refs in full_references.items()
                ),
                key=lambda item: (-item[1], item[0]),
            )
            half_ranked = sorted(
                (
                    (profile_id, _score(query, profile.references))
                    for profile_id, profile in half.items()
                ),
                key=lambda item: (-item[1], item[0]),
            )
            competitors = [
                (f"full:{route_id}", value, rules.full_match)
                for route_id, value in full_ranked
            ] + [
                (
                    profile_id,
                    value,
                    (
                        rules.locked_match
                        if half[profile_id].state == "locked"
                        else rules.mature_match
                        if half[profile_id].state == "mature"
                        else rules.provisional_match
                    ),
                )
                for profile_id, value in half_ranked
            ]
            competitors.sort(key=lambda item: (-item[1], item[0]))
            if competitors:
                best_id, best_value, best_threshold = competitors[0]
                second_value = (
                    competitors[1][1] if len(competitors) > 1 else -1.0
                )
                if (
                    best_value >= best_threshold
                    and best_value - second_value >= rules.margin
                ):
                    target = best_id
                    if target.startswith("full:"):
                        action = "match_full"
                        reason = "clear_full_match"
                    else:
                        profile = half[target]
                        action = (
                            "match_locked"
                            if profile.state == "locked"
                            else "match_mature"
                            if profile.state == "mature"
                            else "match_provisional"
                        )
                        reason = "clear_half_match"
                        if profile.state == "mature":
                            profile.state = "locked"
                            action = "lock_half"
                            reason = "independent_return_confirms_mature_profile"
                        elif (
                            profile.state == "provisional"
                            and len(strong) >= rules.mature_min
                        ):
                            profile.references = [
                                vector
                                for _row, vector in strong[: rules.mature_min]
                            ]
                            profile.reference_capture_ids = [
                                str(row["capture_id"])
                                for row, _vector in strong[: rules.mature_min]
                            ]
                            profile.state = "locked"
                            action = "lock_half"
                            reason = (
                                "strict_return_supplies_mature_reference"
                            )
                        profile.encounter_ids.append(encounter["encounter_id"])

            if target is None:
                full_best = full_ranked[0][1] if full_ranked else -1.0
                half_best = half_ranked[0][1] if half_ranked else -1.0
                if full_best > rules.novelty_ceiling:
                    reason = "full_identity_gray_zone"
                elif half_best >= rules.mature_match:
                    reason = "half_identity_gray_zone"
                elif len(strong) < creation_min:
                    reason = "insufficient_creation_evidence"
                else:
                    profile_id = f"half:{next_half:04d}"
                    next_half += 1
                    profile = HalfProfile(
                        profile_id=profile_id,
                        references=[
                            vector
                            for _row, vector in strong[: rules.mature_min]
                        ],
                        reference_capture_ids=[
                            str(row["capture_id"])
                            for row, _vector in strong[: rules.mature_min]
                        ],
                        state=(
                            "mature"
                            if len(strong) >= rules.mature_min
                            else "provisional"
                        ),
                        encounter_ids=[encounter["encounter_id"]],
                    )
                    half[profile_id] = profile
                    profile_truth[profile_id] = set()
                    target = profile_id
                    created_here = True
                    action = "create_provisional"
                    reason = "consistent_novel_capture_bundle"

        # Truth enters only after the routing decision above is complete.
        if target in half and evidence_truth_labels:
            profile_truth.setdefault(target, set()).update(evidence_truth_labels)
            half[target].truth_labels.update(evidence_truth_labels)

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

        trace.append(
            {
                "dataset_index": dataset_index,
                "encounter_id": encounter["encounter_id"],
                "truth": sorted(truth_labels),
                "identity_evidence_truth": sorted(evidence_truth_labels),
                "reviewed_person": person,
                "strong": len(strong),
                "action": action,
                "target": target,
                "created_here": created_here,
                "reason": reason,
                "full_best": full_ranked[:2],
                "half_best": half_ranked[:2],
            }
        )

    mixed = {
        profile_id: sorted(profile.truth_labels)
        for profile_id, profile in half.items()
        if len(profile.truth_labels) > 1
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
    return {
        "candidate_id": candidate_id,
        "constants": {
            "full_match": rules.full_match,
            "provisional_match": rules.provisional_match,
            "mature_match": rules.mature_match,
            "locked_match": rules.locked_match,
            "margin": rules.margin,
            "novelty_ceiling": rules.novelty_ceiling,
            "norm_floor": rules.norm_floor,
            "creation_consistency": rules.consistency,
            "creation_min": creation_min,
            "mature_min": rules.mature_min,
        },
        "routing_input_captures": sum(len(rows) for rows in datasets),
        "full_profiles_loaded": len(full_references),
        "full_profiles_with_truth_binding": len(full_truth_labels),
        "reviewed_person_captures": reviewed_person_capture_count,
        "unreviewed_or_unresolved_captures": (
            sum(len(rows) for rows in datasets) - reviewed_person_capture_count
        ),
        "half_profiles": len(half),
        "half_profile_states": [
            {
                "profile_id": profile.profile_id,
                "state": profile.state,
                "encounter_ids": list(profile.encounter_ids),
                "reference_capture_ids": list(profile.reference_capture_ids),
                "reviewed_truth": sorted(profile.truth_labels),
            }
            for profile in sorted(
                half.values(),
                key=lambda item: item.profile_id,
            )
        ],
        "mixed_reviewed_encounters": sum(
            len(row["truth"]) > 1 for row in trace
        ),
        "half_profiles_without_reviewed_person": sum(
            not profile.truth_labels for profile in half.values()
        ),
        "locked_half_profiles": sum(
            profile.state == "locked" for profile in half.values()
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
