"""Shared evidence rules for the staged automatic half-enrollment lifecycle.

This module owns source-bound encounter evidence and the tracked candidate rule
contract. Identity routing and scoring remain in ``staged_half_eval``. The live
candidate store uses only the conservative retention helper below; it does not
publish or persist an automatic identity decision.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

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


def unit_vector(values: Any, *, dimension: int | None = None) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float32).reshape(-1)
    if not len(vector) or not np.all(np.isfinite(vector)):
        raise ValueError("embedding must be finite and nonempty")
    if dimension is not None and len(vector) != dimension:
        raise ValueError("embedding dimension changed")
    norm = float(np.linalg.norm(vector))
    if norm <= 0.0:
        raise ValueError("embedding norm must be positive")
    return vector / norm


def row_vector(row: Mapping[str, Any]) -> np.ndarray:
    return unit_vector(
        np.frombuffer(
            row["embedding"],
            dtype="<f4",
            count=int(row["embedding_dim"]),
        )
    )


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
    if (
        staged.provisional_creation_min < 1
        or staged.mature_min < staged.provisional_creation_min
    ):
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
    """Build chronological identity evidence without reading identity truth."""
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
                vector = row_vector(row)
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


def retention_evidence_encounters(
    rows: Sequence[Mapping[str, Any]],
    *,
    rules: StagedRules | None = None,
) -> set[str]:
    """Conservatively protect evidence that could define staged lifecycle state.

    Retention must not depend on reviewer truth or publish an automatic identity.
    Without the full-enrollment gallery it cannot reproduce exact routing, so it
    deliberately protects a superset instead:

    * every encounter capable of being a mature reference root;
    * any later encounter that could independently confirm an earlier mature
      root at the candidate's mature threshold; and
    * a provisional root only when a later mature-sized encounter could lock it
      at the strict provisional threshold.

    This preserves creation/reference/lock evidence across bounded cleanup while
    leaving identity competition to the maintained replay.
    """
    if not rows:
        return set()
    if rules is None:
        _candidate_id, rules = rules_from_candidate(DEFAULT_CANDIDATE_PATH)
    namespaces: dict[tuple[str, int], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        namespaces[(str(row["backend_id"]), int(row["embedding_dim"]))].append(row)

    protected: set[str] = set()
    for namespace_rows in namespaces.values():
        encounters = build_staged_encounters([namespace_rows], rules=rules)
        mature = [
            encounter
            for encounter in encounters
            if len(encounter["strong"]) >= rules.mature_min
        ]
        if not mature:
            continue
        protected.update(str(encounter["encounter_id"]) for encounter in mature)
        mature_times = np.repeat(
            np.asarray([float(encounter["created_at"]) for encounter in mature]),
            rules.mature_min,
        )
        mature_root_references = np.stack(
            [
                vector
                for encounter in mature
                for _row, vector in encounter["strong"][: rules.mature_min]
            ]
        )
        mature_query_times = np.concatenate(
            [
                np.full(len(encounter["strong"]), float(encounter["created_at"]))
                for encounter in mature
            ]
        )
        mature_query_vectors = np.stack(
            [
                vector
                for encounter in mature
                for _row, vector in encounter["strong"]
            ]
        )

        for encounter in encounters:
            strong = encounter["strong"]
            if not strong or len(strong) >= rules.mature_min:
                continue
            # Mature roots are chronological. Only roots that existed before
            # this encounter can supply independent confirmation evidence.
            end = int(
                np.searchsorted(
                    mature_times,
                    float(encounter["created_at"]),
                    side="left",
                )
            )
            if end <= 0:
                confirmed_mature = False
            else:
                query = np.stack([vector for _row, vector in strong])
                confirmed_mature = (
                    float((query @ mature_root_references[:end].T).max())
                    >= rules.mature_match
                )
            if confirmed_mature:
                protected.add(str(encounter["encounter_id"]))

            if not (
                rules.provisional_creation_min
                <= len(strong)
                < rules.mature_min
            ):
                continue
            # A provisional root can become locked when a later strict return
            # itself supplies a mature-sized bundle. Preserve that original
            # creation evidence as well as the already-protected later bundle.
            start = int(
                np.searchsorted(
                    mature_query_times,
                    float(encounter["created_at"]),
                    side="right",
                )
            )
            if start >= len(mature_query_vectors):
                continue
            provisional_references = np.stack(
                [
                    vector
                    for _row, vector in strong[: rules.provisional_creation_min]
                ]
            )
            if (
                float(
                    (
                        provisional_references
                        @ mature_query_vectors[start:].T
                    ).max()
                )
                >= rules.provisional_match
            ):
                protected.add(str(encounter["encounter_id"]))
    return protected
