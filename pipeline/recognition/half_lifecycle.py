"""Shared evidence and routing for the staged automatic half-enrollment lifecycle.

This module owns source-bound encounter evidence, the tracked candidate rule
contract and truth-free full/half routing. ``staged_half_eval`` adds evaluation
truth only after this routing. Live owners may read the same derived shadow state
or use the conservative retention helper; neither path publishes or persists an
automatic identity decision.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from pipeline.recognition.candidate_profiles import (
    SAMPLE_IMPROVEMENT,
    capture_quality,
    stored_face_on_track,
)


DEFAULT_CANDIDATE_PATH = Path(__file__).with_name("staged_half_candidate_v5.json")
_ENRICHABLE_VIEWS = frozenset({"center", "left", "right"})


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
    locked_consensus_min_strong: int = 0
    locked_consensus_peak: float | None = None
    locked_consensus_per_crop: float | None = None
    provisional_consensus_min_strong: int = 0
    provisional_consensus_peak: float | None = None
    provisional_consensus_per_crop: float | None = None
    full_consensus_min_strong: int = 0
    full_consensus_peak: float | None = None
    full_consensus_per_crop: float | None = None
    preserve_founding_on_lock: bool = False
    locked_view_root_anchor_floor: float | None = None
    locked_view_score_improvement: float = SAMPLE_IMPROVEMENT
    veto_conflicting_novelty: bool = False
    require_face_on_track: bool = False


@dataclass(frozen=True, slots=True)
class StrongCapture:
    row: Mapping[str, Any]
    vector: np.ndarray
    quality: Mapping[str, Any]

    @property
    def capture_id(self) -> str:
        return str(self.row["capture_id"])


@dataclass(slots=True)
class HalfProfile:
    profile_id: str
    references: list[StrongCapture]
    state: str = "provisional"
    encounter_ids: list[str] = field(default_factory=list)
    view_references: dict[str, StrongCapture] = field(default_factory=dict)
    _root_cache_key: tuple[str, ...] = field(default=(), repr=False, compare=False)
    _root_matrix: np.ndarray | None = field(default=None, repr=False, compare=False)
    _root_ids: frozenset[str] = field(default=frozenset(), repr=False, compare=False)

    def all_references(self) -> list[StrongCapture]:
        return self.references + list(self.view_references.values())

    def root_anchors(self) -> tuple[np.ndarray, frozenset[str]]:
        key = tuple(ref.capture_id for ref in self.references)
        if self._root_matrix is None or self._root_cache_key != key:
            self._root_cache_key = key
            self._root_matrix = np.stack([ref.vector for ref in self.references])
            self._root_ids = frozenset(key)
        return self._root_matrix, self._root_ids


_REGISTRY_REFERENCE_CACHE: dict[tuple[str, int, int, str, int, bool], dict[str, tuple[np.ndarray, ...]]] = {}
_CANDIDATE_RULES_CACHE: dict[tuple[str, int, int], tuple[str, StagedRules]] = {}
_MAX_FILE_CACHE_ENTRIES = 16

def unit_vector(values: Any, *, dimension: int | None = None) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float32).reshape(-1)
    if not len(vector) or not np.all(np.isfinite(vector)):
        raise ValueError("embedding must be finite and nonempty")
    if dimension is not None and len(vector) != dimension:
        raise ValueError("embedding dimension changed")
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 0.0:
        raise ValueError("embedding norm must be finite and positive")
    return vector / norm


def row_vector(row: Mapping[str, Any]) -> np.ndarray:
    return unit_vector(
        np.frombuffer(
            row["embedding"],
            dtype="<f4",
            count=int(row["embedding_dim"]),
        )
    )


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


def load_full_registry_references(
    registry_path: Path,
    *,
    backend_id: str,
    embedding_dim: int,
    allow_missing: bool = False,
) -> dict[str, list[np.ndarray]]:
    """Load enabled compatible full identities using opaque route IDs."""
    stat = registry_path.stat()
    cache_key = (
        str(registry_path.resolve()),
        int(stat.st_mtime_ns),
        int(stat.st_size),
        str(backend_id),
        int(embedding_dim),
        bool(allow_missing),
    )
    cached = _REGISTRY_REFERENCE_CACHE.get(cache_key)
    if cached is not None:
        return {key: list(vectors) for key, vectors in cached.items()}
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    stores = [
        item
        for item in registry.get("stores", [])
        if item.get("embedding_backend") == backend_id
    ]
    if not stores and allow_missing:
        return {}
    if len(stores) != 1:
        raise ValueError(
            "registry must resolve exactly one compatible enrollment backend"
        )
    result: dict[str, list[np.ndarray]] = {}
    for index, identity in enumerate(stores[0].get("identities") or []):
        if not bool(identity.get("enabled", True)):
            continue
        embeddings = identity.get("embeddings") or []
        samples = identity.get("samples") or []
        indices = list(range(len(embeddings)))
        templates = [
            sample_index
            for sample_index, sample in enumerate(samples)
            if bool(sample.get("is_template"))
        ]
        if len(templates) >= 2:
            indices = templates
        vectors = [
            unit_vector(embeddings[reference_index], dimension=embedding_dim)
            for reference_index in indices
        ]
        if not vectors:
            raise ValueError("enabled full identity has no usable references")
        result[f"registry:{index:04d}"] = vectors
    if len(_REGISTRY_REFERENCE_CACHE) >= _MAX_FILE_CACHE_ENTRIES:
        _REGISTRY_REFERENCE_CACHE.clear()
    _REGISTRY_REFERENCE_CACHE[cache_key] = {
        key: tuple(vectors) for key, vectors in result.items()
    }
    return result


def rules_from_candidate(path: Path) -> tuple[str, StagedRules]:
    stat = path.stat()
    cache_key = (str(path.resolve()), int(stat.st_mtime_ns), int(stat.st_size))
    cached = _CANDIDATE_RULES_CACHE.get(cache_key)
    if cached is not None:
        return cached
    document = json.loads(path.read_text(encoding="utf-8"))
    rules = document.get("rules") or {}
    full = rules.get("full_identity") or {}
    half = rules.get("half_identity") or {}
    evidence = rules.get("identity_evidence") or {}
    full_margin = float(full["rival_margin"])
    half_margin = float(half["rival_margin"])
    if abs(full_margin - half_margin) > 1e-9:
        raise ValueError("frozen full and half rival margins must agree")
    full_rescue = full.get("consensus_rescue") or {}
    ref_update = half.get("reference_update")
    preserve_founding = False
    view_anchor_floor: float | None = None
    view_score_improvement = SAMPLE_IMPROVEMENT
    if isinstance(ref_update, Mapping):
        preserve_founding = bool(
            ref_update.get("preserve_founding_on_lock", False)
        )
        view_cfg = ref_update.get("locked_view_enrichment") or {}
        if isinstance(view_cfg, Mapping) and bool(view_cfg.get("enabled", False)):
            view_anchor_floor = float(view_cfg["root_anchor_floor"])
            view_score_improvement = float(
                view_cfg.get("score_improvement", SAMPLE_IMPROVEMENT)
            )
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
        veto_conflicting_novelty=evidence.get("veto_conflicting_novelty") is True,
        require_face_on_track=evidence.get("require_face_on_track") is True,
        provisional_creation_min=int(half["provisional_creation_min_strong"]),
        mature_min=int(half["mature_single_encounter_min_strong"]),
        locked_consensus_min_strong=int(
            (half.get("locked_consensus_rescue") or {}).get("min_strong", 0)
        ),
        locked_consensus_peak=(
            None
            if (half.get("locked_consensus_rescue") or {}).get("peak_threshold")
            is None
            else float(
                (half.get("locked_consensus_rescue") or {})["peak_threshold"]
            )
        ),
        locked_consensus_per_crop=(
            None
            if (half.get("locked_consensus_rescue") or {}).get(
                "per_crop_threshold"
            )
            is None
            else float(
                (half.get("locked_consensus_rescue") or {})[
                    "per_crop_threshold"
                ]
            )
        ),
        provisional_consensus_min_strong=int(
            (half.get("provisional_consensus_rescue") or {}).get(
                "min_strong", 0
            )
        ),
        provisional_consensus_peak=(
            None
            if (half.get("provisional_consensus_rescue") or {}).get(
                "peak_threshold"
            )
            is None
            else float(
                (half.get("provisional_consensus_rescue") or {})[
                    "peak_threshold"
                ]
            )
        ),
        provisional_consensus_per_crop=(
            None
            if (half.get("provisional_consensus_rescue") or {}).get(
                "per_crop_threshold"
            )
            is None
            else float(
                (half.get("provisional_consensus_rescue") or {})[
                    "per_crop_threshold"
                ]
            )
        ),
        full_consensus_min_strong=int(full_rescue.get("min_strong", 0)),
        full_consensus_peak=(
            None
            if full_rescue.get("peak_threshold") is None
            else float(full_rescue["peak_threshold"])
        ),
        full_consensus_per_crop=(
            None
            if full_rescue.get("per_crop_threshold") is None
            else float(full_rescue["per_crop_threshold"])
        ),
        preserve_founding_on_lock=preserve_founding,
        locked_view_root_anchor_floor=view_anchor_floor,
        locked_view_score_improvement=view_score_improvement,
    )
    if (
        staged.provisional_creation_min < 1
        or staged.mature_min < staged.provisional_creation_min
    ):
        raise ValueError("invalid frozen staged profile counts")
    rescue_values = (
        staged.locked_consensus_min_strong,
        staged.locked_consensus_peak,
        staged.locked_consensus_per_crop,
    )
    rescue_enabled = staged.locked_consensus_min_strong > 0
    if rescue_enabled:
        if (
            staged.locked_consensus_min_strong < 2
            or staged.locked_consensus_peak is None
            or staged.locked_consensus_per_crop is None
            or staged.locked_consensus_per_crop > staged.locked_consensus_peak
            or staged.locked_consensus_peak >= staged.locked_match
        ):
            raise ValueError("invalid locked consensus rescue rules")
    elif rescue_values[1] is not None or rescue_values[2] is not None:
        raise ValueError("locked consensus rescue thresholds require min_strong")
    provisional_rescue_values = (
        staged.provisional_consensus_min_strong,
        staged.provisional_consensus_peak,
        staged.provisional_consensus_per_crop,
    )
    provisional_rescue_enabled = staged.provisional_consensus_min_strong > 0
    if provisional_rescue_enabled:
        if (
            staged.provisional_consensus_min_strong < 2
            or staged.provisional_consensus_peak is None
            or staged.provisional_consensus_per_crop is None
            or staged.provisional_consensus_per_crop
            > staged.provisional_consensus_peak
            or staged.provisional_consensus_peak >= staged.provisional_match
        ):
            raise ValueError("invalid provisional consensus rescue rules")
    elif (
        provisional_rescue_values[1] is not None
        or provisional_rescue_values[2] is not None
    ):
        raise ValueError(
            "provisional consensus rescue thresholds require min_strong"
        )
    full_rescue_values = (
        staged.full_consensus_min_strong,
        staged.full_consensus_peak,
        staged.full_consensus_per_crop,
    )
    if staged.full_consensus_min_strong > 0:
        if (
            staged.full_consensus_min_strong < 2
            or staged.full_consensus_peak is None
            or staged.full_consensus_per_crop is None
            or staged.full_consensus_per_crop > staged.full_consensus_peak
            or staged.full_consensus_peak >= staged.full_match
        ):
            raise ValueError("invalid full consensus rescue rules")
    elif full_rescue_values[1] is not None or full_rescue_values[2] is not None:
        raise ValueError("full consensus rescue thresholds require min_strong")
    if staged.locked_view_root_anchor_floor is not None:
        if not (0.0 < staged.locked_view_root_anchor_floor < 1.0):
            raise ValueError("invalid locked view root anchor floor")
        if staged.locked_view_score_improvement < 0.0:
            raise ValueError("invalid locked view score improvement")
    candidate_id = document.get("candidate_id")
    if not isinstance(candidate_id, str) or not candidate_id:
        raise ValueError("frozen candidate requires candidate_id")
    parsed = (candidate_id, staged)
    if len(_CANDIDATE_RULES_CACHE) >= _MAX_FILE_CACHE_ENTRIES:
        _CANDIDATE_RULES_CACHE.clear()
    _CANDIDATE_RULES_CACHE[cache_key] = parsed
    return parsed


def _routing_sample(
    row: Mapping[str, Any],
    prepared: Mapping[str, Mapping[str, Any]] | None,
    qualities: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    # Only database-backed samples carry a source. Pending captures and changed
    # records must pass the original quality and normalization checks.
    sample = prepared.get(str(row["capture_id"])) if prepared else None
    if (
        sample is not None
        and sample.get("source") == (row["embedding"], row["quality_json"], row["face_bbox_json"])
        and len(sample["embedding"]) == int(row["embedding_dim"])
    ):
        return (sample["embedding"] if sample["quality"]["eligible"] else None), sample["quality"]
    capture_id = str(row["capture_id"])
    cached_quality = qualities.get(capture_id) if qualities is not None else None
    quality = dict(cached_quality) if cached_quality is not None else capture_quality(row)
    return (row_vector(row) if quality["eligible"] else None), quality


def build_staged_encounters(
    datasets: list[list[Mapping[str, Any]]],
    *,
    rules: StagedRules,
    prepared: Mapping[str, Mapping[str, Any]] | None = None,
    qualities: Mapping[str, Mapping[str, Any]] | None = None,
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
            seeds: list[np.ndarray] = []
            strong: list[StrongCapture] = []
            conflicts: list[np.ndarray] = []
            association_conflict = False
            for row in encounter_rows:
                if rules.require_face_on_track and not stored_face_on_track(row):
                    # Removing a bad seed can promote previously rejected crops.
                    # Quarantine the source epoch instead of silently reseeding it.
                    association_conflict = True
                    strong.clear()
                    conflicts.clear()
                    break
                vector, quality = _routing_sample(row, prepared, qualities)
                if vector is None:
                    continue
                norm = row["embedding_norm"]
                strong_norm = norm is not None and float(norm) >= rules.norm_floor
                if any(float(seed @ vector) < rules.consistency for seed in seeds):
                    if rules.veto_conflicting_novelty and strong_norm:
                        conflicts.append(vector)
                    continue
                # Preserve chronological seeding even for a low-norm first
                # view. Only norm-qualified consistent views can route.
                if len(seeds) < 2:
                    seeds.append(vector)
                if strong_norm:
                    strong.append(StrongCapture(row, vector, quality))
            result.append(
                {
                    "dataset_index": dataset_index,
                    "encounter_id": encounter_id,
                    "created_at": min(
                        float(row["created_at"]) for row in encounter_rows
                    ),
                    "rows": encounter_rows,
                    "strong": strong,
                    "conflicts": conflicts,
                    "association_conflict": association_conflict,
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


def _score(query: np.ndarray, references: np.ndarray) -> float:
    return float((query @ references.T).max())


def _crop_consensus(
    strong: Sequence[StrongCapture], references: np.ndarray, floor: float,
) -> bool:
    return all(_score(sample.vector.reshape(1, -1), references) >= floor for sample in strong)


RankCache = dict[bytes, tuple[tuple[str, float], ...]]


class _BatchGroup:
    __slots__ = ("keys", "slots", "buf", "count")

    def __init__(self, width: int, dim: int, dtype: np.dtype) -> None:
        self.keys: list[str] = []
        self.slots: dict[str, int] = {}
        self.buf = np.empty((8, width, dim), dtype=dtype)
        self.count = 0

    def put(self, key: str, matrix: np.ndarray) -> None:
        slot = self.slots.get(key)
        if slot is not None:
            self.buf[slot] = matrix
            return
        if self.count == len(self.buf):
            grown = np.empty(
                (len(self.buf) * 2, self.buf.shape[1], self.buf.shape[2]),
                dtype=self.buf.dtype,
            )
            grown[: self.count] = self.buf
            self.buf = grown
        slot = self.count
        self.keys.append(key)
        self.slots[key] = slot
        self.buf[slot] = matrix
        self.count += 1

    def remove(self, key: str) -> None:
        slot = self.slots.pop(key, None)
        if slot is None:
            return
        last = self.count - 1
        if slot != last:
            moved_key = self.keys[last]
            self.keys[slot] = moved_key
            self.slots[moved_key] = slot
            self.buf[slot] = self.buf[last]
        self.keys.pop()
        self.count = last


def _top_two_in_scores(keys: list[str], scores: np.ndarray) -> list[tuple[str, float]]:
    count = len(keys)
    if count == 0:
        return []
    if count <= 4:
        ranked = list(zip(keys, scores.tolist(), strict=True))
        ranked.sort(key=lambda item: (-item[1], item[0]))
        return ranked[:2]
    max_val = float(scores.max())
    first_indices = np.flatnonzero(scores == max_val)
    if len(first_indices) >= 2:
        tied = sorted(keys[int(i)] for i in first_indices)
        return [(tied[0], max_val), (tied[1], max_val)]
    first_idx = int(first_indices[0])
    first_key = keys[first_idx]
    saved = scores[first_idx]
    scores[first_idx] = -np.inf
    second_val = float(scores.max())
    second_indices = np.flatnonzero(scores == second_val)
    scores[first_idx] = saved
    if len(second_indices) == 1:
        second_key = keys[int(second_indices[0])]
    else:
        second_key = min(keys[int(i)] for i in second_indices)
    return [(first_key, max_val), (second_key, second_val)]


class _ReferenceGroups:
    """Batch equal-size profiles without changing the shape of any dot product."""

    def __init__(self, previous: RankCache | None = None) -> None:
        self.matrices: dict[str, np.ndarray] = {}
        self._groups: dict[tuple[int, int, np.dtype], _BatchGroup] = {}
        self._previous = previous
        self._history = hashlib.sha256()
        self.ranks: RankCache = {}

    def set(self, key: str, matrix: np.ndarray) -> None:
        if self._previous is not None:
            self._history.update(repr((key, matrix.shape, matrix.dtype.str)).encode())
            self._history.update(np.ascontiguousarray(matrix))
        new_shape = (int(matrix.shape[0]), int(matrix.shape[1]), matrix.dtype)
        if key in self.matrices:
            old = self.matrices[key]
            old_shape = (int(old.shape[0]), int(old.shape[1]), old.dtype)
            if old_shape != new_shape:
                old_group = self._groups.get(old_shape)
                if old_group is not None:
                    old_group.remove(key)
                    if old_group.count == 0:
                        del self._groups[old_shape]
        self.matrices[key] = matrix
        group = self._groups.get(new_shape)
        if group is None:
            group = _BatchGroup(new_shape[0], new_shape[1], new_shape[2])
            self._groups[new_shape] = group
        group.put(key, matrix)

    def top_two(self, query: np.ndarray) -> list[tuple[str, float]]:
        if self._previous is not None:
            signature = self._history.copy()
            signature.update(repr((query.shape, query.dtype.str)).encode())
            signature.update(np.ascontiguousarray(query))
            digest = signature.digest()
            prior = self._previous.get(digest)
            if prior is not None:
                self.ranks[digest] = prior
                return list(prior)

        ranked: list[tuple[str, float]] = []
        for group in self._groups.values():
            if group.count == 0:
                continue
            batch = group.buf[: group.count]
            scores = (query @ batch.swapaxes(1, 2)).max(axis=(1, 2))
            ranked.extend(_top_two_in_scores(group.keys, scores))
        ranked.sort(key=lambda item: (-item[1], item[0]))
        if self._previous is not None:
            self.ranks[digest] = tuple(ranked[:2])
        return ranked[:2]


def _conflicts_with_novelty(
    conflicts: list[np.ndarray],
    full: Mapping[str, np.ndarray],
    half: Mapping[str, np.ndarray],
    rules: StagedRules,
) -> bool:
    """Rejected views can veto novelty, never vote for a match or a reference."""
    if not conflicts:
        return False
    query = np.stack(conflicts)
    return any(
        _score(query, refs) > rules.novelty_ceiling for refs in full.values()
    ) or any(
        _score(query, refs) >= rules.mature_match for refs in half.values()
    )


def _enrich_locked_view_references(
    profile: HalfProfile,
    strong: Sequence[StrongCapture],
    *,
    rules: StagedRules,
) -> bool:
    """Report whether this encounter changed a reference used by later queries."""
    anchor_floor = rules.locked_view_root_anchor_floor
    if anchor_floor is None or profile.state != "locked" or not profile.references:
        return False
    changed = False
    root_matrix, root_ids = profile.root_anchors()
    for capture in strong:
        if capture.capture_id in root_ids:
            continue
        view = str(capture.quality.get("view") or "unknown")
        if view not in _ENRICHABLE_VIEWS:
            continue
        # Anchor directly to immutable founding roots to prevent transitive drift.
        if _score(capture.vector.reshape(1, -1), root_matrix) < anchor_floor:
            continue
        score = float(capture.quality["selection_score"])
        current = profile.view_references.get(view)
        if (
            current is None
            or score >= float(current.quality["selection_score"]) + rules.locked_view_score_improvement
        ):
            profile.view_references[view] = capture
            changed = True
    return changed


def route_half_lifecycle(
    datasets: list[list[Mapping[str, Any]]],
    full_references: Mapping[str, list[np.ndarray]],
    *,
    rules: StagedRules,
    creation_min: int | None = None,
    candidate_id: str = "staged-half",
    prepared: Mapping[str, Mapping[str, Any]] | None = None,
    qualities: Mapping[str, Mapping[str, Any]] | None = None,
    rank_cache: RankCache | None = None,
) -> dict[str, Any]:
    """Derive anonymous lifecycle state without labels or persistent identity state."""
    return route_staged_encounters(
        build_staged_encounters(datasets, rules=rules, prepared=prepared, qualities=qualities),
        full_references,
        rules=rules,
        creation_min=creation_min,
        candidate_id=candidate_id,
        rank_cache=rank_cache,
    )


def route_staged_encounters(
    encounters: list[dict[str, Any]],
    full_references: Mapping[str, list[np.ndarray]],
    *,
    rules: StagedRules,
    creation_min: int | None = None,
    candidate_id: str = "staged-half",
    rank_cache: RankCache | None = None,
) -> dict[str, Any]:
    """Route prepared evidence so evaluation can score the very same inputs."""
    creation_min = (
        rules.provisional_creation_min
        if creation_min is None
        else int(creation_min)
    )
    if creation_min < rules.provisional_creation_min:
        raise ValueError(
            "creation minimum cannot be looser than the frozen candidate"
        )

    full_groups = _ReferenceGroups(rank_cache)
    for key, refs in full_references.items():
        full_groups.set(key, np.stack(refs))
    half_groups = _ReferenceGroups(rank_cache)
    half: dict[str, HalfProfile] = {}
    next_half = 1
    trace: list[dict[str, Any]] = []

    for encounter in encounters:
        strong: list[StrongCapture] = encounter["strong"]
        target = None
        action = "unresolved"
        reason = (
            "unverified_face_association"
            if encounter["association_conflict"]
            else "no_identity_grade_capture"
        )
        full_ranked: list[tuple[str, float]] = []
        half_ranked: list[tuple[str, float]] = []
        created_here = False
        updated_view = False

        if strong:
            query = np.stack([sample.vector for sample in strong])
            full_ranked = full_groups.top_two(query)
            half_ranked = half_groups.top_two(query)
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
            second_value = competitors[1][1] if len(competitors) > 1 else -1.0
            if competitors:
                best_id, best_value, best_threshold = competitors[0]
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
                        replace_roots = False
                        if profile.state == "mature":
                            profile.state = "locked"
                            action = "lock_half"
                            reason = "independent_return_confirms_mature_profile"
                        elif (
                            profile.state == "provisional"
                            and len(strong) >= rules.mature_min
                        ):
                            profile.state = "locked"
                            replace_roots = not rules.preserve_founding_on_lock
                            if replace_roots:
                                profile.references = strong[: rules.mature_min]
                            elif rules.locked_view_root_anchor_floor is None:
                                profile.references.extend(strong[: rules.mature_min])
                            action = "lock_half"
                            reason = "strict_return_supplies_mature_reference"
                        if profile.state == "locked" and not replace_roots:
                            updated_view = _enrich_locked_view_references(
                                profile, strong, rules=rules
                            )
                        profile.encounter_ids.append(encounter["encounter_id"])

            if target is None:
                full_best = full_ranked[0][1] if full_ranked else -1.0
                half_best = half_ranked[0][1] if half_ranked else -1.0
                rescued_half = False
                if (
                    rules.full_consensus_min_strong >= 2
                    and full_ranked
                    and competitors[0][0].startswith("full:")
                    and len(strong) >= rules.full_consensus_min_strong
                    and rules.full_consensus_peak is not None
                    and rules.full_consensus_per_crop is not None
                    and full_best >= rules.full_consensus_peak
                    and full_best - second_value >= rules.margin
                ):
                    full_route_id = full_ranked[0][0]
                    if _crop_consensus(
                        strong, full_groups.matrices[full_route_id], rules.full_consensus_per_crop
                    ):
                        target = f"full:{full_route_id}"
                        action = "match_full"
                        reason = "full_multi_crop_consensus"
                        rescued_half = True
                if (
                    not rescued_half
                    and full_best <= rules.novelty_ceiling
                    and half_ranked
                ):
                    rescue_id, rescue_best = half_ranked[0]
                    rescue_profile = half[rescue_id]
                    best_rival = (
                        second_value
                        if competitors[0][0] == rescue_id
                        else competitors[0][1]
                    )
                    margin_ok = rescue_best - best_rival >= rules.margin
                    if (
                        rescue_profile.state == "locked"
                        and rules.locked_consensus_min_strong >= 2
                        and len(strong) >= rules.locked_consensus_min_strong
                        and rules.locked_consensus_peak is not None
                        and rules.locked_consensus_per_crop is not None
                        and rescue_best >= rules.locked_consensus_peak
                        and margin_ok
                        and _crop_consensus(
                            strong, half_groups.matrices[rescue_id], rules.locked_consensus_per_crop
                        )
                    ):
                        target = rescue_id
                        action = "match_locked"
                        reason = "locked_multi_crop_consensus"
                        rescue_profile.encounter_ids.append(encounter["encounter_id"])
                        rescued_half = True
                    elif (
                        rescue_profile.state == "provisional"
                        and rules.provisional_consensus_min_strong >= 2
                        and len(strong) >= rules.provisional_consensus_min_strong
                        and rules.provisional_consensus_peak is not None
                        and rules.provisional_consensus_per_crop is not None
                        and rescue_best >= rules.provisional_consensus_peak
                        and margin_ok
                        and _crop_consensus(
                            strong, half_groups.matrices[rescue_id], rules.provisional_consensus_per_crop
                        )
                    ):
                        target = rescue_id
                        action = "match_provisional"
                        reason = "provisional_multi_crop_consensus"
                        rescue_profile.encounter_ids.append(encounter["encounter_id"])
                        # Reuse only: moderate independent evidence does not
                        # mature the profile, lock it, or replace references.
                        rescued_half = True

                if rescued_half:
                    pass
                elif full_best > rules.novelty_ceiling:
                    reason = "full_identity_gray_zone"
                elif half_best >= rules.mature_match:
                    reason = "half_identity_gray_zone"
                elif len(strong) < creation_min:
                    reason = "insufficient_creation_evidence"
                elif _conflicts_with_novelty(
                    encounter["conflicts"], full_groups.matrices, half_groups.matrices, rules
                ):
                    reason = "conflicting_novelty_evidence"
                else:
                    profile_id = f"half:{next_half:04d}"
                    next_half += 1
                    profile = HalfProfile(
                        profile_id=profile_id,
                        references=strong[: rules.mature_min],
                        state=(
                            "mature"
                            if len(strong) >= rules.mature_min
                            else "provisional"
                        ),
                        encounter_ids=[encounter["encounter_id"]],
                    )
                    half[profile_id] = profile
                    target = profile_id
                    created_here = True
                    action = "create_provisional"
                    reason = "consistent_novel_capture_bundle"

        # Only the selected half profile can have changed its references.
        # Restacking all prior profiles on every encounter is quadratic work.
        if target is not None and target in half and (
            created_here or updated_view or action == "lock_half"
        ):
            half_groups.set(target, np.stack([ref.vector for ref in half[target].all_references()]))

        trace.append(
            {
                "dataset_index": int(encounter["dataset_index"]),
                "encounter_id": encounter["encounter_id"],
                "strong": len(strong),
                "action": action,
                "target": target,
                "created_here": created_here,
                "updated_view": updated_view,
                "reason": reason,
                "full_best": full_ranked,
                "half_best": half_ranked,
            }
        )

    if rank_cache is not None:
        # Keep just the last replay's scores. Never retain crops, embeddings,
        # admissions or decisions in this cache.
        rank_cache.clear()
        rank_cache.update(full_groups.ranks)
        rank_cache.update(half_groups.ranks)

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
            **({"veto_conflicting_novelty": True} if rules.veto_conflicting_novelty else {}),
            **({"require_face_on_track": True} if rules.require_face_on_track else {}),
            "creation_min": creation_min,
            "mature_min": rules.mature_min,
            "locked_consensus_min_strong": rules.locked_consensus_min_strong,
            "locked_consensus_peak": rules.locked_consensus_peak,
            "locked_consensus_per_crop": rules.locked_consensus_per_crop,
            "provisional_consensus_min_strong": rules.provisional_consensus_min_strong,
            "provisional_consensus_peak": rules.provisional_consensus_peak,
            "provisional_consensus_per_crop": rules.provisional_consensus_per_crop,
            "full_consensus_min_strong": rules.full_consensus_min_strong,
            "full_consensus_peak": rules.full_consensus_peak,
            "full_consensus_per_crop": rules.full_consensus_per_crop,
            "preserve_founding_on_lock": rules.preserve_founding_on_lock,
            "locked_view_root_anchor_floor": rules.locked_view_root_anchor_floor,
            "locked_view_score_improvement": rules.locked_view_score_improvement,
        },
        "routing_input_captures": sum(len(item["rows"]) for item in encounters),
        "full_profiles_loaded": len(full_references),
        "half_profiles": len(half),
        "half_profile_states": [
            {
                "profile_id": profile.profile_id,
                "state": profile.state,
                "encounter_ids": list(profile.encounter_ids),
                "reference_capture_ids": [ref.capture_id for ref in profile.all_references()],
            }
            for profile in sorted(half.values(), key=lambda item: item.profile_id)
        ],
        "locked_half_profiles": sum(
            profile.state == "locked" for profile in half.values()
        ),
        "trace": trace,
    }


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
            (index, encounter)
            for index, encounter in enumerate(encounters)
            if len(encounter["strong"]) >= rules.mature_min
        ]
        if not mature:
            continue
        protected.update(str(encounter["encounter_id"]) for _, encounter in mature)
        mature_indices = np.repeat(
            np.asarray([index for index, _ in mature], dtype=np.int64),
            rules.mature_min,
        )
        mature_root_references = np.stack(
            [
                sample.vector
                for _, encounter in mature
                for sample in encounter["strong"][: rules.mature_min]
            ]
        )
        mature_query_indices = np.concatenate(
            [
                np.full(len(encounter["strong"]), index, dtype=np.int64)
                for index, encounter in mature
            ]
        )
        mature_query_vectors = np.stack(
            [
                sample.vector
                for _, encounter in mature
                for sample in encounter["strong"]
            ]
        )

        mature_confirm_floor = rules.mature_match
        if rules.locked_view_root_anchor_floor is not None:
            mature_confirm_floor = min(
                mature_confirm_floor, rules.locked_view_root_anchor_floor
            )
        lockable_provisionals: list[tuple[int, np.ndarray]] = []

        for index, encounter in enumerate(encounters):
            strong = encounter["strong"]
            if not strong or len(strong) >= rules.mature_min:
                continue
            end = int(
                np.searchsorted(
                    mature_indices,
                    index,
                    side="left",
                )
            )
            query = np.stack([sample.vector for sample in strong])
            if end <= 0:
                confirmed_mature = False
            else:
                confirmed_mature = (
                    float((query @ mature_root_references[:end].T).max())
                    >= mature_confirm_floor
                )
            if confirmed_mature:
                protected.add(str(encounter["encounter_id"]))

            if not (
                rules.provisional_creation_min
                <= len(strong)
                < rules.mature_min
            ):
                continue
            start = int(
                np.searchsorted(
                    mature_query_indices,
                    index,
                    side="right",
                )
            )
            if start >= len(mature_query_vectors):
                continue
            provisional_references = query
            similarities = provisional_references @ mature_query_vectors[start:].T
            if float(similarities.max()) >= rules.provisional_match:
                protected.add(str(encounter["encounter_id"]))
                if rules.locked_view_root_anchor_floor is not None:
                    lock_matches = np.flatnonzero(
                        similarities.max(axis=0) >= rules.provisional_match
                    )
                    first_lock_index = int(
                        mature_query_indices[start + int(lock_matches[0])]
                    )
                    lockable_provisionals.append(
                        (first_lock_index, provisional_references)
                    )

        if lockable_provisionals and rules.locked_view_root_anchor_floor is not None:
            view_floor = min(
                rules.locked_match, rules.locked_view_root_anchor_floor
            )
            lockable_provisionals.sort(key=lambda item: item[0])
            prov_lock_indices = np.concatenate(
                [
                    np.full(len(refs), lock_idx, dtype=np.int64)
                    for lock_idx, refs in lockable_provisionals
                ]
            )
            prov_root_vectors = np.concatenate(
                [refs for _, refs in lockable_provisionals], axis=0
            )
            for index, encounter in enumerate(encounters):
                enc_id = str(encounter["encounter_id"])
                if enc_id in protected:
                    continue
                strong = encounter["strong"]
                if not strong:
                    continue
                end = int(
                    np.searchsorted(prov_lock_indices, index, side="left")
                )
                if end <= 0:
                    continue
                query = np.stack([sample.vector for sample in strong])
                if float((query @ prov_root_vectors[:end].T).max()) >= view_floor:
                    protected.add(enc_id)
    return protected
