"""Conservative provisional-face gallery primitives.

This module owns no cameras or models and has no path into official
recognition/enrollment.  It turns already-captured shadow observations into
bounded encounter evidence and review suggestions.  Similarity never mutates
profiles automatically.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Iterable
import uuid

import numpy as np


def _unit(values: np.ndarray) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float32).reshape(-1)
    if not len(vector) or not np.isfinite(vector).all():
        raise ValueError("embedding must be finite and nonempty")
    norm = float(np.linalg.norm(vector))
    if norm <= 0.0:
        raise ValueError("embedding norm must be positive")
    result = vector / norm
    result.setflags(write=False)
    return result


@dataclass(frozen=True, slots=True)
class TrackEpoch:
    run_id: str
    slot_id: str
    track_id: int
    epoch_frame_index: int | None
    backend_id: str = "unknown"

    @property
    def stable_key(self) -> str:
        epoch = "legacy" if self.epoch_frame_index is None else str(self.epoch_frame_index)
        return f"{self.run_id}:{self.slot_id}:{self.track_id}:{epoch}:{self.backend_id}"


@dataclass(frozen=True, slots=True)
class GalleryPolicy:
    """Pure evidence-selection policy; thresholds are not identity decisions."""

    enrolled_hold_threshold: float
    minimum_sample_median_similarity: float | None = None
    max_samples_per_encounter: int = 8
    trusted_anchor_budget: int = 3
    minimum_sample_gap_ms: float = 350.0
    duplicate_similarity: float = 0.985
    min_face_side_px: int = 50

    def __post_init__(self) -> None:
        if not 0.0 <= self.enrolled_hold_threshold <= 1.0:
            raise ValueError("enrolled_hold_threshold must be within [0, 1]")
        if (
            self.minimum_sample_median_similarity is not None
            and not -1.0 <= self.minimum_sample_median_similarity <= 1.0
        ):
            raise ValueError("minimum_sample_median_similarity must be within [-1, 1]")
        if self.max_samples_per_encounter < 1:
            raise ValueError("max_samples_per_encounter must be positive")
        if not 1 <= self.trusted_anchor_budget <= self.max_samples_per_encounter:
            raise ValueError("trusted_anchor_budget must fit max_samples_per_encounter")
        if self.minimum_sample_gap_ms < 0.0:
            raise ValueError("minimum_sample_gap_ms must be nonnegative")
        if not -1.0 <= self.duplicate_similarity <= 1.0:
            raise ValueError("duplicate_similarity must be within [-1, 1]")
        if self.min_face_side_px < 1:
            raise ValueError("min_face_side_px must be positive")


@dataclass(frozen=True, slots=True)
class ShadowObservation:
    observation_id: str
    epoch: TrackEpoch
    embedding: np.ndarray
    frame_index: int
    timestamp_ms: float
    pad_status: str
    official_status: str
    official_best_score: float | None
    association_ambiguous: bool
    quality_score: float
    pose_bucket: str = "unknown"
    face_side_px: int = 0
    embedding_norm: float | None = None


@dataclass(frozen=True, slots=True)
class EncounterSample:
    observation_id: str
    embedding: np.ndarray
    frame_index: int
    timestamp_ms: float
    quality_score: float
    pose_bucket: str
    face_side_px: int
    embedding_norm: float | None


@dataclass(frozen=True, slots=True)
class AnchorProvenance:
    """Non-pixel source metadata that keeps a durable anchor reviewable."""

    observation_id: str
    frame_index: int
    timestamp_ms: float
    quality_score: float
    pose_bucket: str
    face_side_px: int
    embedding_norm: float | None


@dataclass(frozen=True, slots=True)
class EncounterEvidence:
    encounter_id: str
    epoch: TrackEpoch
    started_at_ms: float
    ended_at_ms: float
    observed_sample_count: int
    samples: tuple[EncounterSample, ...]
    trusted_sample_ids: tuple[str, ...]
    trusted_anchors: tuple[np.ndarray, ...]
    trusted_provenance: tuple[AnchorProvenance, ...]
    trusted_pairwise_min: float | None
    trusted_pairwise_median: float | None
    minimum_sample_median_similarity: float | None
    sample_median_similarity_p25: float | None

    @property
    def anchor_count(self) -> int:
        return len(self.trusted_anchors)


def _sample_rank(sample: EncounterSample) -> tuple[float, int]:
    # Embedding norm is retained for diagnostics but deliberately excluded from
    # anchor selection: the pilot's guided data did not support it as a useful
    # sample-quality ranking signal.
    return float(sample.quality_score), int(sample.face_side_px)


def _pairwise_similarity(vectors: list[np.ndarray]) -> np.ndarray:
    matrix = np.stack(vectors)
    return matrix @ matrix.T


def _provenance(sample: EncounterSample) -> AnchorProvenance:
    return AnchorProvenance(
        observation_id=sample.observation_id,
        frame_index=sample.frame_index,
        timestamp_ms=sample.timestamp_ms,
        quality_score=sample.quality_score,
        pose_bucket=sample.pose_bucket,
        face_side_px=sample.face_side_px,
        embedding_norm=sample.embedding_norm,
    )


def _trusted_indices(samples: list[EncounterSample], budget: int) -> list[int]:
    """Pick a small robust set without averaging all same-track observations.

    Centrality is computed from the median similarity to the other samples.
    We select from the most central pool first, then prefer pose diversity.
    A single outlier therefore cannot redefine every trusted reference merely
    because it has a high image-quality score.
    """
    if len(samples) <= budget:
        return list(range(len(samples)))
    similarities = _pairwise_similarity([sample.embedding for sample in samples])
    centrality: list[float] = []
    for index in range(len(samples)):
        others = np.delete(similarities[index], index)
        centrality.append(float(np.median(others)))

    order = sorted(
        range(len(samples)),
        key=lambda index: (
            centrality[index],
            *_sample_rank(samples[index]),
            -samples[index].timestamp_ms,
        ),
        reverse=True,
    )
    # Keep the candidate pool deliberately small so a high-quality outlier
    # cannot enter solely to satisfy pose diversity.
    pool = order[: min(len(order), max(budget, budget * 2))]
    chosen = [pool[0]]
    represented = {samples[pool[0]].pose_bucket}
    while len(chosen) < budget:
        remaining = [index for index in pool if index not in chosen]
        if not remaining:
            break
        novel = [index for index in remaining if samples[index].pose_bucket not in represented]
        candidates = novel or remaining
        next_index = max(
            candidates,
            key=lambda index: (
                centrality[index],
                *_sample_rank(samples[index]),
                -samples[index].timestamp_ms,
            ),
        )
        chosen.append(next_index)
        represented.add(samples[next_index].pose_bucket)
    return chosen


class EncounterBuilder:
    """Bound one recognition epoch into immutable review evidence."""

    def __init__(self, policy: GalleryPolicy, epoch: TrackEpoch) -> None:
        self.policy = policy
        self.epoch = epoch
        self.samples: list[EncounterSample] = []
        self.rejections: dict[str, int] = {}

    def _reject(self, reason: str) -> bool:
        self.rejections[reason] = self.rejections.get(reason, 0) + 1
        return False

    def add(self, observation: ShadowObservation) -> bool:
        if observation.epoch != self.epoch:
            raise ValueError("observation belongs to another track epoch")
        if observation.pad_status != "live":
            return self._reject("pad_not_live")
        if observation.official_status != "unknown":
            return self._reject("official_identity_not_clear")
        if observation.association_ambiguous:
            return self._reject("association_ambiguous")
        if (
            observation.official_best_score is not None
            and float(observation.official_best_score) >= self.policy.enrolled_hold_threshold
        ):
            return self._reject("too_close_to_official_gallery")
        if int(observation.face_side_px) < self.policy.min_face_side_px:
            return self._reject("face_too_small")
        if not math.isfinite(float(observation.quality_score)):
            return self._reject("invalid_quality")

        sample = EncounterSample(
            observation_id=str(observation.observation_id),
            embedding=_unit(observation.embedding),
            frame_index=int(observation.frame_index),
            timestamp_ms=float(observation.timestamp_ms),
            quality_score=float(observation.quality_score),
            pose_bucket=str(observation.pose_bucket or "unknown"),
            face_side_px=max(0, int(observation.face_side_px)),
            embedding_norm=(
                None
                if observation.embedding_norm is None
                else float(observation.embedding_norm)
            ),
        )

        if self.samples:
            newest = max(item.timestamp_ms for item in self.samples)
            if sample.timestamp_ms - newest < self.policy.minimum_sample_gap_ms:
                return self._reject("sample_gap")

        duplicate_index: int | None = None
        duplicate_score = -1.0
        for index, existing in enumerate(self.samples):
            similarity = float(existing.embedding @ sample.embedding)
            if similarity >= self.policy.duplicate_similarity and similarity > duplicate_score:
                duplicate_index = index
                duplicate_score = similarity
        if duplicate_index is not None:
            if _sample_rank(sample) > _sample_rank(self.samples[duplicate_index]):
                self.samples[duplicate_index] = sample
                return True
            return self._reject("duplicate")

        if len(self.samples) < self.policy.max_samples_per_encounter:
            self.samples.append(sample)
            return True

        # Once full, replace only a weaker sample from the same pose, or a
        # redundant pose when this is the first evidence for a new pose.
        represented = {existing.pose_bucket for existing in self.samples}
        replace_index: int | None = None
        if sample.pose_bucket not in represented:
            redundant = [
                index
                for index, existing in enumerate(self.samples)
                if sum(other.pose_bucket == existing.pose_bucket for other in self.samples) > 1
            ]
            if redundant:
                replace_index = min(
                    redundant, key=lambda index: _sample_rank(self.samples[index])
                )
        else:
            matching = [
                index
                for index, existing in enumerate(self.samples)
                if existing.pose_bucket == sample.pose_bucket
            ]
            if matching:
                weakest = min(
                    matching, key=lambda index: _sample_rank(self.samples[index])
                )
                if _sample_rank(sample) > _sample_rank(self.samples[weakest]):
                    replace_index = weakest
        if replace_index is None:
            return self._reject("bounded_encounter")
        self.samples[replace_index] = sample
        return True

    def finalize(self, *, encounter_id: str | None = None) -> EncounterEvidence:
        if not self.samples:
            raise ValueError("cannot finalize an empty encounter")
        ordered = sorted(self.samples, key=lambda sample: sample.timestamp_ms)
        trusted_indices = _trusted_indices(
            ordered, min(self.policy.trusted_anchor_budget, len(ordered))
        )
        trusted_samples = [ordered[index] for index in trusted_indices]
        trusted_vectors = [sample.embedding for sample in trusted_samples]
        pairwise_min: float | None = None
        pairwise_median: float | None = None
        if len(trusted_vectors) >= 2:
            matrix = _pairwise_similarity(trusted_vectors)
            values = matrix[np.triu_indices(len(trusted_vectors), 1)]
            pairwise_min = float(values.min())
            pairwise_median = float(np.median(values))
        minimum_sample_median: float | None = None
        sample_median_p25: float | None = None
        if len(ordered) >= 2:
            all_matrix = _pairwise_similarity([sample.embedding for sample in ordered])
            per_sample_medians = np.asarray([
                np.median(np.delete(all_matrix[index], index))
                for index in range(len(ordered))
            ])
            minimum_sample_median = float(per_sample_medians.min())
            sample_median_p25 = float(np.quantile(per_sample_medians, 0.25))
        return EncounterEvidence(
            encounter_id=encounter_id or f"enc-{uuid.uuid4().hex}",
            epoch=self.epoch,
            started_at_ms=float(ordered[0].timestamp_ms),
            ended_at_ms=float(ordered[-1].timestamp_ms),
            observed_sample_count=len(ordered),
            samples=tuple(ordered),
            trusted_sample_ids=tuple(sample.observation_id for sample in trusted_samples),
            trusted_anchors=tuple(trusted_vectors),
            trusted_provenance=tuple(_provenance(sample) for sample in trusted_samples),
            trusted_pairwise_min=pairwise_min,
            trusted_pairwise_median=pairwise_median,
            minimum_sample_median_similarity=minimum_sample_median,
            sample_median_similarity_p25=sample_median_p25,
        )


def encounter_similarity(
    probe: EncounterEvidence,
    reference: EncounterEvidence,
) -> float:
    """Score one encounter against frozen reference anchors.

    Median-of-probe-max keeps the decision at encounter level instead of
    rewarding one lucky frame. Equal anchor budgets are enforced by the
    gallery before this function is used for review suggestions.
    """
    if not probe.trusted_anchors or not reference.trusted_anchors:
        raise ValueError("encounters need trusted anchors")
    reference_matrix = np.stack(reference.trusted_anchors)
    per_probe = [
        float(np.max(reference_matrix @ probe_anchor))
        for probe_anchor in probe.trusted_anchors
    ]
    return float(np.median(per_probe))


def conservative_encounter_similarity(
    first: EncounterEvidence,
    second: EncounterEvidence,
) -> float:
    """Return the weaker of both directed encounter-level comparisons."""
    return min(
        encounter_similarity(first, second),
        encounter_similarity(second, first),
    )


@dataclass(frozen=True, slots=True)
class ProfileSuggestion:
    profile_id: str
    trusted_encounter_id: str
    score: float
    runner_up_margin: float | None


@dataclass(slots=True)
class ProvisionalProfile:
    profile_id: str
    encounter_ids: list[str] = field(default_factory=list)
    trusted_encounter_id: str | None = None


class ProvisionalGallery:
    """Explicit-only encounter graph; similarity is advisory."""

    def __init__(self, policy: GalleryPolicy) -> None:
        self.policy = policy
        self.encounters: dict[str, EncounterEvidence] = {}
        self.profiles: dict[str, ProvisionalProfile] = {}
        self.encounter_profile: dict[str, str] = {}
        self.cannot_link: set[frozenset[str]] = set()

    def _new_profile_id(self) -> str:
        return f"profile-{uuid.uuid4().hex}"

    def add_encounter(
        self,
        encounter: EncounterEvidence,
        *,
        profile_id: str | None = None,
    ) -> str:
        if encounter.encounter_id in self.encounters:
            raise ValueError("encounter already exists")
        target = profile_id or self._new_profile_id()
        if target in self.profiles:
            raise ValueError("new encounter must start in a new provisional profile")
        self.encounters[encounter.encounter_id] = encounter
        self.profiles[target] = ProvisionalProfile(
            profile_id=target,
            encounter_ids=[encounter.encounter_id],
            trusted_encounter_id=encounter.encounter_id,
        )
        self.encounter_profile[encounter.encounter_id] = target
        return target

    def mark_cannot_link(self, first_encounter_id: str, second_encounter_id: str) -> None:
        if first_encounter_id == second_encounter_id:
            raise ValueError("an encounter cannot conflict with itself")
        if first_encounter_id not in self.encounters or second_encounter_id not in self.encounters:
            raise KeyError("cannot-link encounter is unknown")
        if self.encounter_profile[first_encounter_id] == self.encounter_profile[second_encounter_id]:
            raise ValueError("split encounters before marking cannot-link")
        self.cannot_link.add(frozenset((first_encounter_id, second_encounter_id)))

    def clear_cannot_link(self, first_encounter_id: str, second_encounter_id: str) -> None:
        self.cannot_link.discard(frozenset((first_encounter_id, second_encounter_id)))

    def _profile_conflicts(self, encounter_id: str, profile_id: str) -> bool:
        return any(
            frozenset((encounter_id, other)) in self.cannot_link
            for other in self.profiles[profile_id].encounter_ids
            if other != encounter_id
        )

    def _passes_internal_consistency(self, encounter: EncounterEvidence) -> bool:
        floor = self.policy.minimum_sample_median_similarity
        return bool(
            floor is not None
            and encounter.minimum_sample_median_similarity is not None
            and encounter.minimum_sample_median_similarity >= floor
        )

    def suggestions(
        self,
        encounter_id: str,
        *,
        limit: int = 5,
    ) -> list[ProfileSuggestion]:
        encounter = self.encounters[encounter_id]
        budget = self.policy.trusted_anchor_budget
        # Cross-profile similarity is advisory, but we still refuse to surface
        # it from a potentially mixed encounter. No implicit floor is chosen:
        # until research configures one, suggestion generation stays disabled.
        if self.policy.minimum_sample_median_similarity is None:
            return []
        # Equalized anchor counts avoid the max-over-anchor lottery effect.
        if encounter.anchor_count != budget:
            return []
        if not self._passes_internal_consistency(encounter):
            return []
        own_profile = self.encounter_profile[encounter_id]
        scored: list[tuple[str, str, float]] = []
        for profile_id, profile in self.profiles.items():
            if profile_id == own_profile or self._profile_conflicts(encounter_id, profile_id):
                continue
            trusted_id = profile.trusted_encounter_id
            if trusted_id is None:
                continue
            reference = self.encounters[trusted_id]
            if reference.anchor_count != budget:
                continue
            if not self._passes_internal_consistency(reference):
                continue
            scored.append((
                profile_id,
                trusted_id,
                conservative_encounter_similarity(encounter, reference),
            ))
        scored.sort(key=lambda item: item[2], reverse=True)
        result: list[ProfileSuggestion] = []
        for index, (profile_id, trusted_id, score) in enumerate(scored[:max(0, int(limit))]):
            runner_up = scored[index + 1][2] if index + 1 < len(scored) else None
            result.append(ProfileSuggestion(
                profile_id=profile_id,
                trusted_encounter_id=trusted_id,
                score=score,
                runner_up_margin=None if runner_up is None else score - runner_up,
            ))
        return result

    def link_encounter(self, encounter_id: str, target_profile_id: str) -> str:
        if encounter_id not in self.encounters:
            raise KeyError("encounter is unknown")
        if target_profile_id not in self.profiles:
            raise KeyError("target profile is unknown")
        current_profile_id = self.encounter_profile[encounter_id]
        if current_profile_id == target_profile_id:
            return target_profile_id
        if self._profile_conflicts(encounter_id, target_profile_id):
            raise ValueError("cannot-link evidence blocks this profile link")
        current = self.profiles[current_profile_id]
        target = self.profiles[target_profile_id]
        current.encounter_ids.remove(encounter_id)
        target.encounter_ids.append(encounter_id)
        self.encounter_profile[encounter_id] = target_profile_id
        if not current.encounter_ids:
            del self.profiles[current_profile_id]
        elif current.trusted_encounter_id == encounter_id:
            # Removing the trusted encounter from a multi-encounter profile is
            # an explicit split. Do not silently nominate a new reference.
            current.trusted_encounter_id = None
        return target_profile_id

    def unlink_encounter(
        self,
        encounter_id: str,
        *,
        new_profile_id: str | None = None,
    ) -> str:
        if encounter_id not in self.encounters:
            raise KeyError("encounter is unknown")
        current_profile_id = self.encounter_profile[encounter_id]
        current = self.profiles[current_profile_id]
        if len(current.encounter_ids) == 1:
            return current_profile_id
        current.encounter_ids.remove(encounter_id)
        target = new_profile_id or self._new_profile_id()
        if target in self.profiles:
            raise ValueError("new profile id already exists")
        self.profiles[target] = ProvisionalProfile(
            profile_id=target,
            encounter_ids=[encounter_id],
            trusted_encounter_id=encounter_id,
        )
        self.encounter_profile[encounter_id] = target
        if current.trusted_encounter_id == encounter_id:
            current.trusted_encounter_id = None
        return target

    def set_trusted_encounter(self, profile_id: str, encounter_id: str) -> None:
        profile = self.profiles[profile_id]
        if encounter_id not in profile.encounter_ids:
            raise ValueError("trusted encounter must belong to the profile")
        encounter = self.encounters[encounter_id]
        if encounter.anchor_count != self.policy.trusted_anchor_budget:
            raise ValueError("trusted encounter does not have the full anchor budget")
        if (
            self.policy.minimum_sample_median_similarity is not None
            and not self._passes_internal_consistency(encounter)
        ):
            raise ValueError("trusted encounter fails internal-consistency floor")
        profile.trusted_encounter_id = encounter_id

    def snapshot(self) -> dict[str, object]:
        """Return review metadata only; never serialize embeddings."""
        return {
            "encounters": [
                {
                    "encounter_id": encounter.encounter_id,
                    "epoch": encounter.epoch.stable_key,
                    "sample_count": encounter.observed_sample_count,
                    "anchor_count": encounter.anchor_count,
                    "trusted_sample_ids": list(encounter.trusted_sample_ids),
                    "trusted_pairwise_min": encounter.trusted_pairwise_min,
                    "trusted_pairwise_median": encounter.trusted_pairwise_median,
                    "minimum_sample_median_similarity": encounter.minimum_sample_median_similarity,
                    "sample_median_similarity_p25": encounter.sample_median_similarity_p25,
                }
                for encounter in self.encounters.values()
            ],
            "profiles": [
                {
                    "profile_id": profile.profile_id,
                    "encounter_ids": list(profile.encounter_ids),
                    "trusted_encounter_id": profile.trusted_encounter_id,
                }
                for profile in self.profiles.values()
            ],
            "cannot_link_count": len(self.cannot_link),
            "automatic_linking": False,
            "automatic_profile_merge": False,
        }
