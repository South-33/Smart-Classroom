from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Callable, Literal, Mapping, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[4]
_PIPELINE_SRC = _REPO_ROOT / "pipeline" / "src"
for _import_root in (_REPO_ROOT, _PIPELINE_SRC):
    if str(_import_root) not in sys.path:
        sys.path.insert(0, str(_import_root))

from smartcampus.passage.logic import (
    HandoffTransitionDetector,
    HandoffZone,
    MotionEvidence,
    PassageEvent,
    PassagePolicy,
    PassageReconciler,
    TrackObservation,
    _minimum_cost_maximum_matching,
    doorway_position_from_image,
)
from smartcampus.passage.v30 import (
    AppearancePassageReconciler as _AppearancePassageReconciler,
    AppearanceTrackletStabilizer as _AppearanceTrackletStabilizer,
    release_delayed_emergence_evidence as _release_delayed_emergence_evidence,
)
from smartcampus.person.sfsort_adapter import SFSORTTracker

try:
    from .physical_harness import (
        Actor,
        Camera,
        ObservationStressProfile,
        Role,
        Scene,
        TruthEvent,
        _StressState,
        _event_payload,
        _tracker_args,
        _wilson_upper,
        _world_seed,
        actor_state,
        articulated_body_points,
        geometry_calibration,
        ideal_detection,
        installed_research_cameras,
        passage_policy,
        production_zones,
        project_body,
        stressed_detection,
    )
except ImportError:  # Direct experiment-script invocation from the repository root.
    from physical_harness import (  # type: ignore[no-redef]
        Actor,
        Camera,
        ObservationStressProfile,
        Role,
        Scene,
        TruthEvent,
        _StressState,
        _event_payload,
        _tracker_args,
        _wilson_upper,
        _world_seed,
        actor_state,
        articulated_body_points,
        geometry_calibration,
        ideal_detection,
        installed_research_cameras,
        passage_policy,
        production_zones,
        project_body,
        stressed_detection,
    )


CrowdPattern = Literal[
    "opposite_close",
    "double_entry_close",
    "entry_hall_passby",
    "exit_inside_passby",
    "dual_passby_negative",
    "entry_retreat_close",
    "double_exit_close",
    "exit_inside_retreat_close",
    "edge_linger_pair_negative",
    "reverse_edge_linger_pair_negative",
    "exit_return_entry",
]


@dataclass(frozen=True, slots=True)
class CrowdedWorld:
    world_id: str
    split: str
    seed: int
    pattern: CrowdPattern
    actors: tuple[Actor, ...]


class _DelayedDisappearanceTransitionDetector(HandoffTransitionDetector):
    """Research-only detector that separates disappearance hold from emergence grace.

    Production currently uses ``missing_after_ms`` for both meanings. This
    ablation leaves the inherited 220 ms emergence grace unchanged and varies
    only how long a missing local track must stay absent before it can emit an
    ``approach_handoff`` endpoint.
    """

    def __init__(
        self,
        zones: dict[str, HandoffZone],
        *,
        disappearance_after_ms: float,
        emergence_grace_ms: float = 220.0,
        minimum_observations: int = 3,
    ) -> None:
        if disappearance_after_ms <= 0:
            raise ValueError("disappearance_after_ms must be positive")
        super().__init__(
            zones,
            missing_after_ms=emergence_grace_ms,
            minimum_observations=minimum_observations,
        )
        self.disappearance_after_ms = float(disappearance_after_ms)

    def _finish_missing(
        self,
        active: set[tuple[str, int]],
        timestamp_ms: float,
        *,
        force: bool = False,
        observed_slots: set[str] | None = None,
    ) -> list[MotionEvidence]:
        emitted: list[MotionEvidence] = []
        for key, local in list(self._tracks.items()):
            if key in active:
                continue
            if not force and observed_slots is not None and key[0] not in observed_slots:
                continue
            if (
                not force
                and timestamp_ms - local.last.timestamp_ms < self.disappearance_after_ms
            ):
                continue
            self._tracks.pop(key, None)
            if (
                local.observations >= self.minimum_observations
                and self.zones[local.last.camera_role].contains(local.last)
            ):
                emitted.append(
                    self._evidence(
                        local.last,
                        state="approach_handoff",
                        observations=local.observations,
                    )
                )
        return emitted


def _raw_lineage_owned_arrival_evidence(
    stable_evidence: Sequence[MotionEvidence],
    shadow_evidence: Sequence[MotionEvidence],
    *,
    enabled: bool,
    stable_raw_at_timestamp: Mapping[tuple[str, int, float], int] | None = None,
    suppressed: list[dict[str, Any]] | None = None,
) -> tuple[tuple[MotionEvidence, ...], tuple[MotionEvidence, ...]]:
    """Let raw SFSORT lineage own physical emergence without owning identity.

    When enabled, an appearance-stabilized local ID is not allowed to create a
    new physical arrival on its own. Raw-shadow emergence is already remapped
    to the current stable ID before this helper runs, so downstream physical
    gates and optional identity attachment still see the stable ID. Only the
    existence/timing of the emergence comes from the camera-local raw tracker.

    This is endpoint ownership, not event deduplication: stable-ID emergence is
    removed before passage reconciliation and before any event exists.
    """

    stable = tuple(stable_evidence)
    shadow = tuple(shadow_evidence)
    if not enabled:
        return stable, shadow

    retained: list[MotionEvidence] = []
    for item in stable:
        if item.state != "emerge_handoff":
            retained.append(item)
            continue
        if suppressed is not None:
            timestamp_key = round(float(item.timestamp_ms), 3)
            raw_track_id = None
            if stable_raw_at_timestamp is not None:
                raw_track_id = stable_raw_at_timestamp.get(
                    (item.slot_id, int(item.track_id), timestamp_key)
                )
            suppressed.append(
                {
                    "slot_id": item.slot_id,
                    "camera_role": item.camera_role,
                    "stable_track_id": int(item.track_id),
                    "raw_track_id": raw_track_id,
                    "timestamp_ms": float(item.timestamp_ms),
                    "reason": "raw_lineage_owns_physical_arrival",
                }
            )
    return tuple(retained), shadow


def _suppress_nonrecord_raw_relabel_arrivals(
    stable_evidence: Sequence[MotionEvidence],
    *,
    enabled: bool,
    relabel_is_record_discontinuity: Mapping[tuple[str, int], bool],
    stable_raw_at_timestamp: Mapping[tuple[str, int, float], int] | None = None,
    suppressed: list[dict[str, Any]] | None = None,
) -> tuple[MotionEvidence, ...]:
    """Reject only stable-ID relabel arrivals with demonstrated raw continuity.

    A PersonViT stable-ID change is not itself physical evidence. SFSORT can keep
    one raw ID across either a true same-person relabel or a crowded handoff to a
    different person. The latter is allowed only when the relabel frame sets a
    new worst high-stage reciprocal association cost for that raw lineage. This
    is an ordinal, lineage-local geometry test with no passage threshold. Missing
    or incomparable association evidence fails open and preserves the arrival.
    """

    stable = tuple(stable_evidence)
    if not enabled:
        return stable

    retained: list[MotionEvidence] = []
    for item in stable:
        if item.state != "emerge_handoff":
            retained.append(item)
            continue
        record_discontinuity = relabel_is_record_discontinuity.get(
            (item.slot_id, int(item.track_id))
        )
        if record_discontinuity is not False:
            retained.append(item)
            continue
        timestamp_key = round(float(item.timestamp_ms), 3)
        raw_track_id = None
        if stable_raw_at_timestamp is not None:
            raw_track_id = stable_raw_at_timestamp.get(
                (item.slot_id, int(item.track_id), timestamp_key)
            )
        if suppressed is not None:
            suppressed.append(
                {
                    "slot_id": item.slot_id,
                    "camera_role": item.camera_role,
                    "stable_track_id": int(item.track_id),
                    "raw_track_id": raw_track_id,
                    "timestamp_ms": float(item.timestamp_ms),
                    "reason": "stable_relabel_without_record_raw_discontinuity",
                }
            )
    return tuple(retained)


class _LocalSourceContinuityMixin:
    """Camera-local causal contradiction shared by named and anonymous pairing.

    This guard answers only a physical question: can the proposed source have
    crossed to the other camera if that exact stable local track is observed
    again on its source camera after the proposed arrival?  It intentionally
    knows nothing about cross-camera PersonViT similarity or synthetic actor
    truth, so occurrence-only experiments can retain V34's frozen causal
    safety semantic without inheriting its identity gate.
    """

    def __init__(
        self,
        *args: Any,
        reject_source_return_after_arrival: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.reject_source_return_after_arrival = bool(reject_source_return_after_arrival)
        self.local_emergence_timestamps: dict[tuple[str, int], list[float]] = defaultdict(list)
        self.local_observation_timestamps: dict[tuple[str, int], list[float]] = defaultdict(list)
        self.source_contradictions: list[dict[str, Any]] = []
        self.fail_closed_pair_checks: list[dict[str, Any]] = []

    def note_local_evidence(self, evidences: Sequence[MotionEvidence]) -> None:
        for item in evidences:
            if item.state != "emerge_handoff":
                continue
            key = (item.slot_id, int(item.track_id))
            self.local_emergence_timestamps[key].append(float(item.timestamp_ms))

    def note_local_observations(self, observations: Sequence[TrackObservation]) -> None:
        """Record bounded exact-track sightings for source-side contradiction checks."""

        if observations:
            cutoff_ms = max(float(item.timestamp_ms) for item in observations) - float(
                self.policy.pending_ttl_ms
            )
            for key, values in list(self.local_observation_timestamps.items()):
                retained = [timestamp_ms for timestamp_ms in values if timestamp_ms >= cutoff_ms]
                if retained:
                    self.local_observation_timestamps[key] = retained
                else:
                    self.local_observation_timestamps.pop(key, None)
        for item in observations:
            key = (item.slot_id, int(item.track_id))
            self.local_observation_timestamps[key].append(float(item.timestamp_ms))

    def _diagnostic_rejection(
        self,
        *,
        direction: str,
        approach: MotionEvidence,
        emerge: MotionEvidence,
        reason: str,
        extra: dict[str, Any] | None = None,
    ) -> None:
        if not self.capture_pair_diagnostics:
            return
        self.pair_diagnostics.append(
            {
                "direction": direction,
                "reason": reason,
                "cost": None,
                "base_cost": None,
                "appearance_score": None,
                "gap_ms": float(emerge.timestamp_ms) - float(approach.timestamp_ms),
                "approach": {
                    "slot_id": approach.slot_id,
                    "camera_role": approach.camera_role,
                    "track_id": approach.track_id,
                    "timestamp_ms": float(approach.timestamp_ms),
                    "confidence": float(approach.confidence),
                },
                "emerge": {
                    "slot_id": emerge.slot_id,
                    "camera_role": emerge.camera_role,
                    "track_id": emerge.track_id,
                    "timestamp_ms": float(emerge.timestamp_ms),
                    "confidence": float(emerge.confidence),
                },
                **({} if extra is None else extra),
            }
        )

    def _record_source_pair_check(
        self,
        *,
        direction: str,
        approach: MotionEvidence,
        emerge: MotionEvidence,
    ) -> None:
        source_key = (approach.slot_id, int(approach.track_id))
        self.fail_closed_pair_checks.append(
            {
                "direction": direction,
                "slot_id": approach.slot_id,
                "track_id": int(approach.track_id),
                "source_timestamp_ms": float(approach.timestamp_ms),
                "arrival_timestamp_ms": float(emerge.timestamp_ms),
                "known_source_emergence_timestamps_ms": list(
                    self.local_emergence_timestamps.get(source_key, ())
                ),
                "known_source_observation_timestamps_ms": list(
                    self.local_observation_timestamps.get(source_key, ())
                ),
            }
        )

    def _reject_source_return_pair(
        self,
        *,
        direction: str,
        approach: MotionEvidence,
        emerge: MotionEvidence,
    ) -> bool:
        if (
            not self.reject_source_return_after_arrival
            or float(emerge.timestamp_ms) <= float(approach.timestamp_ms) + 1e-9
        ):
            return False
        source_key = (approach.slot_id, int(approach.track_id))
        source_observations_after_arrival = [
            timestamp_ms
            for timestamp_ms in self.local_observation_timestamps.get(source_key, ())
            if timestamp_ms > float(emerge.timestamp_ms) + 1e-9
        ]
        if source_observations_after_arrival:
            return_ms = min(source_observations_after_arrival)
            self.source_contradictions.append(
                {
                    "direction": direction,
                    "slot_id": approach.slot_id,
                    "track_id": int(approach.track_id),
                    "source_timestamp_ms": float(approach.timestamp_ms),
                    "arrival_timestamp_ms": float(emerge.timestamp_ms),
                    "source_return_timestamp_ms": return_ms,
                    "contradiction_kind": "same_stable_track_observed_after_arrival",
                }
            )
            self._diagnostic_rejection(
                direction=direction,
                approach=approach,
                emerge=emerge,
                reason="source_observed_after_arrival",
                extra={"source_return_timestamp_ms": return_ms},
            )
            return True
        returns = [
            timestamp_ms
            for timestamp_ms in self.local_emergence_timestamps.get(source_key, ())
            if timestamp_ms > float(emerge.timestamp_ms) + 1e-9
        ]
        if not returns:
            return False
        return_ms = min(returns)
        self.source_contradictions.append(
            {
                "direction": direction,
                "slot_id": approach.slot_id,
                "track_id": int(approach.track_id),
                "source_timestamp_ms": float(approach.timestamp_ms),
                "arrival_timestamp_ms": float(emerge.timestamp_ms),
                "source_return_timestamp_ms": return_ms,
                "contradiction_kind": "same_stable_track_emerged_after_arrival",
            }
        )
        self._diagnostic_rejection(
            direction=direction,
            approach=approach,
            emerge=emerge,
            reason="source_return_after_arrival",
            extra={"source_return_timestamp_ms": return_ms},
        )
        return True


class _PhysicalOccurrencePassageReconciler(
    _LocalSourceContinuityMixin,
    _AppearancePassageReconciler,
):
    """Research-only occurrence reconciler with no general cross-camera appearance gate.

    This deliberately reuses the frozen V30/V34 motion feature models and
    thresholds while separating the physical question "did somebody cross?"
    from the identity question "were these two endpoints the same person?".
    Camera-local appearance may still stabilize a track before endpoint
    creation. Cross-camera appearance is not a general occurrence requirement.

    Lineage deduplication and appearance-based active-arrival competition are
    intentionally not consulted here. One opt-in structural diagnostic may use
    appearance only when the arrival itself is ambiguous: PersonViT created a
    new stable ID while SFSORT kept the same raw lineage. In that case the
    physically valid source hypothesis competes against same-camera continuation
    of the predecessor fragment. Missing appearance fails open, and no numeric
    appearance threshold is introduced.
    """

    def __init__(
        self,
        *args: Any,
        relabel_predecessors: Mapping[tuple[str, int], int] | None = None,
        local_continuation_competition: bool = False,
        **kwargs: Any,
    ) -> None:
        self.relabel_predecessors = (
            {} if relabel_predecessors is None else relabel_predecessors
        )
        self.local_continuation_competition = bool(local_continuation_competition)
        self.local_continuation_relabel_rejections: list[dict[str, Any]] = []
        super().__init__(*args, **kwargs)

    def _pair_cost(
        self,
        direction: str,
        first: MotionEvidence,
        second: MotionEvidence,
    ) -> float | None:
        approach = first if first.state == "approach_handoff" else second
        emerge = second if first.state == "approach_handoff" else first
        approach_key = (approach.slot_id, approach.track_id)
        emerge_key = (emerge.slot_id, emerge.track_id)
        base: float | None = None
        physical_entry_gate: dict[str, Any] | None = None
        physical_exit_gate: dict[str, Any] | None = None

        self._record_source_pair_check(
            direction=direction,
            approach=approach,
            emerge=emerge,
        )
        if self._reject_source_return_pair(
            direction=direction,
            approach=approach,
            emerge=emerge,
        ):
            return None

        def finish(value: float | None, reason: str) -> float | None:
            if self.capture_pair_diagnostics:
                self.pair_diagnostics.append(
                    {
                        "direction": direction,
                        "reason": reason,
                        "cost": value,
                        "base_cost": base,
                        "appearance_score": None,
                        "occurrence_mode": "physical_only",
                        "gap_ms": float(emerge.timestamp_ms) - float(approach.timestamp_ms),
                        "approach": {
                            "slot_id": approach.slot_id,
                            "camera_role": approach.camera_role,
                            "track_id": approach.track_id,
                            "timestamp_ms": float(approach.timestamp_ms),
                            "confidence": float(approach.confidence),
                        },
                        "emerge": {
                            "slot_id": emerge.slot_id,
                            "camera_role": emerge.camera_role,
                            "track_id": emerge.track_id,
                            "timestamp_ms": float(emerge.timestamp_ms),
                            "confidence": float(emerge.confidence),
                        },
                        "approach_gallery_size": len(self.galleries.get(approach_key, ())),
                        "emerge_gallery_size": len(self.galleries.get(emerge_key, ())),
                        "active_source": approach_key in self.active_track_keys,
                        "approach_lineage": self.track_lineages.get(approach_key),
                        "emerge_lineage": self.track_lineages.get(emerge_key),
                        "competitors": [],
                        "entry_dedup_source_similarity": None,
                        "source_dedup_similarity": None,
                        "physical_entry_gate": physical_entry_gate,
                        "physical_exit_gate": physical_exit_gate,
                    }
                )
            return value

        if self.reject_active_source and approach_key in self.active_track_keys:
            return finish(None, "active_source")
        gap_ms = float(emerge.timestamp_ms) - float(approach.timestamp_ms)
        if direction == "entry" and gap_ms < self.minimum_entry_transition_ms - 1e-9:
            return finish(None, "entry_minimum_transition")
        if direction == "exit" and gap_ms < self.minimum_exit_transition_ms - 1e-9:
            return finish(None, "exit_minimum_transition")
        if self.reject_preexisting_arrival_lineage:
            emerge_lineage = self.track_lineages.get(emerge_key)
            if emerge_lineage is not None:
                first_seen_ms = self.lineage_first_seen_ms.get((emerge.slot_id, emerge_lineage))
                if first_seen_ms is not None and first_seen_ms < approach.timestamp_ms - 1e-9:
                    return finish(None, "preexisting_arrival_lineage")

        base = (
            self.entry_base_reconciler._pair_cost(direction, first, second)  # type: ignore[arg-type]
            if direction == "entry"
            else PassageReconciler._pair_cost(self, direction, first, second)  # type: ignore[arg-type]
        )
        if base is None:
            return finish(None, "base_gate")

        if direction == "entry":
            if self.physical_entry_gate_model is None:
                return finish(None, "missing_physical_entry_gate")
            physical_score, physical_entry_gate = self._physical_entry_score(
                approach, emerge, base
            )
            if physical_score < float(self.physical_entry_gate_threshold):
                return finish(None, "physical_entry_below_threshold")
        else:
            if self.physical_exit_gate_model is None:
                return finish(None, "missing_physical_exit_gate")
            physical_score, physical_exit_gate = self._physical_exit_score(
                approach, emerge, base
            )
            if physical_score < float(self.physical_exit_gate_threshold):
                return finish(None, "physical_exit_below_threshold")

        if self.local_continuation_competition:
            predecessor_id = self.relabel_predecessors.get(emerge_key)
            if predecessor_id is not None:
                predecessor_key = (emerge.slot_id, int(predecessor_id))
                local_score = self._score(
                    self.galleries.get(predecessor_key, ()),
                    self.galleries.get(emerge_key, ()),
                    top_k=self.top_k,
                )
                source_score = self._score(
                    self.galleries.get(approach_key, ()),
                    self.galleries.get(emerge_key, ()),
                    top_k=self.top_k,
                )
                if (
                    local_score is not None
                    and source_score is not None
                    and local_score >= source_score
                ):
                    self.local_continuation_relabel_rejections.append(
                        {
                            "direction": direction,
                            "source_slot_id": approach.slot_id,
                            "source_track_id": int(approach.track_id),
                            "arrival_slot_id": emerge.slot_id,
                            "arrival_track_id": int(emerge.track_id),
                            "predecessor_track_id": int(predecessor_id),
                            "source_score": float(source_score),
                            "local_predecessor_score": float(local_score),
                            "arrival_timestamp_ms": float(emerge.timestamp_ms),
                            "reason": "local_continuation_dominates_relabel",
                        }
                    )
                    return finish(None, "local_continuation_dominates_relabel")
        return finish(base, "accepted_physical_occurrence")


class _FailClosedAppearancePassageReconciler(
    _LocalSourceContinuityMixin,
    _AppearancePassageReconciler,
):
    """Research-only causal vetoes for ambiguous source hypotheses.

    The base V32 reconciler intentionally keeps a source pending after an
    identity rejection and does not see delayed same-camera emergence evidence
    until its normal decision hold expires. These switches test two stricter
    semantics without changing any numeric threshold:

    * a source cannot cross if the same stable local identity re-emerges on the
      source camera after the proposed opposite-camera arrival but before the
      decision is committed;
    * once a source survives a cycle only by failing an appearance gate, later
      fragments cannot resurrect that source through a geometry-only override.
    """

    def __init__(
        self,
        *args: Any,
        reject_source_return_after_arrival: bool = False,
        latch_identity_rejection: bool = False,
        retry_pending_pair_on_gallery_growth: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            *args,
            reject_source_return_after_arrival=reject_source_return_after_arrival,
            **kwargs,
        )
        self.latch_identity_rejection = bool(latch_identity_rejection)
        self.retry_pending_pair_on_gallery_growth = bool(retry_pending_pair_on_gallery_growth)
        self.identity_rejected_sources: set[tuple[str, int]] = set()
        self._cycle_identity_rejections: set[tuple[str, int]] = set()
        self.identity_rejection_latches: list[dict[str, Any]] = []
        self._weak_pending_entry_pairs: dict[
            tuple[str, int, float, str, int, float], tuple[int, int]
        ] = {}
        self.pending_pair_refresh_attempts: list[dict[str, Any]] = []
        self.pending_pair_refresh_confirmations: list[dict[str, Any]] = []

    @staticmethod
    def _pending_entry_pair_key(
        approach: MotionEvidence,
        emerge: MotionEvidence,
    ) -> tuple[str, int, float, str, int, float]:
        return (
            approach.slot_id,
            int(approach.track_id),
            round(float(approach.timestamp_ms), 3),
            emerge.slot_id,
            int(emerge.track_id),
            round(float(emerge.timestamp_ms), 3),
        )

    def _gallery_signature(
        self,
        approach: MotionEvidence,
        emerge: MotionEvidence,
    ) -> tuple[int, int]:
        return (
            len(self.galleries.get((approach.slot_id, int(approach.track_id)), ())),
            len(self.galleries.get((emerge.slot_id, int(emerge.track_id)), ())),
        )

    def _appearance_score_for_pair(
        self,
        approach: MotionEvidence,
        emerge: MotionEvidence,
    ) -> float | None:
        return self._score(
            self.galleries.get((approach.slot_id, int(approach.track_id)), ()),
            self.galleries.get((emerge.slot_id, int(emerge.track_id)), ()),
            top_k=self.top_k,
        )

    def _pair_cost(
        self,
        direction: str,
        first: MotionEvidence,
        second: MotionEvidence,
    ) -> float | None:
        approach = first if first.state == "approach_handoff" else second
        emerge = second if first.state == "approach_handoff" else first
        source_key = (approach.slot_id, int(approach.track_id))
        self._record_source_pair_check(
            direction=direction,
            approach=approach,
            emerge=emerge,
        )
        if self.latch_identity_rejection and source_key in self.identity_rejected_sources:
            self._diagnostic_rejection(
                direction=direction,
                approach=approach,
                emerge=emerge,
                reason="source_identity_rejection_latched",
            )
            return None
        if self._reject_source_return_pair(
            direction=direction,
            approach=approach,
            emerge=emerge,
        ):
            return None

        diagnostic_start = len(self.pair_diagnostics)
        cost = super()._pair_cost(direction, first, second)
        if (
            self.retry_pending_pair_on_gallery_growth
            and direction == "entry"
            and cost is None
        ):
            appearance_score = self._appearance_score_for_pair(approach, emerge)
            appearance_threshold = (
                self.physical_entry_gate_appearance_threshold
                if self.physical_entry_gate_appearance_threshold is not None
                else self.match_threshold
            )
            if (
                appearance_score is not None
                and appearance_score < float(appearance_threshold) - 1e-9
            ):
                self._weak_pending_entry_pairs[
                    self._pending_entry_pair_key(approach, emerge)
                ] = self._gallery_signature(approach, emerge)
        if self.latch_identity_rejection and self.capture_pair_diagnostics:
            for diagnostic in self.pair_diagnostics[diagnostic_start:]:
                if diagnostic.get("reason") in {
                    "appearance_below_threshold",
                    "physical_entry_appearance_below_threshold",
                }:
                    self._cycle_identity_rejections.add(source_key)
        return cost

    def refresh_pending_appearance_pairs(self) -> tuple[PassageEvent, ...]:
        """Retry old entry endpoints only when their exact appearance evidence grew.

        The ordinary reconciler intentionally never revisits an old-pending /
        old-pending pair. This research-only branch permits one narrow form of
        fresh evidence: additional PersonViT embeddings attached to either exact
        stable local track. It never changes endpoint identity or timestamps and
        reruns the complete pair cost, including physical, timing, dedup, and
        causal contradiction checks.
        """

        if not self.retry_pending_pair_on_gallery_growth or not self._weak_pending_entry_pairs:
            return ()
        approaches = [
            event
            for event in self._pending
            if event.direction == "entry" and event.source.state == "approach_handoff"
        ]
        emerges = [
            event
            for event in self._pending
            if event.direction == "entry" and event.source.state == "emerge_handoff"
        ]
        pending_pair_keys = {
            self._pending_entry_pair_key(approach.source, emerge.source)
            for approach in approaches
            for emerge in emerges
        }
        self._weak_pending_entry_pairs = {
            key: signature
            for key, signature in self._weak_pending_entry_pairs.items()
            if key in pending_pair_keys
        }
        if not approaches or not emerges or not self._weak_pending_entry_pairs:
            return ()

        retry_state = dict(self._weak_pending_entry_pairs)
        costs: list[list[float | None]] = []
        attempted_signatures: dict[
            tuple[str, int, float, str, int, float], tuple[int, int]
        ] = {}
        for approach_pending in approaches:
            row: list[float | None] = []
            for emerge_pending in emerges:
                approach = approach_pending.source
                emerge = emerge_pending.source
                key = self._pending_entry_pair_key(approach, emerge)
                previous_signature = retry_state.get(key)
                current_signature = self._gallery_signature(approach, emerge)
                grew = (
                    previous_signature is not None
                    and (
                        current_signature[0] > previous_signature[0]
                        or current_signature[1] > previous_signature[1]
                    )
                )
                if not grew:
                    row.append(None)
                    continue
                attempted_signatures[key] = current_signature
                cost = self._pair_cost("entry", approach, emerge)
                score = self._appearance_score_for_pair(approach, emerge)
                self.pending_pair_refresh_attempts.append(
                    {
                        "source_slot_id": approach.slot_id,
                        "source_track_id": int(approach.track_id),
                        "source_timestamp_ms": float(approach.timestamp_ms),
                        "arrival_slot_id": emerge.slot_id,
                        "arrival_track_id": int(emerge.track_id),
                        "arrival_timestamp_ms": float(emerge.timestamp_ms),
                        "previous_gallery_signature": list(previous_signature),
                        "current_gallery_signature": list(current_signature),
                        "appearance_score": score,
                        "accepted": cost is not None,
                    }
                )
                row.append(cost)
            costs.append(row)

        emitted: list[PassageEvent] = []
        consumed_pending_ids: set[int] = set()
        for approach_index, emerge_index in _minimum_cost_maximum_matching(costs):
            approach_pending = approaches[approach_index]
            emerge_pending = emerges[emerge_index]
            if id(approach_pending) in consumed_pending_ids or id(emerge_pending) in consumed_pending_ids:
                continue
            approach = approach_pending.source
            emerge = emerge_pending.source
            if approach_pending not in self._pending or emerge_pending not in self._pending:
                continue
            self._pending.remove(approach_pending)
            self._pending.remove(emerge_pending)
            event = self._confirm(approach_pending, approach, emerge)
            self._record_event(event)
            self._link_unidentified_endpoint(event)
            self._recently_consumed[(approach.slot_id, approach.track_id)] = (
                event.timestamp_ms,
                approach.state,
            )
            self._recently_consumed[(emerge.slot_id, emerge.track_id)] = (
                event.timestamp_ms,
                emerge.state,
            )
            if not self.policy.shadow_only:
                self.occupancy.apply(event)
            consumed_pending_ids.update((id(approach_pending), id(emerge_pending)))
            emitted.append(event)
            self.pending_pair_refresh_confirmations.append(
                {
                    "event_id": event.event_id,
                    "source_slot_id": approach.slot_id,
                    "source_track_id": int(approach.track_id),
                    "source_timestamp_ms": float(approach.timestamp_ms),
                    "arrival_slot_id": emerge.slot_id,
                    "arrival_track_id": int(emerge.track_id),
                    "arrival_timestamp_ms": float(emerge.timestamp_ms),
                    "appearance_score": self._appearance_score_for_pair(approach, emerge),
                }
            )

        live_endpoint_keys = {
            (event.source.slot_id, int(event.source.track_id), round(float(event.source.timestamp_ms), 3))
            for event in self._pending
        }
        self._weak_pending_entry_pairs = {
            key: attempted_signatures.get(key, signature)
            for key, signature in self._weak_pending_entry_pairs.items()
            if (key[0], key[1], key[2]) in live_endpoint_keys
            and (key[3], key[4], key[5]) in live_endpoint_keys
        }
        return tuple(emitted)

    def observe_many(self, evidences: Sequence[MotionEvidence]) -> tuple[Any, ...]:
        self._cycle_identity_rejections.clear()
        emitted = super().observe_many(evidences)
        if self.latch_identity_rejection and self._cycle_identity_rejections:
            pending_sources = {
                (event.source.slot_id, int(event.source.track_id))
                for event in self._pending
                if event.source.state == "approach_handoff"
            }
            for source_key in sorted(self._cycle_identity_rejections & pending_sources):
                if source_key in self.identity_rejected_sources:
                    continue
                self.identity_rejected_sources.add(source_key)
                self.identity_rejection_latches.append(
                    {"slot_id": source_key[0], "track_id": source_key[1]}
                )
        return emitted


@dataclass(frozen=True, slots=True)
class _ProjectedActor:
    actor_id: str
    bbox: tuple[float, float, float, float]
    depth: float
    confidence: float
    appearance_occluder_actor_id: str | None = None
    appearance_overlap_fraction: float = 0.0


@dataclass(slots=True)
class _CrossCameraAppearanceState:
    prototype: np.ndarray
    last_seen_ms: float
    label: str
    linked: bool = False
    observations: int = 1


class _CrossCameraAppearanceResolver:
    """Research-only transient identity clusters from cross-camera appearance.

    Every camera-local track starts with its own label. A still-unlinked track
    may adopt the label of one recent opposite-camera track when appearance is
    both strong enough and separated from the next-best candidate. Linked
    labels are then frozen for the remainder of that local track.

    The labels are deliberately transient experiment IDs, not known-person
    identities. They are used only to exercise the reconciler's existing exact
    identity gate without synthetic actor truth.
    """

    def __init__(
        self,
        *,
        match_threshold: float,
        minimum_margin: float,
        window_ms: float,
    ) -> None:
        self.match_threshold = float(match_threshold)
        self.minimum_margin = float(minimum_margin)
        self.window_ms = float(window_ms)
        self.next_label = 1
        self.states: dict[tuple[Role, int], _CrossCameraAppearanceState] = {}

    @staticmethod
    def _normalized(vector: np.ndarray) -> np.ndarray:
        value = np.asarray(vector, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(value))
        return value if norm <= 1e-12 else value / norm

    def _new_state(
        self,
        role: Role,
        local_identity: int,
        embedding: np.ndarray,
        timestamp_ms: float,
    ) -> _CrossCameraAppearanceState:
        state = _CrossCameraAppearanceState(
            prototype=self._normalized(embedding),
            last_seen_ms=float(timestamp_ms),
            label=f"appearance-cluster:{self.next_label}",
        )
        self.next_label += 1
        self.states[(role, local_identity)] = state
        return state

    def _update(
        self,
        state: _CrossCameraAppearanceState,
        embedding: np.ndarray,
        timestamp_ms: float,
    ) -> None:
        current = self._normalized(embedding)
        count = min(8, state.observations)
        state.prototype = self._normalized(state.prototype * count + current)
        state.observations = min(8, state.observations + 1)
        state.last_seen_ms = float(timestamp_ms)

    def assign(
        self,
        *,
        role: Role,
        local_identity: int,
        embedding: np.ndarray,
        timestamp_ms: float,
    ) -> str:
        key = (role, int(local_identity))
        state = self.states.get(key)
        if state is None:
            state = self._new_state(role, int(local_identity), embedding, timestamp_ms)
        else:
            self._update(state, embedding, timestamp_ms)

        if state.linked:
            return state.label

        ranked: list[tuple[float, tuple[Role, int], _CrossCameraAppearanceState]] = []
        for candidate_key, candidate in self.states.items():
            if candidate_key[0] == role:
                continue
            # One transient cluster represents one camera-local track pair.
            # Reusing an already-linked state would allow unrelated tracks to
            # acquire the same label through a transitive bridge even when
            # their direct appearance similarity is below threshold.
            if candidate.linked:
                continue
            age_ms = float(timestamp_ms) - candidate.last_seen_ms
            if age_ms < 0.0 or age_ms > self.window_ms:
                continue
            ranked.append(
                (
                    float(np.dot(state.prototype, candidate.prototype)),
                    candidate_key,
                    candidate,
                )
            )
        ranked.sort(key=lambda item: item[0], reverse=True)
        if not ranked or ranked[0][0] < self.match_threshold:
            return state.label
        second = ranked[1][0] if len(ranked) > 1 else -1.0
        if ranked[0][0] - second < self.minimum_margin:
            return state.label

        candidate = ranked[0][2]
        state.label = candidate.label
        state.linked = True
        candidate.linked = True
        return state.label


def _release_batched_emergence_evidence(
    evidences: Sequence[MotionEvidence],
    *,
    now_ms: float,
    delay_ms: float,
    pending: list[tuple[float, MotionEvidence]],
) -> list[MotionEvidence]:
    """Release causal arrival cohorts together instead of greedily one by one.

    The first held emergence opens a cohort spanning ``delay_ms`` of capture
    time. Every emergence captured in that span is released in one
    ``observe_many`` call only after the newest member has itself aged by the
    same delay. This preserves the existing per-arrival appearance hold while
    allowing the reconciler's bipartite matcher to compare close arrivals as a
    batch. Non-emergence evidence remains immediate.
    """

    if delay_ms < 0:
        raise ValueError("delay_ms must be non-negative")
    if delay_ms == 0:
        return _release_delayed_emergence_evidence(
            evidences,
            now_ms=now_ms,
            delay_ms=delay_ms,
            pending=pending,
        )

    ready: list[MotionEvidence] = []
    for evidence in evidences:
        if evidence.state == "emerge_handoff":
            pending.append((float(evidence.timestamp_ms) + float(delay_ms), evidence))
        else:
            ready.append(evidence)

    pending.sort(key=lambda item: item[1].timestamp_ms)
    while pending:
        first_timestamp_ms = float(pending[0][1].timestamp_ms)
        cohort_limit_ms = first_timestamp_ms + float(delay_ms)
        cohort_count = 0
        cohort_release_ms = first_timestamp_ms + float(delay_ms)
        for release_ms, evidence in pending:
            if float(evidence.timestamp_ms) > cohort_limit_ms + 1e-9:
                break
            cohort_count += 1
            cohort_release_ms = max(cohort_release_ms, float(release_ms))
        if cohort_release_ms > float(now_ms) + 1e-9:
            break
        ready.extend(evidence for _release_ms, evidence in pending[:cohort_count])
        del pending[:cohort_count]

    ready.sort(key=lambda item: item.timestamp_ms)
    return ready


def _release_delayed_all_evidence(
    evidences: Sequence[MotionEvidence],
    *,
    now_ms: float,
    delay_ms: float,
    pending: list[tuple[float, MotionEvidence]],
) -> list[MotionEvidence]:
    """Apply one fixed lag to the whole local handoff evidence stream.

    Delaying only arrivals changes capture-time ordering because a repeated
    source endpoint can refresh the reconciler while the earlier arrival is
    still held. A true fixed-lag window delays both sides equally so the
    reconciler sees the same causal endpoint order, just later in wall-clock
    time. Capture timestamps remain untouched.
    """

    if delay_ms < 0:
        raise ValueError("delay_ms must be non-negative")
    ready: list[MotionEvidence] = []
    retained: list[tuple[float, MotionEvidence]] = []
    for release_ms, evidence in pending:
        if release_ms <= float(now_ms) + 1e-9:
            ready.append(evidence)
        else:
            retained.append((release_ms, evidence))
    pending[:] = retained
    for evidence in evidences:
        if delay_ms > 0:
            pending.append((float(evidence.timestamp_ms) + float(delay_ms), evidence))
        else:
            ready.append(evidence)
    ready.sort(key=lambda item: item.timestamp_ms)
    return ready




def generate_crowded_worlds(
    count: int,
    *,
    split: str,
    base_seed: int = 20260906,
) -> list[CrowdedWorld]:
    patterns: tuple[CrowdPattern, ...] = (
        "opposite_close",
        "double_entry_close",
        "entry_hall_passby",
        "exit_inside_passby",
        "dual_passby_negative",
        "entry_retreat_close",
    )
    worlds: list[CrowdedWorld] = []
    for index in range(count):
        seed = _world_seed(base_seed, split, index)
        rng = random.Random(seed)
        pattern = patterns[index % len(patterns)]
        base_x = rng.uniform(1.92, 2.55)
        separation = rng.uniform(0.22, 0.42)
        second_x = min(2.92, base_x + separation)
        delay_ms = rng.uniform(80.0, 420.0)
        first_height = rng.uniform(1.58, 1.91)
        second_height = rng.uniform(1.55, 1.94)

        def actor(
            suffix: str,
            scenario: str,
            x: float,
            height: float,
            start_ms: float,
        ) -> Actor:
            return Actor(
                actor_id=f"actor-{index:04d}-{suffix}",
                scenario=scenario,  # type: ignore[arg-type]
                x=x,
                height=height,
                start_ms=start_ms,
                end_ms=start_ms + 3900.0,
            )

        if pattern == "opposite_close":
            actors = (
                actor("a", "entry", base_x, first_height, 300.0),
                actor("b", "exit", second_x, second_height, 300.0 + delay_ms),
            )
        elif pattern == "double_entry_close":
            actors = (
                actor("a", "entry", base_x, first_height, 300.0),
                actor("b", "entry", second_x, second_height, 300.0 + delay_ms),
            )
        elif pattern == "entry_hall_passby":
            actors = (
                actor("a", "entry", base_x, first_height, 300.0 + delay_ms * 0.5),
                actor("b", "hall_passby", second_x, second_height, 300.0),
            )
        elif pattern == "exit_inside_passby":
            actors = (
                actor("a", "exit", base_x, first_height, 300.0 + delay_ms * 0.5),
                actor("b", "inside_passby", second_x, second_height, 300.0),
            )
        elif pattern == "dual_passby_negative":
            actors = (
                actor("a", "hall_passby", base_x, first_height, 300.0),
                actor("b", "inside_passby", second_x, second_height, 300.0 + delay_ms),
            )
        else:
            actors = (
                actor("a", "entry", base_x, first_height, 300.0),
                actor("b", "hall_retreat", second_x, second_height, 300.0 + delay_ms * 0.5),
            )
        worlds.append(
            CrowdedWorld(
                world_id=f"{split}-{index:04d}",
                split=split,
                seed=seed,
                pattern=pattern,
                actors=actors,
            )
        )
    return worlds




def generate_mirrored_crowded_worlds(
    count: int,
    *,
    split: str,
    base_seed: int = 20260906,
) -> list[CrowdedWorld]:
    """Exit-heavy mirror of ``generate_crowded_worlds`` for balanced training.

    Historical crowded splits remain untouched. Equal counts from the original
    and mirrored generators yield symmetric entry/exit truth pressure.
    """

    if count <= 0:
        raise ValueError("count must be positive")
    patterns: tuple[CrowdPattern, ...] = (
        "opposite_close",
        "double_exit_close",
        "exit_inside_passby",
        "entry_hall_passby",
        "dual_passby_negative",
        "exit_inside_retreat_close",
    )
    worlds: list[CrowdedWorld] = []
    for index in range(count):
        seed = _world_seed(base_seed, f"{split}:mirrored", index)
        rng = random.Random(seed)
        pattern = patterns[index % len(patterns)]
        base_x = rng.uniform(1.92, 2.55)
        separation = rng.uniform(0.22, 0.42)
        second_x = min(2.92, base_x + separation)
        delay_ms = rng.uniform(80.0, 420.0)
        first_height = rng.uniform(1.58, 1.91)
        second_height = rng.uniform(1.55, 1.94)

        def actor(
            suffix: str,
            scenario: str,
            x: float,
            height: float,
            start_ms: float,
        ) -> Actor:
            return Actor(
                actor_id=f"mirror-{index:04d}-{suffix}",
                scenario=scenario,  # type: ignore[arg-type]
                x=x,
                height=height,
                start_ms=start_ms,
                end_ms=start_ms + 3900.0,
            )

        if pattern == "opposite_close":
            actors = (
                actor("a", "entry", base_x, first_height, 300.0),
                actor("b", "exit", second_x, second_height, 300.0 + delay_ms),
            )
        elif pattern == "double_exit_close":
            actors = (
                actor("a", "exit", base_x, first_height, 300.0),
                actor("b", "exit", second_x, second_height, 300.0 + delay_ms),
            )
        elif pattern == "exit_inside_passby":
            actors = (
                actor("a", "exit", base_x, first_height, 300.0 + delay_ms * 0.5),
                actor("b", "inside_passby", second_x, second_height, 300.0),
            )
        elif pattern == "entry_hall_passby":
            actors = (
                actor("a", "entry", base_x, first_height, 300.0 + delay_ms * 0.5),
                actor("b", "hall_passby", second_x, second_height, 300.0),
            )
        elif pattern == "dual_passby_negative":
            actors = (
                actor("a", "hall_passby", base_x, first_height, 300.0),
                actor("b", "inside_passby", second_x, second_height, 300.0 + delay_ms),
            )
        else:
            actors = (
                actor("a", "exit", base_x, first_height, 300.0),
                actor("b", "inside_retreat", second_x, second_height, 300.0 + delay_ms * 0.5),
            )
        worlds.append(
            CrowdedWorld(
                world_id=f"{split}-{index:04d}",
                split=split,
                seed=seed,
                pattern=pattern,
                actors=actors,
            )
        )
    return worlds


def generate_reverse_edge_linger_worlds(
    count: int,
    *,
    split: str,
    base_seed: int = 20260906,
) -> list[CrowdedWorld]:
    """Generate no-passage worlds that can mimic a false *entry*.

    An unrelated outside person retires near the handoff region while a
    different inside person appears around the same time. This is the
    direction-reversed companion to the archive-derived false-exit family.
    """

    if count <= 0:
        raise ValueError("count must be positive")
    worlds: list[CrowdedWorld] = []
    for index in range(count):
        seed = _world_seed(base_seed, f"{split}:reverse_edge_linger_pair_negative", index)
        rng = random.Random(seed)
        outside_start = rng.uniform(250.0, 700.0)
        outside_duration = rng.uniform(1600.0, 4200.0)
        outside = Actor(
            actor_id=f"reverse-edge-{index:04d}-outside",
            scenario="outside_edge_linger",
            x=rng.uniform(1.98, 2.62),
            height=rng.uniform(1.55, 1.93),
            start_ms=outside_start,
            end_ms=outside_start + outside_duration,
        )
        inside_start = max(100.0, outside.end_ms + rng.uniform(-950.0, 250.0))
        inside = Actor(
            actor_id=f"reverse-edge-{index:04d}-inside",
            scenario="inside_edge_linger",
            x=rng.uniform(1.44, 1.74),
            height=rng.uniform(1.55, 1.93),
            start_ms=inside_start,
            end_ms=inside_start + rng.uniform(1400.0, 3600.0),
        )
        worlds.append(
            CrowdedWorld(
                world_id=f"{split}-{index:04d}",
                split=split,
                seed=seed,
                pattern="reverse_edge_linger_pair_negative",
                actors=(outside, inside),
            )
        )
    return worlds

def generate_slow_passage_worlds(
    count: int,
    *,
    split: str,
    base_seed: int = 20260906,
) -> list[CrowdedWorld]:
    """Generate slow out-and-back passages that stress short endpoint motion.

    The original archive-failure family deliberately remains unchanged. This
    companion family targets a fidelity gap exposed by reviewed real exits:
    genuine departures can move only a fraction of one box width during the
    final 600 ms before retirement. Longer crossing durations reduce the
    synthetic endpoint displacement without changing physical truth.
    """

    if count <= 0:
        raise ValueError("count must be positive")
    worlds: list[CrowdedWorld] = []
    for index in range(count):
        seed = _world_seed(base_seed, f"{split}:slow_exit_return_entry", index)
        rng = random.Random(seed)
        start_ms = rng.uniform(350.0, 850.0)
        # Empirically this range places the final 600 ms source motion in the
        # same order as reviewed installed-camera exits while keeping the
        # cross-camera transition inside the existing 2.6 s pairing window.
        duration = rng.uniform(19_000.0, 25_000.0)
        actor = Actor(
            actor_id=f"slow-passage-{index:04d}-returner",
            scenario="exit_return_entry",
            x=rng.uniform(1.90, 2.72),
            height=rng.uniform(1.56, 1.94),
            start_ms=start_ms,
            end_ms=start_ms + duration,
        )
        worlds.append(
            CrowdedWorld(
                world_id=f"{split}-{index:04d}",
                split=split,
                seed=seed,
                pattern="exit_return_entry",
                actors=(actor,),
            )
        )
    return worlds

def _truth_for_actor(world_id: str, actor: Actor) -> list[TruthEvent]:
    if actor.scenario not in {"entry", "exit", "exit_return_entry"}:
        return []
    crossings: list[tuple[str, float]] = []
    previous: tuple[float, float] | None = None
    for timestamp_ms in np.linspace(actor.start_ms, actor.end_ms, 4001):
        state = actor_state(actor, float(timestamp_ms))
        if state is None:
            continue
        y = state[0][1]
        if previous is not None and ((previous[1] <= 0.0 < y) or (previous[1] >= 0.0 > y)):
            t0, y0 = previous
            delta_y = y - y0
            if abs(delta_y) <= 1e-12:
                continue
            fraction = -y0 / delta_y
            crossing_ms = t0 + (float(timestamp_ms) - t0) * fraction
            direction = "entry" if y > y0 else "exit"
            if not crossings or abs(crossing_ms - crossings[-1][1]) > 1e-6:
                crossings.append((direction, crossing_ms))
        previous = (float(timestamp_ms), y)
    if actor.scenario in {"entry", "exit"} and len(crossings) != 1:
        raise RuntimeError(
            f"crossing actor {actor.actor_id} expected one crossing, got {crossings}"
        )
    if actor.scenario == "exit_return_entry":
        directions = [direction for direction, _timestamp in crossings]
        if directions != ["exit", "entry"]:
            raise RuntimeError(
                f"out-and-back actor {actor.actor_id} expected exit+entry, got {crossings}"
            )
    return [
        TruthEvent(
            world_id=world_id,
            actor_id=actor.actor_id,
            occurrence=occurrence,
            direction=direction,  # type: ignore[arg-type]
            timestamp_ms=crossing_ms,
        )
        for occurrence, (direction, crossing_ms) in enumerate(crossings)
    ]


def truth_for_crowded_world(world: CrowdedWorld) -> list[TruthEvent]:
    return [
        truth
        for actor in world.actors
        for truth in _truth_for_actor(world.world_id, actor)
    ]


def generate_archive_failure_family_worlds(
    count_per_pattern: int,
    *,
    split: str,
    base_seed: int = 20260906,
) -> list[CrowdedWorld]:
    """Generate varied development worlds reconstructed from real archive failures.

    This family is intentionally separate from ``generate_crowded_worlds`` so
    historical synthetic splits stay stable. The real clips define failure
    mechanisms only. Numeric world instances are randomized and remain
    development evidence, never acceptance evidence.
    """

    if count_per_pattern <= 0:
        raise ValueError("count_per_pattern must be positive")
    worlds: list[CrowdedWorld] = []
    index = 0
    for pattern in ("edge_linger_pair_negative", "exit_return_entry"):
        for local_index in range(count_per_pattern):
            seed = _world_seed(base_seed, f"{split}:{pattern}", local_index)
            rng = random.Random(seed)
            if pattern == "edge_linger_pair_negative":
                inside_start = rng.uniform(250.0, 700.0)
                duration = rng.uniform(1600.0, 4200.0)
                inside = Actor(
                    actor_id=f"archive-failure-{index:04d}-inside",
                    scenario="inside_edge_linger",
                    x=rng.uniform(1.44, 1.74),
                    height=rng.uniform(1.55, 1.93),
                    start_ms=inside_start,
                    end_ms=inside_start + duration,
                )
                # Outside person overlaps the inside retirement. The offset is
                # varied around that retirement so local-ID turnover, emergence
                # timing and appearance ambiguity can all be stressed later.
                outside_start = max(100.0, inside.end_ms + rng.uniform(-950.0, 250.0))
                outside = Actor(
                    actor_id=f"archive-failure-{index:04d}-outside",
                    scenario="outside_edge_linger",
                    x=rng.uniform(1.98, 2.62),
                    height=rng.uniform(1.52, 1.96),
                    start_ms=outside_start,
                    end_ms=outside_start + rng.uniform(1400.0, 3600.0),
                )
                actors = (inside, outside)
            else:
                start_ms = rng.uniform(250.0, 650.0)
                duration = rng.uniform(5200.0, 9000.0)
                actors = (
                    Actor(
                        actor_id=f"archive-failure-{index:04d}-returner",
                        scenario="exit_return_entry",
                        x=rng.uniform(1.90, 2.72),
                        height=rng.uniform(1.56, 1.94),
                        start_ms=start_ms,
                        end_ms=start_ms + duration,
                    ),
                )
            worlds.append(
                CrowdedWorld(
                    world_id=f"{split}-{index:04d}",
                    split=split,
                    seed=seed,
                    pattern=pattern,  # type: ignore[arg-type]
                    actors=actors,
                )
            )
            index += 1
    return worlds


def _bbox_area(box: Sequence[float]) -> float:
    return max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))


def _intersection_fraction(target: Sequence[float], blocker: Sequence[float]) -> float:
    x1 = max(float(target[0]), float(blocker[0]))
    y1 = max(float(target[1]), float(blocker[1]))
    x2 = min(float(target[2]), float(blocker[2]))
    y2 = min(float(target[3]), float(blocker[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return intersection / max(1.0, _bbox_area(target))


def _iou(left: Sequence[float], right: Sequence[float]) -> float:
    x1 = max(float(left[0]), float(right[0]))
    y1 = max(float(left[1]), float(right[1]))
    x2 = min(float(left[2]), float(right[2]))
    y2 = min(float(left[3]), float(right[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = _bbox_area(left) + _bbox_area(right) - intersection
    return 0.0 if union <= 0.0 else intersection / union


def crowded_detection_frame_count(world: CrowdedWorld, *, fps: float = 30.0) -> int:
    if fps <= 0.0:
        raise ValueError("fps must be positive")
    frame_period_ms = 1000.0 / fps
    final_ms = max(actor.end_ms for actor in world.actors) + 400.0
    return int(math.ceil(final_ms / frame_period_ms)) + 1


def generate_crowded_detection_stream(
    world: CrowdedWorld,
    *,
    cameras: dict[Role, Camera],
    scene: Scene,
    fps: float = 30.0,
    stress_profile: ObservationStressProfile | None = None,
    pair_source_skew_ms: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Generate shared ideal rows with a bounded person-person occlusion proxy.

    The proxy only suppresses a farther box when a nearer box covers most of
    it. It does not claim detector-equivalent crowd behavior or simulate merged
    YOLO boxes. Its purpose is to exercise production tracking/reconciliation
    with multiple simultaneous actors before a richer renderer is qualified.
    """

    frame_period_ms = 1000.0 / fps
    frame_count = crowded_detection_frame_count(world, fps=fps)
    if pair_source_skew_ms is not None and len(pair_source_skew_ms) != frame_count:
        raise ValueError(
            "pair_source_skew_ms must contain exactly one signed A-minus-B skew per frame"
        )
    frames: list[dict[Role, dict[str, Any]]] = []
    digest = hashlib.sha256()
    max_simultaneous = Counter()
    occlusion_drops = Counter()
    stress_drops = Counter()
    stress_states: dict[tuple[Role, str], _StressState] = {}
    for role in cameras:
        for actor in world.actors:
            digest_seed = hashlib.sha256(
                f"{world.seed}:crowd-stress:{role}:{actor.actor_id}".encode("utf-8")
            ).digest()
            stress_states[(role, actor.actor_id)] = _StressState(
                random.Random(int.from_bytes(digest_seed[:8], "big"))
            )

    for frame_index in range(frame_count):
        timestamp_ms = frame_index * frame_period_ms
        frame_payload: dict[Role, dict[str, Any]] = {}
        for role, camera in cameras.items():
            role_timestamp_ms = timestamp_ms
            if pair_source_skew_ms is not None:
                signed_skew_ms = float(pair_source_skew_ms[frame_index])
                # Camera A is the fixed inside view and Camera B is the fixed
                # outside view. Split the signed A-minus-B source skew around
                # the nominal pair center so neither camera receives a built-in
                # lead or lag bias.
                role_timestamp_ms += (0.5 if role == "inside" else -0.5) * signed_skew_ms
            projected: list[_ProjectedActor] = []
            for actor in world.actors:
                state = actor_state(actor, role_timestamp_ms)
                if state is None:
                    continue
                center, heading = state
                body = articulated_body_points(
                    center,
                    height=actor.height,
                    heading=heading,
                    gait_phase=role_timestamp_ms / 430.0 * math.tau,
                )
                body_projection = project_body(camera, body, scene)
                if stress_profile is None:
                    row = ideal_detection(body_projection, camera)
                else:
                    row, stress_dropped = stressed_detection(
                        body_projection,
                        camera,
                        profile=stress_profile,
                        state=stress_states[(role, actor.actor_id)],
                    )
                    if stress_dropped:
                        stress_drops[role] += 1
                if not len(row):
                    continue
                torso = camera.project((center[0], center[1], actor.height * 0.5))
                if torso is None:
                    continue
                projected.append(
                    _ProjectedActor(
                        actor_id=actor.actor_id,
                        bbox=tuple(float(value) for value in row[0, :4]),
                        depth=float(torso[2]),
                        confidence=float(row[0, 4]),
                    )
                )

            max_simultaneous[role] = max(max_simultaneous[role], len(projected))
            kept: list[_ProjectedActor] = []
            for candidate in sorted(projected, key=lambda item: item.depth):
                overlaps = [
                    (_intersection_fraction(candidate.bbox, nearer.bbox), nearer)
                    for nearer in kept
                ]
                covered, occluder = (
                    max(overlaps, key=lambda pair: pair[0])
                    if overlaps
                    else (0.0, None)
                )
                if covered >= 0.72:
                    occlusion_drops[role] += 1
                    continue
                confidence = max(0.05, candidate.confidence - 0.18 * covered)
                kept.append(
                    dataclasses.replace(
                        candidate,
                        confidence=confidence,
                        appearance_occluder_actor_id=(
                            None if occluder is None or covered <= 0.0 else occluder.actor_id
                        ),
                        appearance_overlap_fraction=float(covered),
                    )
                )

            rows = np.asarray(
                [(*item.bbox, item.confidence, 0.0) for item in kept],
                dtype=np.float32,
            )
            if not len(rows):
                rows = np.empty((0, 6), dtype=np.float32)
            actors = [item.actor_id for item in kept]
            crowd_overlap_fractions = [
                max(
                    (
                        _intersection_fraction(item.bbox, other.bbox)
                        for other in kept
                        if other.actor_id != item.actor_id
                    ),
                    default=0.0,
                )
                for item in kept
            ]
            frame_payload[role] = {
                "rows": rows,
                "actors": actors,
                # Research-only metadata. The legacy detection digest below intentionally
                # remains rows+actor IDs only so every frozen pre-existing stream digest
                # keeps its original meaning. New appearance-stress plans must bind the
                # stress settings separately.
                "appearance_overlap": [
                    {
                        "occluder_actor_id": item.appearance_occluder_actor_id,
                        "fraction": item.appearance_overlap_fraction,
                    }
                    for item in kept
                ],
                # Observable crowding proxy. Unlike ``appearance_overlap`` this
                # does not use synthetic depth or identify a foreground actor;
                # it can be reproduced from production person boxes alone.
                "crowd_overlap_fraction": crowd_overlap_fractions,
            }
            if pair_source_skew_ms is not None:
                frame_payload[role]["source_timestamp_ms"] = float(role_timestamp_ms)
            digest.update(role.encode("ascii"))
            digest.update(frame_index.to_bytes(4, "little", signed=False))
            digest.update(rows.tobytes())
            digest.update("|".join(actors).encode("utf-8"))
        frames.append(frame_payload)

    return {
        "fps": fps,
        "frames": frames,
        "digest_sha256": digest.hexdigest(),
        "max_simultaneous_detections": dict(max_simultaneous),
        "occlusion_drops": dict(occlusion_drops),
        "stress_drops": dict(stress_drops),
        "stress_profile": None if stress_profile is None else dataclasses.asdict(stress_profile),
    }


def _assign_track_actors(
    tracked: np.ndarray,
    detections: np.ndarray,
    detection_actors: Sequence[str],
    previous: dict[int, str],
) -> dict[int, str | None]:
    assignments: dict[int, str | None] = {
        int(row[4]): previous.get(int(row[4])) for row in tracked
    }
    if not len(tracked) or not len(detections):
        return assignments

    overlaps = np.asarray(
        [
            [_iou(track[:4], detection[:4]) for detection in detections]
            for track in tracked
        ],
        dtype=np.float64,
    )
    minimum_iou = 0.25
    minimum_margin = 0.08

    for track_index, track in enumerate(tracked):
        ranked_detections = np.argsort(overlaps[track_index])[::-1]
        detection_index = int(ranked_detections[0])
        best = float(overlaps[track_index, detection_index])
        second = (
            float(overlaps[track_index, int(ranked_detections[1])])
            if len(ranked_detections) > 1
            else 0.0
        )
        if best < minimum_iou or best - second < minimum_margin:
            continue

        ranked_tracks = np.argsort(overlaps[:, detection_index])[::-1]
        if int(ranked_tracks[0]) != track_index:
            continue
        competing = (
            float(overlaps[int(ranked_tracks[1]), detection_index])
            if len(ranked_tracks) > 1
            else 0.0
        )
        if best - competing < minimum_margin:
            continue

        track_id = int(track[4])
        assignments[track_id] = detection_actors[detection_index]
    return assignments


def _support_identity_candidate(
    stabilizer: _AppearanceTrackletStabilizer,
    embedding: np.ndarray,
    *,
    timestamp_ms: float,
    occupied: set[int],
    maximum_gap_ms: float,
    minimum_prior_observations: int,
) -> tuple[int, float, float] | None:
    """Match one detector-only observation to an established local identity.

    This intentionally cannot create an identity. It only returns a recent,
    already-established state when the existing production appearance match and
    margin gates agree. The caller is responsible for doorway-zone and raw
    lineage checks before admitting the observation to endpoint construction.
    """

    current = stabilizer._normalized(embedding)
    ranked: list[tuple[float, int]] = []
    for identity, state in stabilizer.states.items():
        if identity in occupied:
            continue
        if state.observations < minimum_prior_observations:
            continue
        if float(timestamp_ms) - state.last_seen_ms > maximum_gap_ms + 1e-9:
            continue
        ranked.append((stabilizer._state_similarity(current, state), identity))
    ranked.sort(reverse=True)
    if not ranked or ranked[0][0] < stabilizer.match_threshold:
        return None
    second = ranked[1][0] if len(ranked) > 1 else -1.0
    margin = ranked[0][0] - second
    if margin < stabilizer.minimum_margin:
        return None
    return ranked[0][1], float(ranked[0][0]), float(margin)


def _appearance_dissimilar_stable_turnover(
    reconciler: _AppearancePassageReconciler,
    galleries: Mapping[tuple[str, int], Sequence[np.ndarray]],
    *,
    slot_id: str,
    source_track_id: int,
    active_track_id: int,
) -> tuple[bool, float | None]:
    """Fail closed unless one raw lineage clearly changed local appearance identity.

    The comparison deliberately reuses the reconciler's existing passage
    gallery score and match threshold. No source-continuity-specific threshold
    is introduced. Missing appearance evidence therefore keeps the historical
    raw-active suppression in force.
    """

    score = reconciler._score(
        galleries.get((slot_id, int(source_track_id)), ()),
        galleries.get((slot_id, int(active_track_id)), ()),
        top_k=reconciler.top_k,
    )
    return score is not None and score < reconciler.match_threshold, score


def _appearance_sequence_index(
    timestamp_ms: float,
    sequence_size: int,
    *,
    start_ms: float,
    end_ms: float,
) -> int:
    """Map one camera-local visible interval onto an external appearance clip.

    External re-ID camera sequences are independent local timelines. They do
    not encode a synchronized cross-camera phase. The legacy transfer harness
    used one global actor lifetime for both cameras; new transfer plans can use
    this helper with a per-camera visibility interval instead.
    """

    if sequence_size <= 0:
        raise ValueError("appearance sequence must contain at least one embedding")
    if sequence_size == 1 or end_ms <= start_ms + 1e-9:
        return 0
    phase = max(0.0, min(1.0, (float(timestamp_ms) - start_ms) / (end_ms - start_ms)))
    return min(sequence_size - 1, int(round(phase * (sequence_size - 1))))


def _camera_local_visibility_windows(
    detection_stream: Mapping[str, Any],
    *,
    roles: Sequence[Role],
) -> dict[tuple[str, Role], tuple[float, float]]:
    """Return first/last surviving detector time for each actor and camera.

    This is simulator-side appearance injection metadata only. Candidate logic
    never sees these actor IDs or future visibility windows.
    """

    fps = float(detection_stream["fps"])
    frame_period_ms = 1000.0 / fps
    windows: dict[tuple[str, Role], tuple[float, float]] = {}
    for frame_index, frame_payload in enumerate(detection_stream["frames"]):
        timestamp_ms = frame_index * frame_period_ms
        for role in roles:
            for actor_id in frame_payload[role]["actors"]:
                if actor_id is None:
                    continue
                key = (str(actor_id), role)
                existing = windows.get(key)
                if existing is None:
                    windows[key] = (timestamp_ms, timestamp_ms)
                else:
                    windows[key] = (existing[0], timestamp_ms)
    return windows


def run_crowded_world(
    world: CrowdedWorld,
    *,
    cameras: dict[Role, Camera],
    zones: dict[Role, HandoffZone],
    doorway_lines: dict[Role, tuple[float, float, float, float]] | None,
    policy: PassagePolicy,
    tracker_args: SimpleNamespace,
    detection_stream: dict[str, Any],
    disappearance_after_ms: float | None = None,
    use_oracle_tracker: bool = False,
    use_oracle_identity: bool = False,
    oracle_identity_actor_ids: set[str] | None = None,
    oracle_identity_roles: set[Role] | None = None,
    raw_track_reuse_after_ms: float | None = None,
    use_oracle_local_identity: bool = False,
    use_detection_appearance_tracker: bool = False,
    support_untracked_detections: bool = False,
    synthetic_appearance_bank: dict[str, dict[Role, np.ndarray]] | None = None,
    appearance_sequence_timing: str = "global_actor",
    appearance_match_threshold: float = 0.62,
    appearance_continuation_threshold: float = 0.50,
    appearance_minimum_margin: float = 0.04,
    appearance_stitch_window_ms: float = 900.0,
    appearance_raw_trust_gap_ms: float = 80.0,
    appearance_gallery_size: int = 5,
    appearance_gallery_top_k: int = 0,
    appearance_gallery_novelty_similarity: float = 0.9995,
    cross_camera_appearance_match_threshold: float | None = None,
    cross_camera_appearance_minimum_margin: float = 0.04,
    cross_camera_appearance_window_ms: float = 2500.0,
    passage_appearance_match_threshold: float | None = None,
    passage_appearance_top_k: int = 5,
    passage_appearance_weight: float = 1.0,
    passage_appearance_gallery_size: int = 5,
    passage_appearance_novelty_similarity: float = 0.9995,
    passage_decision_delay_ms: float = 0.0,
    passage_settle_all_evidence: bool = False,
    passage_source_departure_probation: bool = False,
    passage_reject_active_source: bool = False,
    passage_batch_arrivals: bool = False,
    passage_defer_better_active_arrival: bool = False,
    passage_reject_source_return_after_arrival: bool = False,
    passage_latch_identity_rejection: bool = False,
    passage_retry_pending_pair_on_gallery_growth: bool = False,
    passage_ignore_same_lineage_active_arrival: bool = False,
    passage_ignore_preexisting_active_arrival_for_entry: bool = False,
    passage_reject_preexisting_arrival_lineage: bool = False,
    passage_minimum_entry_transition_ms: float = 0.0,
    passage_maximum_entry_transition_ms: float | None = None,
    passage_minimum_exit_transition_ms: float = 0.0,
    passage_entry_lineage_source_dedup_ms: float = 0.0,
    passage_exit_lineage_source_dedup_ms: float = 0.0,
    passage_entry_lineage_source_dedup_similarity_threshold: float | None = None,
    passage_exit_lineage_source_dedup_similarity_threshold: float | None = None,
    passage_entry_lineage_pair_dedup_ms: float = 0.0,
    passage_entry_lineage_source_repeat_ms: float = 0.0,
    passage_entry_lineage_source_similarity_threshold: float | None = None,
    passage_exit_lineage_pair_dedup_ms: float = 0.0,
    passage_exit_lineage_overlap_dedup_source_similarity_threshold: float | None = None,
    passage_physical_entry_gate_model: dict[str, Any] | None = None,
    passage_physical_entry_gate_threshold: float | None = None,
    passage_physical_entry_gate_appearance_threshold: float | None = None,
    passage_physical_entry_gate_appearance_override_threshold: float | None = None,
    passage_physical_exit_gate_model: dict[str, Any] | None = None,
    passage_physical_exit_gate_threshold: float | None = None,
    passage_physical_occurrence_only: bool = False,
    passage_physical_arrival_raw_lineage: bool = False,
    passage_physical_arrival_record_discontinuity: bool = False,
    passage_physical_relabel_local_competition: bool = False,
    passage_suppress_recent_local_turnover: bool = False,
    passage_turnover_requires_resurrection: bool = False,
    raw_source_transition_detector: Any | None = None,
    raw_shadow_emit_approach: bool = True,
    raw_shadow_emit_emergence: bool = False,
    raw_shadow_emergence_use_stable_id: bool = False,
    raw_timing_require_same_lineage_turnover_at_release: bool = False,
    raw_timing_drop_if_stable_same_endpoint: bool = False,
    raw_source_require_single_active_lifetime: bool = False,
    raw_source_isolation_history_ms: float = 0.0,
    raw_source_proxy_stable_fragments: bool = False,
    raw_source_proxy_first_fragment_only: bool = False,
    raw_source_proxy_last_fragment_only: bool = False,
    raw_source_fragment_history_ms: float = 0.0,
    raw_source_suppress_stable_while_active: bool = True,
    raw_source_suppress_stable_while_active_even_if_contested: bool = False,
    raw_source_suppress_stable_only_while_same_fragment_active: bool = False,
    raw_source_release_stable_on_dissimilar_turnover: bool = False,
    stabilize_local_appearance: bool = True,
    appearance_occlusion_mix_strength: float = 0.0,
    appearance_crowd_overlap_drop_threshold: float | None = None,
    transition_detector: Any | None = None,
    capture_pair_diagnostics: bool = False,
) -> dict[str, Any]:
    fps = float(detection_stream["fps"])
    trackers = (
        {}
        if use_oracle_tracker or use_detection_appearance_tracker
        else {role: SFSORTTracker(args=tracker_args, frame_rate=round(fps)) for role in cameras}
    )
    oracle_track_ids = {
        actor.actor_id: index for index, actor in enumerate(world.actors, start=1)
    }
    transition = (
        transition_detector
        if transition_detector is not None
        else (
            HandoffTransitionDetector(zones)
            if disappearance_after_ms is None
            else _DelayedDisappearanceTransitionDetector(
                zones,
                disappearance_after_ms=disappearance_after_ms,
            )
        )
    )
    raw_source_transition = raw_source_transition_detector
    if passage_appearance_gallery_size <= 0:
        raise ValueError("passage_appearance_gallery_size must be positive")
    appearance_galleries: dict[tuple[str, int], list[np.ndarray]] = defaultdict(list)
    stable_relabel_predecessors: dict[tuple[str, int], int] = {}
    observation_payloads: list[dict[str, Any]] = []
    # Appearance traces stay in memory rather than in the serialized
    # observation stream so existing frozen stream digests and result sizes
    # stay unchanged. Pair diagnostics use them to ask a causal question after
    # an endpoint retires. The research-only source-departure probation uses
    # the same production-observable signal to decide whether the source really
    # stayed gone during the already-existing decision hold.
    appearance_at_timestamp: dict[tuple[str, int, float], np.ndarray] = {}
    appearance_gallery_at_timestamp: dict[
        tuple[str, int, float], tuple[np.ndarray, ...]
    ] = {}
    if passage_appearance_match_threshold is not None and synthetic_appearance_bank is None:
        raise ValueError("passage appearance matching requires synthetic_appearance_bank")
    reconciler: PassageReconciler
    if passage_physical_occurrence_only:
        if passage_physical_entry_gate_model is None or passage_physical_exit_gate_model is None:
            raise ValueError("physical occurrence mode requires both frozen physical gate models")
        reconciler = _PhysicalOccurrencePassageReconciler(
            policy,
            galleries=appearance_galleries,
            match_threshold=float(passage_appearance_match_threshold or 0.0),
            top_k=passage_appearance_top_k,
            appearance_weight=0.0,
            reject_active_source=passage_reject_active_source,
            defer_better_active_arrival=False,
            ignore_same_lineage_active_arrival=passage_ignore_same_lineage_active_arrival,
            ignore_preexisting_active_arrival_for_entry=(
                passage_ignore_preexisting_active_arrival_for_entry
            ),
            reject_preexisting_arrival_lineage=passage_reject_preexisting_arrival_lineage,
            minimum_entry_transition_ms=passage_minimum_entry_transition_ms,
            maximum_entry_transition_ms=passage_maximum_entry_transition_ms,
            minimum_exit_transition_ms=passage_minimum_exit_transition_ms,
            # Deliberately disable every lineage dedup path in this structural
            # screen. Any safety gain must come from the frozen physical gates,
            # not post-hoc duplicate suppression.
            entry_lineage_source_dedup_ms=0.0,
            exit_lineage_source_dedup_ms=0.0,
            entry_lineage_pair_dedup_ms=0.0,
            entry_lineage_source_repeat_ms=0.0,
            exit_lineage_pair_dedup_ms=0.0,
            exit_lineage_overlap_dedup_source_similarity_threshold=None,
            capture_pair_diagnostics=capture_pair_diagnostics,
            physical_entry_gate_model=passage_physical_entry_gate_model,
            physical_entry_gate_threshold=passage_physical_entry_gate_threshold,
            physical_entry_gate_appearance_threshold=None,
            physical_entry_gate_appearance_override_threshold=None,
            physical_exit_gate_model=passage_physical_exit_gate_model,
            physical_exit_gate_threshold=passage_physical_exit_gate_threshold,
            observation_payloads=observation_payloads,
            reject_source_return_after_arrival=passage_reject_source_return_after_arrival,
            relabel_predecessors=stable_relabel_predecessors,
            local_continuation_competition=passage_physical_relabel_local_competition,
        )
    elif passage_appearance_match_threshold is None:
        reconciler = PassageReconciler(policy)
    else:
        reconciler_class = (
            _FailClosedAppearancePassageReconciler
            if (
                passage_reject_source_return_after_arrival
                or passage_latch_identity_rejection
                or passage_retry_pending_pair_on_gallery_growth
            )
            else _AppearancePassageReconciler
        )
        reconciler = reconciler_class(
            policy,
            galleries=appearance_galleries,
            match_threshold=passage_appearance_match_threshold,
            top_k=passage_appearance_top_k,
            appearance_weight=passage_appearance_weight,
            reject_active_source=passage_reject_active_source,
            defer_better_active_arrival=passage_defer_better_active_arrival,
            ignore_same_lineage_active_arrival=passage_ignore_same_lineage_active_arrival,
            ignore_preexisting_active_arrival_for_entry=(
                passage_ignore_preexisting_active_arrival_for_entry
            ),
            reject_preexisting_arrival_lineage=passage_reject_preexisting_arrival_lineage,
            minimum_entry_transition_ms=passage_minimum_entry_transition_ms,
            maximum_entry_transition_ms=passage_maximum_entry_transition_ms,
            minimum_exit_transition_ms=passage_minimum_exit_transition_ms,
            entry_lineage_source_dedup_ms=passage_entry_lineage_source_dedup_ms,
            exit_lineage_source_dedup_ms=passage_exit_lineage_source_dedup_ms,
            entry_lineage_source_dedup_similarity_threshold=(
                passage_entry_lineage_source_dedup_similarity_threshold
            ),
            exit_lineage_source_dedup_similarity_threshold=(
                passage_exit_lineage_source_dedup_similarity_threshold
            ),
            entry_lineage_pair_dedup_ms=passage_entry_lineage_pair_dedup_ms,
            entry_lineage_source_repeat_ms=passage_entry_lineage_source_repeat_ms,
            entry_lineage_source_similarity_threshold=(
                passage_entry_lineage_source_similarity_threshold
            ),
            exit_lineage_pair_dedup_ms=passage_exit_lineage_pair_dedup_ms,
            exit_lineage_overlap_dedup_source_similarity_threshold=(
                passage_exit_lineage_overlap_dedup_source_similarity_threshold
            ),
            capture_pair_diagnostics=capture_pair_diagnostics,
            physical_entry_gate_model=passage_physical_entry_gate_model,
            physical_entry_gate_threshold=passage_physical_entry_gate_threshold,
            physical_entry_gate_appearance_threshold=passage_physical_entry_gate_appearance_threshold,
            physical_entry_gate_appearance_override_threshold=(
                passage_physical_entry_gate_appearance_override_threshold
            ),
            physical_exit_gate_model=passage_physical_exit_gate_model,
            physical_exit_gate_threshold=passage_physical_exit_gate_threshold,
            observation_payloads=observation_payloads,
            **(
                {
                    "reject_source_return_after_arrival": (
                        passage_reject_source_return_after_arrival
                    ),
                    "latch_identity_rejection": passage_latch_identity_rejection,
                    "retry_pending_pair_on_gallery_growth": (
                        passage_retry_pending_pair_on_gallery_growth
                    ),
                }
                if reconciler_class is _FailClosedAppearancePassageReconciler
                else {}
            ),
        )
    previous_actor: dict[str, dict[int, str]] = {role: {} for role in cameras}
    previous_raw_actor: dict[str, dict[int, str]] = {role: {} for role in cameras}
    raw_track_last_seen_ms: dict[str, dict[int, float]] = {role: {} for role in cameras}
    raw_track_generation: dict[str, dict[int, int]] = {role: {} for role in cameras}
    next_generated_track_id: dict[str, int] = {role: 1_000_000 for role in cameras}
    actor_by_id = {actor.actor_id: actor for actor in world.actors}
    if appearance_sequence_timing not in {"global_actor", "camera_local_visibility"}:
        raise ValueError(
            "appearance_sequence_timing must be 'global_actor' or 'camera_local_visibility'"
        )
    appearance_visibility_windows = (
        _camera_local_visibility_windows(detection_stream, roles=tuple(cameras))
        if appearance_sequence_timing == "camera_local_visibility"
        else {}
    )
    appearance_occlusion_mix_strength = float(appearance_occlusion_mix_strength)
    if not 0.0 <= appearance_occlusion_mix_strength <= 1.0:
        raise ValueError("appearance_occlusion_mix_strength must be between 0 and 1")
    if appearance_occlusion_mix_strength > 0.0 and synthetic_appearance_bank is None:
        raise ValueError("appearance occlusion mixing requires synthetic_appearance_bank")
    if use_detection_appearance_tracker and synthetic_appearance_bank is None:
        raise ValueError("detection appearance tracking requires synthetic_appearance_bank")
    if use_detection_appearance_tracker and appearance_occlusion_mix_strength > 0.0:
        raise ValueError(
            "detection appearance tracking does not yet model alternate contaminated detector crops"
        )
    if support_untracked_detections and synthetic_appearance_bank is None:
        raise ValueError("untracked detection support requires synthetic_appearance_bank")
    if support_untracked_detections and use_detection_appearance_tracker:
        raise ValueError("untracked detection support requires production SFSORT as the primary tracker")
    if appearance_crowd_overlap_drop_threshold is not None:
        appearance_crowd_overlap_drop_threshold = float(
            appearance_crowd_overlap_drop_threshold
        )
        if not 0.0 <= appearance_crowd_overlap_drop_threshold <= 1.0:
            raise ValueError(
                "appearance_crowd_overlap_drop_threshold must be between 0 and 1"
            )
        if synthetic_appearance_bank is None:
            raise ValueError("appearance overlap gating requires synthetic_appearance_bank")

    def appearance_sample(actor_id: str, role: Role, timestamp_ms: float) -> np.ndarray:
        if synthetic_appearance_bank is None:
            raise RuntimeError("appearance_sample requires synthetic_appearance_bank")
        sequence = np.asarray(synthetic_appearance_bank[actor_id][role], dtype=np.float32)
        actor = actor_by_id[actor_id]
        if appearance_sequence_timing == "camera_local_visibility":
            start_ms, end_ms = appearance_visibility_windows.get(
                (actor_id, role),
                (float(actor.start_ms), float(actor.end_ms)),
            )
        else:
            start_ms, end_ms = float(actor.start_ms), float(actor.end_ms)
        sample_index = _appearance_sequence_index(
            timestamp_ms,
            len(sequence),
            start_ms=start_ms,
            end_ms=end_ms,
        )
        return np.asarray(sequence[sample_index], dtype=np.float32)

    def mix_occluded_appearance(
        embedding: np.ndarray,
        *,
        role: Role,
        timestamp_ms: float,
        overlap: Mapping[str, Any] | None,
    ) -> tuple[np.ndarray, float, str | None]:
        if appearance_occlusion_mix_strength <= 0.0 or not overlap:
            return embedding, 0.0, None
        occluder_actor_id = overlap.get("occluder_actor_id")
        fraction = max(0.0, min(1.0, float(overlap.get("fraction", 0.0))))
        if not occluder_actor_id or fraction <= 0.0:
            return embedding, 0.0, None
        occluder_actor_id = str(occluder_actor_id)
        if occluder_actor_id not in actor_by_id:
            return embedding, 0.0, None
        weight = min(1.0, appearance_occlusion_mix_strength * fraction)
        primary = _AppearanceTrackletStabilizer._normalized(embedding)
        occluder = _AppearanceTrackletStabilizer._normalized(
            appearance_sample(occluder_actor_id, role, timestamp_ms)
        )
        mixed = _AppearanceTrackletStabilizer._normalized(
            (1.0 - weight) * primary + weight * occluder
        )
        return np.asarray(mixed, dtype=np.float32), weight, occluder_actor_id
    detection_appearance_trackers = (
        None
        if not use_detection_appearance_tracker
        else {
            role: _AppearanceTrackletStabilizer(
                match_threshold=appearance_match_threshold,
                continuation_threshold=appearance_continuation_threshold,
                minimum_margin=appearance_minimum_margin,
                stitch_window_ms=appearance_stitch_window_ms,
                # Every detector observation receives a one-frame raw ID below,
                # so raw-ID continuity can never win the association. This
                # deliberately screens appearance-first doorway episodes using
                # the already-qualified local appearance thresholds.
                raw_trust_gap_ms=0.0,
                id_base=3_000_000 + index * 100_000,
                gallery_size=appearance_gallery_size,
                gallery_top_k=appearance_gallery_top_k,
                gallery_novelty_similarity=appearance_gallery_novelty_similarity,
            )
            for index, role in enumerate(cameras)
        }
    )
    appearance_stabilizers = (
        None
        if (
            synthetic_appearance_bank is None
            or not stabilize_local_appearance
            or use_detection_appearance_tracker
        )
        else {
            role: _AppearanceTrackletStabilizer(
                match_threshold=appearance_match_threshold,
                continuation_threshold=appearance_continuation_threshold,
                minimum_margin=appearance_minimum_margin,
                stitch_window_ms=appearance_stitch_window_ms,
                raw_trust_gap_ms=appearance_raw_trust_gap_ms,
                id_base=2_000_000 + index * 100_000,
                gallery_size=appearance_gallery_size,
                gallery_top_k=appearance_gallery_top_k,
                gallery_novelty_similarity=appearance_gallery_novelty_similarity,
            )
            for index, role in enumerate(cameras)
        }
    )
    cross_camera_appearance = (
        None
        if synthetic_appearance_bank is None
        or cross_camera_appearance_match_threshold is None
        else _CrossCameraAppearanceResolver(
            match_threshold=cross_camera_appearance_match_threshold,
            minimum_margin=cross_camera_appearance_minimum_margin,
            window_ms=cross_camera_appearance_window_ms,
        )
    )
    track_actor_history: dict[tuple[str, int], set[str]] = defaultdict(set)
    actor_at_timestamp: dict[tuple[str, int, float], str] = {}
    actor_track_observations: dict[tuple[str, str], list[tuple[float, int]]] = defaultdict(list)
    association_at_timestamp: dict[tuple[str, int, float], dict[str, Any]] = {}
    track_generation_at_timestamp: dict[tuple[str, int, float], int] = {}
    track_generation: dict[tuple[str, int], int] = {}
    track_last_seen_ms: dict[tuple[str, int], float] = {}
    last_raw_by_stable: dict[tuple[str, int], int] = {}
    support_observations: list[dict[str, Any]] = []
    confirmation_context: dict[str, dict[str, Any]] = {}
    all_evidence = []
    stable_evidence_history: list[MotionEvidence] = []
    stable_raw_at_timestamp: dict[tuple[str, int, float], int] = {}
    raw_stable_at_timestamp: dict[tuple[str, int, float], int] = {}
    raw_last_stable_id: dict[tuple[str, int], int] = {}
    raw_stable_ids_seen: dict[tuple[str, int], set[int]] = defaultdict(set)
    raw_worst_reciprocal_high_cost: dict[tuple[str, int], float] = {}
    stable_relabel_record_discontinuity: dict[tuple[str, int], bool] = {}
    stable_relabel_discontinuity_diagnostics: list[dict[str, Any]] = []
    raw_source_contested: set[tuple[str, int]] = set()
    raw_source_history_contested: set[tuple[str, int]] = set()
    raw_last_seen_by_slot_id: dict[tuple[str, int], float] = {}
    raw_stable_history: dict[tuple[str, int], list[tuple[float, int]]] = defaultdict(list)
    raw_timed_emergence_keys: set[tuple[str, int, float]] = set()
    raw_timed_emergence_objects: dict[int, MotionEvidence] = {}
    mixed_appearance_count = 0
    mixed_appearance_weight_sum = 0.0
    mixed_appearance_max_weight = 0.0
    mixed_appearance_pairs: Counter[str] = Counter()
    dropped_crowded_appearance_count = 0
    reused_binding_without_embedding_count = 0
    if passage_decision_delay_ms < 0:
        raise ValueError("passage_decision_delay_ms must be non-negative")
    if raw_source_proxy_first_fragment_only and raw_source_proxy_last_fragment_only:
        raise ValueError("raw source proxy cannot select both first and last stable fragment")
    if raw_source_release_stable_on_dissimilar_turnover and not isinstance(
        reconciler, _AppearancePassageReconciler
    ):
        raise ValueError(
            "appearance-dissimilar raw turnover release requires passage appearance matching"
        )
    delayed_emergence_evidence: list[tuple[float, MotionEvidence]] = []
    delayed_approach_evidence: list[
        tuple[float, MotionEvidence, tuple[np.ndarray, ...]]
    ] = []
    suppressed_source_reappearances: list[dict[str, Any]] = []
    suppressed_local_turnover: list[dict[str, Any]] = []
    suppressed_stable_source_fragments: list[dict[str, Any]] = []
    suppressed_stable_arrivals: list[dict[str, Any]] = []
    released_stable_source_turnovers: list[dict[str, Any]] = []
    structural_arrival_modes = sum(
        bool(value)
        for value in (
            passage_physical_arrival_raw_lineage,
            passage_physical_arrival_record_discontinuity,
            passage_physical_relabel_local_competition,
        )
    )
    if structural_arrival_modes > 1:
        raise ValueError(
            "raw-lineage ownership, record-discontinuity suppression, and local relabel "
            "competition are mutually exclusive"
        )
    if (
        passage_physical_arrival_record_discontinuity
        or passage_physical_relabel_local_competition
    ) and not passage_physical_occurrence_only:
        raise ValueError("structural relabel handling requires physical occurrence mode")
    if passage_physical_arrival_raw_lineage:
        if not passage_physical_occurrence_only:
            raise ValueError(
                "raw-lineage physical arrival ownership requires physical occurrence mode"
            )
        if raw_source_transition is None:
            raise ValueError(
                "raw-lineage physical arrival ownership requires a raw transition detector"
            )
        if not raw_shadow_emit_emergence or not raw_shadow_emergence_use_stable_id:
            raise ValueError(
                "raw-lineage physical arrival ownership requires remapped raw emergence"
            )
    release_emergence_evidence = (
        _release_delayed_all_evidence
        if passage_settle_all_evidence
        else (
            _release_batched_emergence_evidence
            if passage_batch_arrivals
            else _release_delayed_emergence_evidence
        )
    )

    def suppress_recent_local_turnover(
        ready: Sequence[MotionEvidence],
    ) -> list[MotionEvidence]:
        if not passage_suppress_recent_local_turnover:
            return list(ready)
        if not isinstance(reconciler, _AppearancePassageReconciler):
            return list(ready)
        filtered: list[MotionEvidence] = []
        for item in ready:
            if item.state != "emerge_handoff":
                filtered.append(item)
                continue
            generation = track_generation_at_timestamp.get(
                (item.slot_id, item.track_id, round(float(item.timestamp_ms), 3)),
                track_generation.get((item.slot_id, item.track_id), 0),
            )
            if passage_turnover_requires_resurrection and generation <= 0:
                filtered.append(item)
                continue
            best_match: tuple[float, MotionEvidence] | None = None
            for prior in stable_evidence_history:
                if prior.state != "approach_handoff":
                    continue
                if prior.slot_id != item.slot_id or prior.track_id == item.track_id:
                    continue
                gap_ms = float(item.timestamp_ms) - float(prior.timestamp_ms)
                if gap_ms < 0 or gap_ms > float(transition.missing_after_ms) + 1e-9:
                    continue
                score = reconciler._score(
                    appearance_galleries.get((prior.slot_id, prior.track_id), ()),
                    appearance_galleries.get((item.slot_id, item.track_id), ()),
                    top_k=reconciler.top_k,
                )
                if score is None or score < reconciler.match_threshold:
                    continue
                if best_match is None or score > best_match[0]:
                    best_match = (score, prior)
            if best_match is None:
                filtered.append(item)
                continue
            score, prior = best_match
            suppressed_local_turnover.append(
                {
                    "slot_id": item.slot_id,
                    "emerge_track_id": item.track_id,
                    "emerge_timestamp_ms": item.timestamp_ms,
                    "prior_track_id": prior.track_id,
                    "prior_timestamp_ms": prior.timestamp_ms,
                    "gap_ms": float(item.timestamp_ms) - float(prior.timestamp_ms),
                    "appearance_score": score,
                    "emerge_track_generation": generation,
                }
            )
        return filtered

    def release_source_departure_probation(
        evidences: Sequence[MotionEvidence],
        *,
        now_ms: float,
    ) -> list[MotionEvidence]:
        """Hold source retirement briefly and cancel it if the source comes back.

        This is deliberately a research-only causal ablation. It introduces no
        new numeric threshold: the hold reuses ``passage_decision_delay_ms``,
        the reappearance score reuses the existing passage PersonViT threshold,
        and the earliest eligible future crop is bounded by the endpoint
        detector's existing disappearance grace.
        """

        if not passage_source_departure_probation:
            return list(evidences)
        if not isinstance(reconciler, _AppearancePassageReconciler):
            raise RuntimeError("source-departure probation requires passage appearance matching")
        if passage_decision_delay_ms < float(transition.missing_after_ms) - 1e-9:
            raise RuntimeError(
                "source-departure probation requires decision hold >= disappearance grace"
            )

        ready: list[MotionEvidence] = []
        for item in evidences:
            if item.state != "approach_handoff":
                ready.append(item)
                continue
            gallery = tuple(
                np.ascontiguousarray(value.copy())
                for value in appearance_galleries.get((item.slot_id, int(item.track_id)), ())
            )
            delayed_approach_evidence.append(
                (
                    float(item.timestamp_ms) + float(passage_decision_delay_ms),
                    item,
                    gallery,
                )
            )

        delayed_approach_evidence.sort(key=lambda entry: entry[0])
        retained: list[tuple[float, MotionEvidence, tuple[np.ndarray, ...]]] = []
        for release_ms, item, source_gallery in delayed_approach_evidence:
            if release_ms > float(now_ms) + 1e-9:
                retained.append((release_ms, item, source_gallery))
                continue
            best: tuple[float, float, int] | None = None
            if source_gallery:
                eligible_start_ms = (
                    float(item.timestamp_ms) + float(transition.missing_after_ms)
                )
                for (
                    candidate_slot,
                    candidate_track_id,
                    candidate_timestamp_ms,
                ), candidate_embedding in appearance_at_timestamp.items():
                    if candidate_slot != item.slot_id:
                        continue
                    candidate_timestamp_ms = float(candidate_timestamp_ms)
                    if candidate_timestamp_ms < eligible_start_ms - 1e-9:
                        continue
                    if candidate_timestamp_ms > release_ms + 1e-9:
                        continue
                    score = reconciler._score(
                        source_gallery,
                        (candidate_embedding,),
                        top_k=reconciler.top_k,
                    )
                    if score is None or score < reconciler.match_threshold:
                        continue
                    candidate = (
                        float(score),
                        candidate_timestamp_ms,
                        int(candidate_track_id),
                    )
                    if best is None or candidate > best:
                        best = candidate
            if best is None:
                ready.append(item)
                continue
            score, candidate_timestamp_ms, candidate_track_id = best
            suppressed_source_reappearances.append(
                {
                    "slot_id": item.slot_id,
                    "source_track_id": int(item.track_id),
                    "source_timestamp_ms": float(item.timestamp_ms),
                    "reappearance_track_id": candidate_track_id,
                    "reappearance_timestamp_ms": candidate_timestamp_ms,
                    "after_ms": candidate_timestamp_ms - float(item.timestamp_ms),
                    "appearance_score": score,
                    "release_ms": release_ms,
                }
            )
        delayed_approach_evidence[:] = retained
        ready.sort(key=lambda item: item.timestamp_ms)
        return ready

    frame_period_ms = 1000.0 / fps
    last_timestamp = 0.0
    for frame_index, frame_payload in enumerate(detection_stream["frames"]):
        timestamp_ms = frame_index * frame_period_ms
        last_timestamp = timestamp_ms
        observations: list[TrackObservation] = []
        raw_source_observations: list[TrackObservation] = []
        raw_source_active_keys: set[tuple[str, int]] = set()
        raw_source_active_stable_ids: dict[tuple[str, int], int] = {}
        raw_active_count_by_slot: dict[str, int] = {}
        for role, camera in cameras.items():
            detections = np.asarray(frame_payload[role]["rows"], dtype=np.float32)
            detection_actors = list(frame_payload[role]["actors"])
            detection_appearance_overlap = list(
                frame_payload[role].get(
                    "appearance_overlap",
                    ({"occluder_actor_id": None, "fraction": 0.0} for _ in detection_actors),
                )
            )
            detection_crowd_overlap = list(
                frame_payload[role].get(
                    "crowd_overlap_fraction",
                    (0.0 for _ in detection_actors),
                )
            )
            if use_oracle_tracker:
                tracked = np.empty((len(detections), 8), dtype=np.float32)
                if len(detections):
                    tracked[:, :4] = detections[:, :4]
                    tracked[:, 4] = [oracle_track_ids[actor_id] for actor_id in detection_actors]
                    tracked[:, 5:7] = detections[:, 4:6]
                    tracked[:, 7] = np.arange(len(detections), dtype=np.float32)
                tracker_state_by_id: dict[int, Any] = {}
                assignments = {
                    oracle_track_ids[actor_id]: actor_id for actor_id in detection_actors
                }
            elif use_detection_appearance_tracker:
                if detection_appearance_trackers is None:
                    raise RuntimeError("detection appearance trackers were not initialized")
                tracked = np.empty((len(detections), 8), dtype=np.float32)
                tracker_state_by_id = {}
                assignments = {}
                occupied_detection_identities: set[int] = set()
                for detection_index, actor_id in enumerate(detection_actors):
                    embedding = appearance_sample(actor_id, role, timestamp_ms)
                    # Unique one-frame IDs ensure the existing stabilizer cannot
                    # inherit identity from detector ordering. Association must
                    # come from its appearance gallery and exclusivity logic.
                    ephemeral_raw_id = frame_index * 10_000 + detection_index
                    episode_id = detection_appearance_trackers[role].assign(
                        raw_track_id=ephemeral_raw_id,
                        embedding=embedding,
                        timestamp_ms=timestamp_ms,
                        occupied=occupied_detection_identities,
                    )
                    occupied_detection_identities.add(episode_id)
                    tracked[detection_index, :4] = detections[detection_index, :4]
                    tracked[detection_index, 4] = episode_id
                    tracked[detection_index, 5:7] = detections[detection_index, 4:6]
                    tracked[detection_index, 7] = detection_index
                    assignments[episode_id] = actor_id
            else:
                tracked = trackers[role].update(detections)
                tracker_state_by_id = {
                    int(state.track_id): state for state in trackers[role].tracked_stracks
                }
                assignments = _assign_track_actors(
                    tracked,
                    detections,
                    detection_actors,
                    previous_raw_actor[role],
                )
            raw_active_count_by_slot[camera.slot_id] = int(len(tracked))
            current_raw_ids = {int(row[4]) for row in tracked}
            if raw_source_isolation_history_ms > 0.0:
                for raw_track_id in current_raw_ids:
                    current_key = (camera.slot_id, raw_track_id)
                    prefixed_current = (
                        camera.slot_id,
                        (8_000_000 if role == "inside" else 9_000_000) + raw_track_id,
                    )
                    for (prior_slot, prior_raw_id), prior_seen_ms in list(
                        raw_last_seen_by_slot_id.items()
                    ):
                        if prior_slot != camera.slot_id or prior_raw_id == raw_track_id:
                            continue
                        if timestamp_ms - prior_seen_ms > raw_source_isolation_history_ms:
                            continue
                        raw_source_history_contested.add(prefixed_current)
                        raw_source_history_contested.add(
                            (
                                camera.slot_id,
                                (8_000_000 if role == "inside" else 9_000_000)
                                + prior_raw_id,
                            )
                        )
                    raw_last_seen_by_slot_id[current_key] = timestamp_ms
            occupied_appearance_ids: set[int] = set()
            for row in tracked:
                raw_track_id = int(row[4])
                actor_id = assignments.get(raw_track_id)
                if actor_id is not None:
                    previous_raw_actor[role][raw_track_id] = actor_id
                detection_index = int(row[7]) if len(row) > 7 else -1
                observed_actor_id = (
                    detection_actors[detection_index]
                    if 0 <= detection_index < len(detection_actors)
                    else None
                )
                track_id = raw_track_id
                appearance_embedding: np.ndarray | None = None
                crowd_overlap_fraction = (
                    float(detection_crowd_overlap[detection_index])
                    if 0 <= detection_index < len(detection_crowd_overlap)
                    else 0.0
                )
                drop_crowded_appearance = (
                    appearance_crowd_overlap_drop_threshold is not None
                    and crowd_overlap_fraction + 1e-12
                    >= appearance_crowd_overlap_drop_threshold
                )
                if (
                    appearance_stabilizers is not None
                    and observed_actor_id is not None
                    and not use_oracle_tracker
                ):
                    if drop_crowded_appearance:
                        dropped_crowded_appearance_count += 1
                        prior_identity = appearance_stabilizers[role].raw_binding.get(
                            raw_track_id
                        )
                        if prior_identity is None or prior_identity in occupied_appearance_ids:
                            continue
                        track_id = prior_identity
                        reused_binding_without_embedding_count += 1
                    else:
                        appearance_embedding = appearance_sample(
                            observed_actor_id, role, timestamp_ms
                        )
                        overlap = (
                            detection_appearance_overlap[detection_index]
                            if 0 <= detection_index < len(detection_appearance_overlap)
                            else None
                        )
                        appearance_embedding, mix_weight, occluder_actor_id = mix_occluded_appearance(
                            appearance_embedding,
                            role=role,
                            timestamp_ms=timestamp_ms,
                            overlap=overlap,
                        )
                        if mix_weight > 0.0:
                            mixed_appearance_count += 1
                            mixed_appearance_weight_sum += mix_weight
                            mixed_appearance_max_weight = max(
                                mixed_appearance_max_weight, mix_weight
                            )
                            mixed_appearance_pairs[
                                f"{observed_actor_id}<-{occluder_actor_id}"
                            ] += 1
                        track_id = appearance_stabilizers[role].assign(
                            raw_track_id=raw_track_id,
                            embedding=appearance_embedding,
                            timestamp_ms=timestamp_ms,
                            occupied=occupied_appearance_ids,
                        )
                    occupied_appearance_ids.add(track_id)
                elif synthetic_appearance_bank is not None and observed_actor_id is not None:
                    if drop_crowded_appearance:
                        dropped_crowded_appearance_count += 1
                    else:
                        appearance_embedding = appearance_sample(
                            observed_actor_id, role, timestamp_ms
                        )
                        overlap = (
                            detection_appearance_overlap[detection_index]
                            if 0 <= detection_index < len(detection_appearance_overlap)
                            else None
                        )
                        appearance_embedding, mix_weight, occluder_actor_id = mix_occluded_appearance(
                            appearance_embedding,
                            role=role,
                            timestamp_ms=timestamp_ms,
                            overlap=overlap,
                        )
                        if mix_weight > 0.0:
                            mixed_appearance_count += 1
                            mixed_appearance_weight_sum += mix_weight
                            mixed_appearance_max_weight = max(
                                mixed_appearance_max_weight, mix_weight
                            )
                            mixed_appearance_pairs[
                                f"{observed_actor_id}<-{occluder_actor_id}"
                            ] += 1
                elif use_oracle_local_identity and actor_id is not None and not use_oracle_tracker:
                    track_id = oracle_track_ids[actor_id]
                elif raw_track_reuse_after_ms is not None and not use_oracle_tracker:
                    last_seen_ms = raw_track_last_seen_ms[role].get(raw_track_id)
                    if raw_track_id not in raw_track_generation[role]:
                        raw_track_generation[role][raw_track_id] = raw_track_id
                    elif (
                        last_seen_ms is not None
                        and timestamp_ms - last_seen_ms > float(raw_track_reuse_after_ms)
                    ):
                        raw_track_generation[role][raw_track_id] = next_generated_track_id[role]
                        next_generated_track_id[role] += 1
                    track_id = raw_track_generation[role][raw_track_id]
                    raw_track_last_seen_ms[role][raw_track_id] = timestamp_ms
                tracker_state = tracker_state_by_id.get(raw_track_id)
                association_key = (camera.slot_id, track_id, round(timestamp_ms, 3))
                association_payload = {
                    "stage": (
                        None
                        if tracker_state is None
                        else getattr(tracker_state, "association_stage", None)
                    ),
                    "cost": (
                        None
                        if tracker_state is None
                        or getattr(tracker_state, "association_cost", None) is None
                        else float(tracker_state.association_cost)
                    ),
                    "margin": (
                        None
                        if tracker_state is None
                        or getattr(tracker_state, "association_margin", None) is None
                        else float(tracker_state.association_margin)
                    ),
                    "reciprocal": (
                        None
                        if tracker_state is None
                        or getattr(tracker_state, "association_reciprocal", None) is None
                        else bool(tracker_state.association_reciprocal)
                    ),
                }
                association_at_timestamp[association_key] = association_payload
                raw_lineage_key = (camera.slot_id, raw_track_id)
                seen_stable_ids = raw_stable_ids_seen[raw_lineage_key]
                if track_id not in seen_stable_ids:
                    prior_worst_cost = raw_worst_reciprocal_high_cost.get(raw_lineage_key)
                    current_cost = association_payload["cost"]
                    comparable = (
                        bool(seen_stable_ids)
                        and association_payload["stage"] == "high"
                        and association_payload["reciprocal"] is True
                        and current_cost is not None
                        and prior_worst_cost is not None
                    )
                    if comparable:
                        is_record = float(current_cost) > float(prior_worst_cost)
                        stable_relabel_record_discontinuity[(camera.slot_id, track_id)] = is_record
                        stable_relabel_discontinuity_diagnostics.append(
                            {
                                "slot_id": camera.slot_id,
                                "camera_role": role,
                                "raw_track_id": raw_track_id,
                                "stable_track_id": track_id,
                                "timestamp_ms": float(timestamp_ms),
                                "association_cost": float(current_cost),
                                "prior_worst_reciprocal_high_cost": float(prior_worst_cost),
                                "is_record_discontinuity": bool(is_record),
                            }
                        )
                    seen_stable_ids.add(track_id)
                if (
                    association_payload["stage"] == "high"
                    and association_payload["reciprocal"] is True
                    and association_payload["cost"] is not None
                ):
                    current_cost = float(association_payload["cost"])
                    prior_worst_cost = raw_worst_reciprocal_high_cost.get(raw_lineage_key)
                    if prior_worst_cost is None or current_cost > prior_worst_cost:
                        raw_worst_reciprocal_high_cost[raw_lineage_key] = current_cost
                if actor_id is not None:
                    previous_actor[role][track_id] = actor_id
                    track_actor_history[(camera.slot_id, track_id)].add(actor_id)
                    actor_at_timestamp[(camera.slot_id, track_id, round(timestamp_ms, 3))] = actor_id
                    actor_track_observations[(camera.slot_id, actor_id)].append(
                        (timestamp_ms, track_id)
                    )
                generation_key = (camera.slot_id, track_id)
                previous_seen_ms = track_last_seen_ms.get(generation_key)
                if generation_key not in track_generation:
                    track_generation[generation_key] = 0
                elif (
                    previous_seen_ms is not None
                    and timestamp_ms - previous_seen_ms > float(transition.missing_after_ms) + 1e-9
                ):
                    track_generation[generation_key] += 1
                track_last_seen_ms[generation_key] = timestamp_ms
                track_generation_at_timestamp[
                    (camera.slot_id, track_id, round(timestamp_ms, 3))
                ] = track_generation[generation_key]
                bbox = tuple(int(round(float(value))) for value in row[:4])
                line = None if doorway_lines is None else doorway_lines[role]
                actor_identity_selected = (
                    actor_id is not None
                    and (
                        oracle_identity_actor_ids is None
                        or actor_id in oracle_identity_actor_ids
                    )
                    and (
                        oracle_identity_roles is None
                        or role in oracle_identity_roles
                    )
                )
                expose_oracle_identity = use_oracle_identity and actor_identity_selected
                appearance_identity_label = (
                    None
                    if cross_camera_appearance is None or appearance_embedding is None
                    else cross_camera_appearance.assign(
                        role=role,
                        local_identity=track_id,
                        embedding=appearance_embedding,
                        timestamp_ms=timestamp_ms,
                    )
                )
                if appearance_embedding is not None:
                    normalized = _AppearanceTrackletStabilizer._normalized(appearance_embedding)
                    gallery = appearance_galleries[(camera.slot_id, track_id)]
                    if (
                        not gallery
                        or float(np.dot(normalized, gallery[-1]))
                        < float(passage_appearance_novelty_similarity)
                    ):
                        gallery.append(np.ascontiguousarray(normalized))
                        if len(gallery) > passage_appearance_gallery_size:
                            del gallery[: len(gallery) - passage_appearance_gallery_size]
                    if capture_pair_diagnostics or passage_source_departure_probation:
                        diagnostic_key = (
                            camera.slot_id,
                            int(track_id),
                            round(float(timestamp_ms), 3),
                        )
                        appearance_at_timestamp[diagnostic_key] = np.ascontiguousarray(
                            normalized.copy()
                        )
                        appearance_gallery_at_timestamp[diagnostic_key] = tuple(
                            np.ascontiguousarray(item.copy()) for item in gallery
                        )
                    if raw_source_transition is not None:
                        raw_source_track_id = (
                            8_000_000 if role == "inside" else 9_000_000
                        ) + raw_track_id
                        raw_gallery = appearance_galleries[(camera.slot_id, raw_source_track_id)]
                        if (
                            not raw_gallery
                            or float(np.dot(normalized, raw_gallery[-1]))
                            < float(passage_appearance_novelty_similarity)
                        ):
                            raw_gallery.append(np.ascontiguousarray(normalized))
                            if len(raw_gallery) > passage_appearance_gallery_size:
                                del raw_gallery[: len(raw_gallery) - passage_appearance_gallery_size]
                identity_label = (
                    actor_id
                    if expose_oracle_identity
                    else appearance_identity_label
                )
                observations.append(
                    TrackObservation(
                        slot_id=camera.slot_id,
                        camera_role=role,
                        track_id=track_id,
                        timestamp_ms=timestamp_ms,
                        frame_index=frame_index,
                        bbox=bbox,
                        frame_size=(camera.width, camera.height),
                        doorway_position=doorway_position_from_image(
                            bbox,
                            (camera.width, camera.height),
                            line,
                        ),
                        identity_label=identity_label,
                        identity_confident=identity_label is not None,
                    )
                )
                stable_raw_at_timestamp[
                    (camera.slot_id, track_id, round(timestamp_ms, 3))
                ] = raw_track_id
                raw_key = (camera.slot_id, raw_track_id)
                previous_stable_id = raw_last_stable_id.get(raw_key)
                if previous_stable_id is not None and previous_stable_id != int(track_id):
                    stable_relabel_predecessors.setdefault(
                        (camera.slot_id, int(track_id)),
                        int(previous_stable_id),
                    )
                raw_last_stable_id[raw_key] = int(track_id)
                last_raw_by_stable[(camera.slot_id, track_id)] = raw_track_id
                if isinstance(reconciler, _AppearancePassageReconciler):
                    reconciler.track_lineages[(camera.slot_id, track_id)] = raw_track_id
                    lineage_key = (camera.slot_id, raw_track_id)
                    previous_first_seen = reconciler.lineage_first_seen_ms.get(lineage_key)
                    if previous_first_seen is None or timestamp_ms < previous_first_seen:
                        reconciler.lineage_first_seen_ms[lineage_key] = timestamp_ms
                raw_stable_at_timestamp[
                    (camera.slot_id, raw_track_id, round(timestamp_ms, 3))
                ] = track_id
                if raw_source_transition is not None:
                    raw_source_track_id = (
                        8_000_000 if role == "inside" else 9_000_000
                    ) + raw_track_id
                    raw_stable_history[(camera.slot_id, raw_source_track_id)].append(
                        (timestamp_ms, track_id)
                    )
                    raw_source_active_keys.add((camera.slot_id, raw_source_track_id))
                    raw_source_active_stable_ids[
                        (camera.slot_id, raw_source_track_id)
                    ] = track_id
                    if (
                        raw_source_require_single_active_lifetime
                        and raw_active_count_by_slot.get(camera.slot_id, 0) != 1
                    ):
                        raw_source_contested.add((camera.slot_id, raw_source_track_id))
                    raw_source_observations.append(
                        TrackObservation(
                            slot_id=camera.slot_id,
                            camera_role=role,
                            track_id=raw_source_track_id,
                            timestamp_ms=timestamp_ms,
                            frame_index=frame_index,
                            bbox=bbox,
                            frame_size=(camera.width, camera.height),
                            doorway_position=doorway_position_from_image(
                                bbox,
                                (camera.width, camera.height),
                                line,
                            ),
                            identity_label=None,
                            identity_confident=False,
                        )
                    )
                    if actor_id is not None:
                        previous_actor[role][raw_source_track_id] = actor_id
                        track_actor_history[(camera.slot_id, raw_source_track_id)].add(actor_id)
                        actor_at_timestamp[
                            (camera.slot_id, raw_source_track_id, round(timestamp_ms, 3))
                        ] = actor_id
                    association_at_timestamp[
                        (camera.slot_id, raw_source_track_id, round(timestamp_ms, 3))
                    ] = association_at_timestamp[
                        (camera.slot_id, track_id, round(timestamp_ms, 3))
                    ]
                observation_payloads.append(
                    {
                        "slot_id": camera.slot_id,
                        "camera_role": role,
                        "track_id": track_id,
                        "raw_track_id": raw_track_id,
                        "timestamp_ms": timestamp_ms,
                        "frame_index": frame_index,
                        "bbox": list(bbox),
                        "frame_size": [camera.width, camera.height],
                        "detection_confidence": float(row[5]),
                        "support_only": False,
                        "association": association_at_timestamp[
                            (camera.slot_id, track_id, round(timestamp_ms, 3))
                        ],
                        "appearance_embedding": (
                            None if appearance_embedding is None else normalized.tolist()
                        ),
                        "scorer_actor_id": actor_id,
                    }
                )
            if support_untracked_detections and appearance_stabilizers is not None:
                tracked_detection_indices = {
                    int(row[7])
                    for row in tracked
                    if len(row) > 7 and int(row[7]) >= 0
                }
                occupied_stable_ids = {int(observation.track_id) for observation in observations if observation.slot_id == camera.slot_id}
                minimum_prior = max(1, int(transition.minimum_observations) - 1)
                for detection_index, actor_id in enumerate(detection_actors):
                    if detection_index in tracked_detection_indices:
                        continue
                    row = detections[detection_index]
                    bbox = tuple(int(round(float(value))) for value in row[:4])
                    line = None if doorway_lines is None else doorway_lines[role]
                    candidate_observation = TrackObservation(
                        slot_id=camera.slot_id,
                        camera_role=role,
                        track_id=-1,
                        timestamp_ms=timestamp_ms,
                        frame_index=frame_index,
                        bbox=bbox,
                        frame_size=(camera.width, camera.height),
                        doorway_position=doorway_position_from_image(
                            bbox,
                            (camera.width, camera.height),
                            line,
                        ),
                        identity_label=None,
                        identity_confident=False,
                    )
                    if not zones[role].contains(candidate_observation):
                        continue
                    embedding = appearance_sample(actor_id, role, timestamp_ms)
                    normalized_support_embedding = _AppearanceTrackletStabilizer._normalized(
                        embedding
                    )
                    matched = _support_identity_candidate(
                        appearance_stabilizers[role],
                        embedding,
                        timestamp_ms=timestamp_ms,
                        occupied=occupied_stable_ids,
                        maximum_gap_ms=float(transition.missing_after_ms),
                        minimum_prior_observations=minimum_prior,
                    )
                    if matched is None:
                        continue
                    stable_id, appearance_score, appearance_margin = matched
                    last_raw_track_id = last_raw_by_stable.get((camera.slot_id, stable_id))
                    if last_raw_track_id is None:
                        continue
                    raw_source_track_id = (
                        8_000_000 if role == "inside" else 9_000_000
                    ) + last_raw_track_id
                    active_stable_id = raw_source_active_stable_ids.get(
                        (camera.slot_id, raw_source_track_id)
                    )
                    if active_stable_id is not None and active_stable_id != stable_id:
                        continue
                    support = dataclasses.replace(candidate_observation, track_id=stable_id)
                    observations.append(support)
                    occupied_stable_ids.add(stable_id)
                    stable_raw_at_timestamp[
                        (camera.slot_id, stable_id, round(timestamp_ms, 3))
                    ] = last_raw_track_id
                    actor_at_timestamp[
                        (camera.slot_id, stable_id, round(timestamp_ms, 3))
                    ] = actor_id
                    track_actor_history[(camera.slot_id, stable_id)].add(actor_id)
                    association_at_timestamp[
                        (camera.slot_id, stable_id, round(timestamp_ms, 3))
                    ] = {
                        "stage": "support_detection",
                        "cost": None,
                        "margin": appearance_margin,
                        "reciprocal": None,
                    }
                    observation_payloads.append(
                        {
                            "slot_id": camera.slot_id,
                            "camera_role": role,
                            "track_id": stable_id,
                            "raw_track_id": last_raw_track_id,
                            "timestamp_ms": timestamp_ms,
                            "frame_index": frame_index,
                            "bbox": list(bbox),
                            "frame_size": [camera.width, camera.height],
                            "scorer_actor_id": actor_id,
                            "support_only": True,
                            "support_appearance_score": appearance_score,
                            "support_appearance_margin": appearance_margin,
                            "detection_confidence": float(row[4]),
                            "association": association_at_timestamp[
                                (camera.slot_id, stable_id, round(timestamp_ms, 3))
                            ],
                            "appearance_embedding": normalized_support_embedding.tolist(),
                        }
                    )
                    support_observations.append(
                        {
                            "slot_id": camera.slot_id,
                            "camera_role": role,
                            "stable_track_id": stable_id,
                            "raw_track_id": last_raw_track_id,
                            "timestamp_ms": timestamp_ms,
                            "detection_index": detection_index,
                            "detection_confidence": float(row[4]),
                            "appearance_score": appearance_score,
                            "appearance_margin": appearance_margin,
                            "scorer_actor_id": actor_id,
                        }
                    )
        active_tracks_by_slot: dict[str, set[int]] = defaultdict(set)
        zone_tracks_by_slot: dict[str, set[int]] = defaultdict(set)
        for observation in observations:
            active_tracks_by_slot[observation.slot_id].add(observation.track_id)
            if zones[observation.camera_role].contains(observation):
                zone_tracks_by_slot[observation.slot_id].add(observation.track_id)
        if isinstance(reconciler, _AppearancePassageReconciler):
            reconciler.active_track_keys = {
                (observation.slot_id, observation.track_id)
                for observation in observations
            }
        if isinstance(reconciler, _LocalSourceContinuityMixin):
            reconciler.note_local_observations(observations)
        stable_evidence = transition.observe(
            observations,
            timestamp_ms=timestamp_ms,
            observed_slots=(camera.slot_id for camera in cameras.values()),
        )
        stable_evidence_history.extend(stable_evidence)
        shadow_evidence: tuple[MotionEvidence, ...] = ()
        if raw_source_transition is not None:
            shadow_evidence = tuple(
                item
                for item in raw_source_transition.observe(
                    raw_source_observations,
                    timestamp_ms=timestamp_ms,
                    observed_slots=(camera.slot_id for camera in cameras.values()),
                )
                if (raw_shadow_emit_approach and item.state == "approach_handoff")
                or (raw_shadow_emit_emergence and item.state == "emerge_handoff")
            )
            if raw_shadow_emit_emergence and raw_shadow_emergence_use_stable_id:
                remapped: list[MotionEvidence] = []
                for item in shadow_evidence:
                    if item.state != "emerge_handoff":
                        remapped.append(item)
                        continue
                    raw_track_id = int(item.track_id) - (
                        8_000_000 if item.camera_role == "inside" else 9_000_000
                    )
                    stable_id = raw_stable_at_timestamp.get(
                        (item.slot_id, raw_track_id, round(float(item.timestamp_ms), 3))
                    )
                    if stable_id is None:
                        continue
                    remapped_item = dataclasses.replace(item, track_id=stable_id)
                    remapped.append(remapped_item)
                    raw_timed_emergence_objects[id(remapped_item)] = remapped_item
                    raw_timed_emergence_keys.add(
                        (item.slot_id, stable_id, round(float(item.timestamp_ms), 3))
                    )
                shadow_evidence = tuple(remapped)
        stable_evidence = _suppress_nonrecord_raw_relabel_arrivals(
            stable_evidence,
            enabled=passage_physical_arrival_record_discontinuity,
            relabel_is_record_discontinuity=stable_relabel_record_discontinuity,
            stable_raw_at_timestamp=stable_raw_at_timestamp,
            suppressed=suppressed_stable_arrivals,
        )
        stable_evidence, shadow_evidence = _raw_lineage_owned_arrival_evidence(
            stable_evidence,
            shadow_evidence,
            enabled=passage_physical_arrival_raw_lineage,
            stable_raw_at_timestamp=stable_raw_at_timestamp,
            suppressed=suppressed_stable_arrivals,
        )
        if (
            raw_timing_drop_if_stable_same_endpoint
            and not passage_physical_arrival_raw_lineage
            and shadow_evidence
        ):
            stable_emergence_keys = {
                (item.slot_id, int(item.track_id), round(float(item.timestamp_ms), 3))
                for item in stable_evidence
                if item.state == "emerge_handoff"
            }
            shadow_evidence = tuple(
                item
                for item in shadow_evidence
                if raw_timed_emergence_objects.get(id(item)) is not item
                or (item.slot_id, int(item.track_id), round(float(item.timestamp_ms), 3))
                not in stable_emergence_keys
            )
        shadow_approaches = tuple(
            item for item in shadow_evidence if item.state == "approach_handoff"
        )
        if raw_source_require_single_active_lifetime:
            shadow_evidence = tuple(
                item
                for item in shadow_evidence
                if item.state != "approach_handoff"
                or (item.slot_id, int(item.track_id)) not in raw_source_contested
            )
            shadow_approaches = tuple(
                item for item in shadow_evidence if item.state == "approach_handoff"
            )
        if raw_source_isolation_history_ms > 0.0:
            shadow_evidence = tuple(
                item
                for item in shadow_evidence
                if item.state != "approach_handoff"
                or (item.slot_id, int(item.track_id)) not in raw_source_history_contested
            )
            shadow_approaches = tuple(
                item for item in shadow_evidence if item.state == "approach_handoff"
            )
        if raw_source_proxy_stable_fragments and raw_source_fragment_history_ms > 0.0:
            proxied: list[MotionEvidence] = []
            for item in shadow_evidence:
                if item.state != "approach_handoff":
                    proxied.append(item)
                    continue
                cutoff = float(item.timestamp_ms) - raw_source_fragment_history_ms
                stable_ids: list[int] = []
                for seen_ms, stable_id in raw_stable_history.get(
                    (item.slot_id, int(item.track_id)), ()
                ):
                    if seen_ms < cutoff - 1e-9 or seen_ms > float(item.timestamp_ms) + 1e-9:
                        continue
                    if stable_id not in stable_ids:
                        stable_ids.append(stable_id)
                if raw_source_proxy_first_fragment_only and stable_ids:
                    stable_ids = stable_ids[:1]
                elif raw_source_proxy_last_fragment_only and stable_ids:
                    stable_ids = stable_ids[-1:]
                proxied.extend(
                    dataclasses.replace(item, track_id=stable_id)
                    for stable_id in stable_ids
                )
            shadow_evidence = tuple(proxied)
            shadow_approaches = tuple(
                item for item in shadow_evidence if item.state == "approach_handoff"
            )
        shadow_keys = {
            (item.slot_id, item.track_id, round(float(item.timestamp_ms), 3))
            for item in shadow_approaches
        }
        effective_stable: list[MotionEvidence] = []
        for item in stable_evidence:
            if item.state != "approach_handoff" or raw_source_transition is None:
                effective_stable.append(item)
                continue
            raw_track_id = stable_raw_at_timestamp.get(
                (item.slot_id, item.track_id, round(float(item.timestamp_ms), 3))
            )
            if raw_track_id is None:
                effective_stable.append(item)
                continue
            raw_source_track_id = (
                8_000_000 if item.camera_role == "inside" else 9_000_000
            ) + raw_track_id
            raw_source_key = (item.slot_id, raw_source_track_id)
            active_stable_id = raw_source_active_stable_ids.get(raw_source_key)
            turnover_appearance_score: float | None = None
            release_for_dissimilar_turnover = False
            if (
                raw_source_release_stable_on_dissimilar_turnover
                and raw_source_key in raw_source_active_keys
                and active_stable_id is not None
                and active_stable_id != int(item.track_id)
                and isinstance(reconciler, _AppearancePassageReconciler)
            ):
                (
                    release_for_dissimilar_turnover,
                    turnover_appearance_score,
                ) = _appearance_dissimilar_stable_turnover(
                    reconciler,
                    appearance_galleries,
                    slot_id=item.slot_id,
                    source_track_id=int(item.track_id),
                    active_track_id=int(active_stable_id),
                )
                if release_for_dissimilar_turnover:
                    released_stable_source_turnovers.append(
                        {
                            "slot_id": item.slot_id,
                            "stable_track_id": int(item.track_id),
                            "active_stable_track_id": int(active_stable_id),
                            "raw_track_id": int(raw_track_id),
                            "timestamp_ms": float(item.timestamp_ms),
                            "reason": "appearance_dissimilar_raw_turnover",
                            "appearance_score": float(turnover_appearance_score),
                            "appearance_threshold": float(reconciler.match_threshold),
                        }
                    )
            if (
                raw_source_suppress_stable_while_active
                and raw_source_suppress_stable_only_while_same_fragment_active
                and raw_source_key in raw_source_active_keys
                and active_stable_id is not None
                and active_stable_id != int(item.track_id)
            ):
                released_stable_source_turnovers.append(
                    {
                        "slot_id": item.slot_id,
                        "stable_track_id": int(item.track_id),
                        "active_stable_track_id": int(active_stable_id),
                        "raw_track_id": int(raw_track_id),
                        "timestamp_ms": float(item.timestamp_ms),
                    }
                )
            still_active = (
                raw_source_suppress_stable_while_active
                and raw_source_key in raw_source_active_keys
                and not release_for_dissimilar_turnover
                and (
                    not raw_source_suppress_stable_only_while_same_fragment_active
                    or active_stable_id == int(item.track_id)
                )
                and (
                    raw_source_suppress_stable_while_active_even_if_contested
                    or not raw_source_require_single_active_lifetime
                    or (item.slot_id, raw_source_track_id) not in raw_source_contested
                )
            )
            replaced_by_shadow = (
                item.slot_id,
                raw_source_track_id,
                round(float(item.timestamp_ms), 3),
            ) in shadow_keys
            if not still_active and not replaced_by_shadow:
                effective_stable.append(item)
                continue
            suppressed_stable_source_fragments.append(
                {
                    "slot_id": item.slot_id,
                    "stable_track_id": item.track_id,
                    "raw_track_id": raw_track_id,
                    "timestamp_ms": item.timestamp_ms,
                    "reason": (
                        "same_raw_track_still_active"
                        if still_active
                        else "replaced_by_raw_source_retirement"
                    ),
                }
            )
        evidence = tuple(effective_stable) + shadow_evidence
        if isinstance(reconciler, _LocalSourceContinuityMixin):
            # The production V32 path can emit semantically stable endpoint
            # evidence from either the stable transition detector or the
            # raw-shadow detector after it has been remapped back onto a stable
            # local identity. The fail-closed veto must observe the exact same
            # combined evidence stream that will be eligible for reconciliation,
            # otherwise tracker-retirement contradictions are invisible here.
            reconciler.note_local_evidence(evidence)
        all_evidence.extend(evidence)
        evidence_after_source_probation = release_source_departure_probation(
            evidence,
            now_ms=timestamp_ms,
        )
        ready_evidence = release_emergence_evidence(
            evidence_after_source_probation,
            now_ms=timestamp_ms,
            delay_ms=passage_decision_delay_ms,
            pending=delayed_emergence_evidence,
        )
        if (
            raw_timing_require_same_lineage_turnover_at_release
            and not passage_physical_arrival_raw_lineage
        ):
            filtered_ready: list[MotionEvidence] = []
            for item in ready_evidence:
                if (
                    item.state != "emerge_handoff"
                    or raw_timed_emergence_objects.get(id(item)) is not item
                ):
                    filtered_ready.append(item)
                    continue
                if not isinstance(reconciler, _AppearancePassageReconciler):
                    continue
                lineage = reconciler.track_lineages.get((item.slot_id, int(item.track_id)))
                if lineage is None:
                    continue
                if any(
                    active_key != (item.slot_id, int(item.track_id))
                    and active_key[0] == item.slot_id
                    and reconciler.track_lineages.get(active_key) == lineage
                    for active_key in reconciler.active_track_keys
                ):
                    filtered_ready.append(item)
            ready_evidence = filtered_ready
        ready_evidence = suppress_recent_local_turnover(ready_evidence)
        reconciler.advance(timestamp_ms)
        reconciler.observe_many(ready_evidence)
        if isinstance(reconciler, _FailClosedAppearancePassageReconciler):
            reconciler.refresh_pending_appearance_pairs()
        for event in reconciler.events:
            if event.status != "confirmed" or event.event_id in confirmation_context:
                continue
            source = event.source
            arrival = event.arrival
            confirmation_context[event.event_id] = {
                "confirmation_timestamp_ms": timestamp_ms,
                "source_track_active_at_confirmation": (
                    source is not None
                    and source.track_id in active_tracks_by_slot.get(source.slot_id, set())
                ),
                "source_active_track_count_at_confirmation": (
                    None
                    if source is None
                    else len(active_tracks_by_slot.get(source.slot_id, set()))
                ),
                "arrival_active_track_count_at_confirmation": (
                    None
                    if arrival is None
                    else len(active_tracks_by_slot.get(arrival.slot_id, set()))
                ),
                "arrival_zone_track_count_at_confirmation": (
                    None
                    if arrival is None
                    else len(zone_tracks_by_slot.get(arrival.slot_id, set()))
                ),
            }

    flush_timestamp = last_timestamp + transition.missing_after_ms
    stable_flushed = transition.flush(flush_timestamp)
    stable_evidence_history.extend(stable_flushed)
    shadow_flushed: tuple[MotionEvidence, ...] = ()
    if raw_source_transition is not None:
        shadow_flushed = tuple(
            item
            for item in raw_source_transition.flush(flush_timestamp)
            if (raw_shadow_emit_approach and item.state == "approach_handoff")
            or (raw_shadow_emit_emergence and item.state == "emerge_handoff")
        )
        if raw_shadow_emit_emergence and raw_shadow_emergence_use_stable_id:
            remapped_flushed: list[MotionEvidence] = []
            for item in shadow_flushed:
                if item.state != "emerge_handoff":
                    remapped_flushed.append(item)
                    continue
                raw_track_id = int(item.track_id) - (
                    8_000_000 if item.camera_role == "inside" else 9_000_000
                )
                stable_id = raw_stable_at_timestamp.get(
                    (item.slot_id, raw_track_id, round(float(item.timestamp_ms), 3))
                )
                if stable_id is None:
                    continue
                remapped_item = dataclasses.replace(item, track_id=stable_id)
                remapped_flushed.append(remapped_item)
                raw_timed_emergence_objects[id(remapped_item)] = remapped_item
                raw_timed_emergence_keys.add(
                    (item.slot_id, stable_id, round(float(item.timestamp_ms), 3))
                )
            shadow_flushed = tuple(remapped_flushed)
        stable_flushed = _suppress_nonrecord_raw_relabel_arrivals(
            stable_flushed,
            enabled=passage_physical_arrival_record_discontinuity,
            relabel_is_record_discontinuity=stable_relabel_record_discontinuity,
            stable_raw_at_timestamp=stable_raw_at_timestamp,
            suppressed=suppressed_stable_arrivals,
        )
        stable_flushed, shadow_flushed = _raw_lineage_owned_arrival_evidence(
            stable_flushed,
            shadow_flushed,
            enabled=passage_physical_arrival_raw_lineage,
            stable_raw_at_timestamp=stable_raw_at_timestamp,
            suppressed=suppressed_stable_arrivals,
        )
        if raw_source_require_single_active_lifetime:
            shadow_flushed = tuple(
                item
                for item in shadow_flushed
                if item.state != "approach_handoff"
                or (item.slot_id, int(item.track_id)) not in raw_source_contested
            )
        if raw_source_isolation_history_ms > 0.0:
            shadow_flushed = tuple(
                item
                for item in shadow_flushed
                if item.state != "approach_handoff"
                or (item.slot_id, int(item.track_id)) not in raw_source_history_contested
            )
        if raw_source_proxy_stable_fragments and raw_source_fragment_history_ms > 0.0:
            proxied_flushed: list[MotionEvidence] = []
            for item in shadow_flushed:
                if item.state != "approach_handoff":
                    proxied_flushed.append(item)
                    continue
                cutoff = float(item.timestamp_ms) - raw_source_fragment_history_ms
                stable_ids: list[int] = []
                for seen_ms, stable_id in raw_stable_history.get(
                    (item.slot_id, int(item.track_id)), ()
                ):
                    if seen_ms < cutoff - 1e-9 or seen_ms > float(item.timestamp_ms) + 1e-9:
                        continue
                    if stable_id not in stable_ids:
                        stable_ids.append(stable_id)
                if raw_source_proxy_first_fragment_only and stable_ids:
                    stable_ids = stable_ids[:1]
                elif raw_source_proxy_last_fragment_only and stable_ids:
                    stable_ids = stable_ids[-1:]
                proxied_flushed.extend(
                    dataclasses.replace(item, track_id=stable_id)
                    for stable_id in stable_ids
                )
            shadow_flushed = tuple(proxied_flushed)
    shadow_keys = {
        (item.slot_id, item.track_id, round(float(item.timestamp_ms), 3))
        for item in shadow_flushed
        if item.state == "approach_handoff"
    }
    effective_stable_flushed: list[MotionEvidence] = []
    for item in stable_flushed:
        if item.state != "approach_handoff" or raw_source_transition is None:
            effective_stable_flushed.append(item)
            continue
        raw_track_id = stable_raw_at_timestamp.get(
            (item.slot_id, item.track_id, round(float(item.timestamp_ms), 3))
        )
        if raw_track_id is None:
            effective_stable_flushed.append(item)
            continue
        raw_source_track_id = (
            8_000_000 if item.camera_role == "inside" else 9_000_000
        ) + raw_track_id
        if (
            item.slot_id,
            raw_source_track_id,
            round(float(item.timestamp_ms), 3),
        ) not in shadow_keys:
            effective_stable_flushed.append(item)
            continue
        suppressed_stable_source_fragments.append(
            {
                "slot_id": item.slot_id,
                "stable_track_id": item.track_id,
                "raw_track_id": raw_track_id,
                "timestamp_ms": item.timestamp_ms,
                "reason": "replaced_by_raw_source_retirement",
            }
        )
    flushed = tuple(effective_stable_flushed) + shadow_flushed
    if isinstance(reconciler, _LocalSourceContinuityMixin):
        reconciler.note_local_evidence(flushed)
    all_evidence.extend(flushed)
    if isinstance(reconciler, _AppearancePassageReconciler):
        reconciler.active_track_keys = set()
    flushed_after_source_probation = release_source_departure_probation(
        flushed,
        now_ms=flush_timestamp,
    )
    ready_flushed = release_emergence_evidence(
        flushed_after_source_probation,
        now_ms=flush_timestamp,
        delay_ms=passage_decision_delay_ms,
        pending=delayed_emergence_evidence,
    )
    if (
        raw_timing_require_same_lineage_turnover_at_release
        and not passage_physical_arrival_raw_lineage
    ):
        ready_flushed = [
            item
            for item in ready_flushed
            if (
                item.state != "emerge_handoff"
                or raw_timed_emergence_objects.get(id(item)) is not item
            )
        ]
    ready_flushed = suppress_recent_local_turnover(ready_flushed)
    reconciler.advance(flush_timestamp)
    reconciler.observe_many(ready_flushed)
    if delayed_emergence_evidence or delayed_approach_evidence:
        final_release_ms = max(
            [item[0] for item in delayed_emergence_evidence]
            + [item[0] for item in delayed_approach_evidence]
        )
        released_sources = release_source_departure_probation(
            (),
            now_ms=final_release_ms,
        )
        ready_delayed = release_emergence_evidence(
            released_sources,
            now_ms=final_release_ms,
            delay_ms=passage_decision_delay_ms,
            pending=delayed_emergence_evidence,
        )
        ready_delayed = suppress_recent_local_turnover(ready_delayed)
        reconciler.advance(final_release_ms)
        reconciler.observe_many(ready_delayed)
    reconciler.advance(
        last_timestamp
        + policy.pending_ttl_ms
        + transition.missing_after_ms
        + passage_decision_delay_ms
        + 1.0
    )

    def endpoint_actor(endpoint: Any) -> str | None:
        if endpoint is None:
            return None
        return actor_at_timestamp.get(
            (endpoint.slot_id, endpoint.track_id, round(float(endpoint.timestamp_ms), 3))
        ) or previous_actor[endpoint.camera_role].get(endpoint.track_id)

    def local_fragment_distance(endpoint: Any, actor_id: str | None, *, before: bool) -> float | None:
        """Private-truth distance to another local track for the same actor.

        This is scorer-only oracle information. It must never be exposed as an
        observable passage feature because the actor ID comes from synthetic
        ground truth rather than the production sensor stream.
        """

        if endpoint is None or actor_id is None:
            return None
        timestamp_ms = float(endpoint.timestamp_ms)
        candidates: list[float] = []
        for observed_ms, track_id in actor_track_observations.get(
            (endpoint.slot_id, actor_id), []
        ):
            if track_id == endpoint.track_id:
                continue
            if before and observed_ms < timestamp_ms:
                candidates.append(timestamp_ms - observed_ms)
            elif not before and observed_ms > timestamp_ms:
                candidates.append(observed_ms - timestamp_ms)
        return min(candidates) if candidates else None

    events: list[dict[str, Any]] = []
    for event in reconciler.events:
        if event.status != "confirmed":
            continue
        payload = _event_payload(event)
        source_actor = endpoint_actor(event.source)
        arrival_actor = endpoint_actor(event.arrival)
        payload["scorer_source_actor_id"] = source_actor
        payload["scorer_arrival_actor_id"] = arrival_actor
        payload["scorer_actor_id"] = source_actor if source_actor is not None and source_actor == arrival_actor else None
        payload["scorer_wrong_actor_pair"] = (
            source_actor is not None and arrival_actor is not None and source_actor != arrival_actor
        )
        payload["scorer_contaminated_endpoint"] = any(
            len(track_actor_history.get((endpoint.slot_id, endpoint.track_id), set())) > 1
            for endpoint in (event.source, event.arrival)
            if endpoint is not None
        )
        payload["scorer_local_fragment_oracle"] = {
            "source_same_actor_other_track_after_ms": local_fragment_distance(
                event.source,
                source_actor,
                before=False,
            ),
            "arrival_same_actor_other_track_before_ms": local_fragment_distance(
                event.arrival,
                arrival_actor,
                before=True,
            ),
        }
        payload["research_observable_context"] = confirmation_context.get(event.event_id)
        payload["research_endpoint_association"] = {
            "source": (
                None
                if event.source is None
                else association_at_timestamp.get(
                    (
                        event.source.slot_id,
                        event.source.track_id,
                        round(float(event.source.timestamp_ms), 3),
                    )
                )
            ),
            "arrival": (
                None
                if event.arrival is None
                else association_at_timestamp.get(
                    (
                        event.arrival.slot_id,
                        event.arrival.track_id,
                        round(float(event.arrival.timestamp_ms), 3),
                    )
                )
            ),
        }
        events.append(payload)

    evidence_payloads = [
        {
            "slot_id": evidence.slot_id,
            "camera_role": evidence.camera_role,
            "track_id": evidence.track_id,
            "timestamp_ms": evidence.timestamp_ms,
            "state": evidence.state,
            "confidence": evidence.confidence,
            "doorway_position": evidence.doorway_position,
            "scorer_actor_id": endpoint_actor(evidence),
        }
        for evidence in all_evidence
    ]

    pair_diagnostics: list[dict[str, Any]] = []
    if capture_pair_diagnostics and isinstance(reconciler, _AppearancePassageReconciler):
        for diagnostic in reconciler.pair_diagnostics:
            payload = dict(diagnostic)
            approach_payload = dict(payload["approach"])
            emerge_payload = dict(payload["emerge"])
            approach_actor = endpoint_actor(
                MotionEvidence(
                    slot_id=approach_payload["slot_id"],
                    camera_role=approach_payload["camera_role"],
                    track_id=int(approach_payload["track_id"]),
                    timestamp_ms=float(approach_payload["timestamp_ms"]),
                    state="approach_handoff",
                    confidence=float(approach_payload["confidence"]),
                    doorway_position=None,
                    identity_label=None,
                    identity_confident=False,
                )
            )
            emerge_actor = endpoint_actor(
                MotionEvidence(
                    slot_id=emerge_payload["slot_id"],
                    camera_role=emerge_payload["camera_role"],
                    track_id=int(emerge_payload["track_id"]),
                    timestamp_ms=float(emerge_payload["timestamp_ms"]),
                    state="emerge_handoff",
                    confidence=float(emerge_payload["confidence"]),
                    doorway_position=None,
                    identity_label=None,
                    identity_confident=False,
                )
            )
            payload["scorer_approach_actor_id"] = approach_actor
            payload["scorer_emerge_actor_id"] = emerge_actor
            payload["scorer_same_actor_pair"] = (
                approach_actor is not None
                and emerge_actor is not None
                and approach_actor == emerge_actor
            )
            approach_slot = str(approach_payload["slot_id"])
            approach_track_id = int(approach_payload["track_id"])
            approach_timestamp_ms = float(approach_payload["timestamp_ms"])
            snapshot_key = (
                approach_slot,
                approach_track_id,
                round(approach_timestamp_ms, 3),
            )
            source_gallery = appearance_gallery_at_timestamp.get(snapshot_key)
            if source_gallery is None:
                source_snapshots = [
                    (timestamp_key, gallery)
                    for (slot_key, track_key, timestamp_key), gallery
                    in appearance_gallery_at_timestamp.items()
                    if slot_key == approach_slot
                    and track_key == approach_track_id
                    and timestamp_key <= approach_timestamp_ms + 1e-9
                ]
                if source_snapshots:
                    source_gallery = max(source_snapshots, key=lambda item: item[0])[1]

            reappearance_candidates: list[dict[str, float | int]] = []
            if source_gallery:
                for (
                    candidate_slot,
                    candidate_track_id,
                    candidate_timestamp_ms,
                ), candidate_embedding in appearance_at_timestamp.items():
                    if candidate_slot != approach_slot:
                        continue
                    after_ms = float(candidate_timestamp_ms) - approach_timestamp_ms
                    # ``appearance_at_timestamp`` uses millisecond-rounded keys
                    # while evidence keeps the full capture timestamp. Ignore
                    # sub-millisecond deltas so the endpoint frame cannot
                    # masquerade as a causal reappearance.
                    if after_ms <= 1.0 or after_ms > 1500.0 + 1e-9:
                        continue
                    score = reconciler._score(
                        source_gallery,
                        (candidate_embedding,),
                        top_k=reconciler.top_k,
                    )
                    if score is None:
                        continue
                    reappearance_candidates.append(
                        {
                            "track_id": int(candidate_track_id),
                            "after_ms": after_ms,
                            "appearance_score": float(score),
                        }
                    )
            reappearance_candidates.sort(
                key=lambda item: (
                    -float(item["appearance_score"]),
                    float(item["after_ms"]),
                    int(item["track_id"]),
                )
            )
            matching_candidates = [
                item
                for item in reappearance_candidates
                if float(item["appearance_score"]) >= reconciler.match_threshold
            ]
            payload["source_reappearance_appearance"] = {
                "window_ms": 1500.0,
                "match_threshold": float(reconciler.match_threshold),
                "existing_disappearance_grace_ms": float(transition.missing_after_ms),
                "existing_decision_hold_ms": float(passage_decision_delay_ms),
                "source_gallery_size": 0 if source_gallery is None else len(source_gallery),
                "best": reappearance_candidates[0] if reappearance_candidates else None,
                "first_match": (
                    min(matching_candidates, key=lambda item: float(item["after_ms"]))
                    if matching_candidates
                    else None
                ),
                "best_after_220ms": (
                    max(
                        (
                            item
                            for item in reappearance_candidates
                            if float(item["after_ms"]) >= 220.0 - 1e-9
                        ),
                        key=lambda item: float(item["appearance_score"]),
                        default=None,
                    )
                ),
                "best_during_existing_hold": (
                    max(
                        (
                            item
                            for item in reappearance_candidates
                            if float(item["after_ms"]) >= float(transition.missing_after_ms) - 1e-9
                            and float(item["after_ms"]) <= float(passage_decision_delay_ms) + 1e-9
                        ),
                        key=lambda item: float(item["appearance_score"]),
                        default=None,
                    )
                    if passage_decision_delay_ms >= float(transition.missing_after_ms)
                    else None
                ),
            }
            pair_diagnostics.append(payload)

    truth = truth_for_crowded_world(world)
    contaminated_tracks = {
        f"{slot}:{track_id}": sorted(actors)
        for (slot, track_id), actors in track_actor_history.items()
        if len(actors) > 1
    }
    return {
        "world": dataclasses.asdict(world),
        "truth": [dataclasses.asdict(item) for item in truth],
        "events": events,
        "evidence": evidence_payloads,
        "observations": observation_payloads,
        "support_observations": support_observations,
        "pair_diagnostics": pair_diagnostics,
        "contaminated_tracks": contaminated_tracks,
        "observation_stream_digest": detection_stream["digest_sha256"],
        **(
            {
                "appearance_occlusion_stress": {
                    "mix_strength": appearance_occlusion_mix_strength,
                    "crowd_overlap_drop_threshold": appearance_crowd_overlap_drop_threshold,
                    "mixed_observations": mixed_appearance_count,
                    "dropped_appearance_observations": dropped_crowded_appearance_count,
                    "reused_binding_without_embedding": reused_binding_without_embedding_count,
                    "mean_mix_weight": (
                        0.0
                        if mixed_appearance_count == 0
                        else mixed_appearance_weight_sum / mixed_appearance_count
                    ),
                    "max_mix_weight": mixed_appearance_max_weight,
                    "actor_pairs": dict(mixed_appearance_pairs),
                }
            }
            if appearance_occlusion_mix_strength > 0.0
            or appearance_crowd_overlap_drop_threshold is not None
            else {}
        ),
        "oracle_tracker": use_oracle_tracker,
        "oracle_identity": use_oracle_identity,
        "oracle_identity_actor_ids": (
            None
            if oracle_identity_actor_ids is None
            else sorted(oracle_identity_actor_ids)
        ),
        "oracle_identity_roles": (
            None if oracle_identity_roles is None else sorted(oracle_identity_roles)
        ),
        "raw_track_reuse_after_ms": raw_track_reuse_after_ms,
        "oracle_local_identity": use_oracle_local_identity,
        "detection_appearance_tracker": use_detection_appearance_tracker,
        "support_untracked_detections": support_untracked_detections,
        "appearance_sequence_timing": appearance_sequence_timing,
        "appearance_stabilizer": (
            synthetic_appearance_bank is not None and stabilize_local_appearance
        ),
        "passage_decision_delay_ms": passage_decision_delay_ms,
        "passage_settle_all_evidence": passage_settle_all_evidence,
        "passage_physical_occurrence_only": passage_physical_occurrence_only,
        "passage_physical_arrival_raw_lineage": passage_physical_arrival_raw_lineage,
        "passage_physical_arrival_record_discontinuity": (
            passage_physical_arrival_record_discontinuity
        ),
        "passage_physical_relabel_local_competition": (
            passage_physical_relabel_local_competition
        ),
        "local_continuation_relabel_rejections": (
            reconciler.local_continuation_relabel_rejections
            if isinstance(reconciler, _PhysicalOccurrencePassageReconciler)
            else []
        ),
        "stable_relabel_discontinuity_diagnostics": (
            stable_relabel_discontinuity_diagnostics
        ),
        "passage_source_departure_probation": passage_source_departure_probation,
        "suppressed_source_reappearances": suppressed_source_reappearances,
        "passage_batch_arrivals": passage_batch_arrivals,
        "passage_defer_better_active_arrival": passage_defer_better_active_arrival,
        "passage_reject_source_return_after_arrival": (
            passage_reject_source_return_after_arrival
        ),
        "passage_latch_identity_rejection": passage_latch_identity_rejection,
        "passage_retry_pending_pair_on_gallery_growth": (
            passage_retry_pending_pair_on_gallery_growth
        ),
        "pending_pair_refresh_attempts": (
            reconciler.pending_pair_refresh_attempts
            if isinstance(reconciler, _FailClosedAppearancePassageReconciler)
            else []
        ),
        "pending_pair_refresh_confirmations": (
            reconciler.pending_pair_refresh_confirmations
            if isinstance(reconciler, _FailClosedAppearancePassageReconciler)
            else []
        ),
        "source_contradictions": (
            reconciler.source_contradictions
            if isinstance(reconciler, _LocalSourceContinuityMixin)
            else []
        ),
        "identity_rejection_latches": (
            reconciler.identity_rejection_latches
            if isinstance(reconciler, _FailClosedAppearancePassageReconciler)
            else []
        ),
        "local_emergence_timestamps": (
            {
                f"{slot_id}:{track_id}": list(timestamps)
                for (slot_id, track_id), timestamps in reconciler.local_emergence_timestamps.items()
            }
            if isinstance(reconciler, _LocalSourceContinuityMixin)
            else {}
        ),
        "fail_closed_pair_checks": (
            reconciler.fail_closed_pair_checks
            if isinstance(reconciler, _LocalSourceContinuityMixin)
            else []
        ),
        "passage_suppress_recent_local_turnover": passage_suppress_recent_local_turnover,
        "passage_turnover_requires_resurrection": passage_turnover_requires_resurrection,
        "suppressed_local_turnover": suppressed_local_turnover,
        "suppressed_stable_source_fragments": suppressed_stable_source_fragments,
        "suppressed_stable_arrivals": suppressed_stable_arrivals,
        "released_stable_source_turnovers": released_stable_source_turnovers,
        "raw_source_release_stable_on_dissimilar_turnover": (
            raw_source_release_stable_on_dissimilar_turnover
        ),
        "appearance_parameters": (
            None
            if synthetic_appearance_bank is None or not stabilize_local_appearance
            else {
                "match_threshold": appearance_match_threshold,
                "continuation_threshold": appearance_continuation_threshold,
                "minimum_margin": appearance_minimum_margin,
                "stitch_window_ms": appearance_stitch_window_ms,
                "raw_trust_gap_ms": appearance_raw_trust_gap_ms,
                "gallery_size": appearance_gallery_size,
                "gallery_top_k": appearance_gallery_top_k,
                "gallery_novelty_similarity": appearance_gallery_novelty_similarity,
            }
        ),
        "cross_camera_appearance_parameters": (
            None
            if cross_camera_appearance_match_threshold is None
            else {
                "match_threshold": cross_camera_appearance_match_threshold,
                "minimum_margin": cross_camera_appearance_minimum_margin,
                "window_ms": cross_camera_appearance_window_ms,
            }
        ),
        "passage_appearance_parameters": (
            None
            if passage_appearance_match_threshold is None
            else {
                "match_threshold": passage_appearance_match_threshold,
                "top_k": passage_appearance_top_k,
                "appearance_weight": passage_appearance_weight,
                "gallery_size": passage_appearance_gallery_size,
                "novelty_similarity": passage_appearance_novelty_similarity,
            }
        ),
        "physical_exit_gate_parameters": (
            None
            if passage_physical_exit_gate_model is None
            else {
                "threshold": passage_physical_exit_gate_threshold,
                "feature_names": list(passage_physical_exit_gate_model.get("feature_names") or []),
            }
        ),
        "physical_entry_gate_parameters": (
            None
            if passage_physical_entry_gate_model is None
            else {
                "threshold": passage_physical_entry_gate_threshold,
                "appearance_threshold": passage_physical_entry_gate_appearance_threshold,
                "appearance_override_physical_threshold": (
                    passage_physical_entry_gate_appearance_override_threshold
                ),
                "minimum_transition_ms": passage_minimum_entry_transition_ms,
                "maximum_transition_ms": passage_maximum_entry_transition_ms,
                "lineage_source_dedup_ms": passage_entry_lineage_source_dedup_ms,
                "lineage_source_dedup_similarity_threshold": (
                    passage_entry_lineage_source_dedup_similarity_threshold
                ),
                "lineage_pair_dedup_ms": passage_entry_lineage_pair_dedup_ms,
                "lineage_source_repeat_ms": passage_entry_lineage_source_repeat_ms,
                "lineage_source_similarity_threshold": (
                    passage_entry_lineage_source_similarity_threshold
                ),
                "feature_names": list(passage_physical_entry_gate_model.get("feature_names") or []),
            }
        ),
        "exit_lineage_overlap_dedup_source_similarity_threshold": (
            passage_exit_lineage_overlap_dedup_source_similarity_threshold
        ),
        "exit_lineage_pair_dedup_ms": passage_exit_lineage_pair_dedup_ms,
        "exit_lineage_source_dedup_ms": passage_exit_lineage_source_dedup_ms,
        "exit_lineage_source_dedup_similarity_threshold": (
            passage_exit_lineage_source_dedup_similarity_threshold
        ),
    }


def _match_world(result: dict[str, Any], tolerance_ms: float = 1500.0) -> dict[str, Any]:
    matched_event_indices: set[int] = set()
    matches: list[dict[str, Any]] = []
    misses: list[dict[str, Any]] = []
    for truth in result["truth"]:
        candidates = [
            (index, event)
            for index, event in enumerate(result["events"])
            if index not in matched_event_indices
            and event["direction"] == truth["direction"]
            and event.get("scorer_actor_id") == truth["actor_id"]
            and abs(float(event["timestamp_ms"]) - float(truth["timestamp_ms"])) <= tolerance_ms
        ]
        if not candidates:
            misses.append(truth)
            continue
        index, event = min(
            candidates,
            key=lambda item: abs(float(item[1]["timestamp_ms"]) - float(truth["timestamp_ms"])),
        )
        matched_event_indices.add(index)
        matches.append({"truth": truth, "event": event})
    false_events = [
        event for index, event in enumerate(result["events"]) if index not in matched_event_indices
    ]
    return {"matches": matches, "misses": misses, "false_events": false_events}


def _event_capture_interval_ms(event: Mapping[str, Any]) -> tuple[float, float]:
    source = event.get("source") or {}
    arrival = event.get("arrival") or {}
    source_ms = float(source.get("timestamp_ms", event["timestamp_ms"]))
    arrival_ms = float(arrival.get("timestamp_ms", event["timestamp_ms"]))
    return min(source_ms, arrival_ms), max(source_ms, arrival_ms)


def _match_world_physical_interval(
    result: dict[str, Any],
    tolerance_ms: float = 1500.0,
) -> dict[str, Any]:
    """Extend legacy timing tolerance across the source-to-arrival capture interval.

    The legacy synthetic scorer treats exact truth as a +/- ``tolerance_ms``
    timing window around the confirmed event timestamp. Installed-camera replay
    represents each event as its source-to-arrival capture interval. This
    matcher combines those two existing semantics: actor and direction must
    agree, and the event interval must overlap the synthetic truth tolerance
    window.
    """

    matched_event_indices: set[int] = set()
    matches: list[dict[str, Any]] = []
    misses: list[dict[str, Any]] = []
    for truth in result["truth"]:
        truth_ms = float(truth["timestamp_ms"])
        candidates: list[tuple[int, dict[str, Any], float]] = []
        for index, event in enumerate(result["events"]):
            if index in matched_event_indices:
                continue
            if event["direction"] != truth["direction"]:
                continue
            if event.get("scorer_actor_id") != truth["actor_id"]:
                continue
            start_ms, end_ms = _event_capture_interval_ms(event)
            truth_start_ms = truth_ms - float(tolerance_ms)
            truth_end_ms = truth_ms + float(tolerance_ms)
            if start_ms <= truth_end_ms + 1e-9 and end_ms >= truth_start_ms - 1e-9:
                midpoint_ms = (start_ms + end_ms) * 0.5
                candidates.append((index, event, abs(midpoint_ms - truth_ms)))
        if not candidates:
            misses.append(truth)
            continue
        index, event, _distance = min(candidates, key=lambda item: item[2])
        matched_event_indices.add(index)
        matches.append({"truth": truth, "event": event})
    false_events = [
        event for index, event in enumerate(result["events"])
        if index not in matched_event_indices
    ]
    return {"matches": matches, "misses": misses, "false_events": false_events}


def _match_world_anonymous_physical_interval(
    result: dict[str, Any],
    tolerance_ms: float = 1500.0,
) -> dict[str, Any]:
    """Match physical passage occurrences without claiming cross-camera identity.

    This scorer is intentionally narrower than the ordinary passage score.  It
    asks only whether the system emitted the right number and direction of
    physical transfers at compatible source-to-arrival intervals.  Synthetic
    actor ids are *not* used to decide whether an occurrence matched.  They stay
    on the event payload as a separate diagnostic so an anonymous occurrence
    experiment cannot silently turn a wrong-person pair into a named passage.

    Maximum-cardinality global matching avoids truth-order artifacts when two
    same-direction crossings overlap in a crowded doorway.  Midpoint distance
    is used only as the tie-break cost among already-compatible intervals.
    """

    truths = list(result["truth"])
    events = list(result["events"])
    costs: list[list[float | None]] = []
    for truth in truths:
        truth_ms = float(truth["timestamp_ms"])
        truth_start_ms = truth_ms - float(tolerance_ms)
        truth_end_ms = truth_ms + float(tolerance_ms)
        row: list[float | None] = []
        for event in events:
            if event["direction"] != truth["direction"]:
                row.append(None)
                continue
            start_ms, end_ms = _event_capture_interval_ms(event)
            if start_ms > truth_end_ms + 1e-9 or end_ms < truth_start_ms - 1e-9:
                row.append(None)
                continue
            midpoint_ms = (start_ms + end_ms) * 0.5
            row.append(abs(midpoint_ms - truth_ms))
        costs.append(row)

    matches: list[dict[str, Any]] = []
    matched_truth_indices: set[int] = set()
    matched_event_indices: set[int] = set()
    for truth_index, event_index in _minimum_cost_maximum_matching(costs):
        matched_truth_indices.add(truth_index)
        matched_event_indices.add(event_index)
        matches.append({"truth": truths[truth_index], "event": events[event_index]})
    misses = [
        truth for index, truth in enumerate(truths) if index not in matched_truth_indices
    ]
    false_events = [
        event for index, event in enumerate(events) if index not in matched_event_indices
    ]
    return {"matches": matches, "misses": misses, "false_events": false_events}


def _score_crowded_results(
    results: Sequence[dict[str, Any]],
    *,
    matcher: Callable[[dict[str, Any]], dict[str, Any]],
) -> dict[str, Any]:
    matched = 0
    expected = 0
    false_events = 0
    wrong_actor_pairs = 0
    contaminated_events = 0
    negative_worlds = 0
    negative_worlds_with_false = 0
    by_pattern: dict[str, Counter[str]] = defaultdict(Counter)
    world_scores = []
    for result in results:
        score = matcher(result)
        pattern = result["world"]["pattern"]
        truth_count = len(result["truth"])
        matched_count = len(score["matches"])
        false_count = len(score["false_events"])
        expected += truth_count
        matched += matched_count
        false_events += false_count
        wrong_actor_pairs += sum(bool(event.get("scorer_wrong_actor_pair")) for event in result["events"])
        contaminated_events += sum(bool(event.get("scorer_contaminated_endpoint")) for event in result["events"])
        by_pattern[pattern]["truth"] += truth_count
        by_pattern[pattern]["matched"] += matched_count
        by_pattern[pattern]["false_events"] += false_count
        if truth_count == 0:
            negative_worlds += 1
            if false_count:
                negative_worlds_with_false += 1
        world_scores.append({"world_id": result["world"]["world_id"], **score})

    precision = matched / max(1, matched + false_events)
    recall = matched / max(1, expected)
    return {
        "worlds": len(results),
        "expected_events": expected,
        "matched_events": matched,
        "false_events": false_events,
        "precision": precision,
        "recall": recall,
        "f1": 0.0 if precision + recall == 0.0 else 2.0 * precision * recall / (precision + recall),
        "wrong_actor_pair_events": wrong_actor_pairs,
        "contaminated_endpoint_events": contaminated_events,
        "negative_worlds": negative_worlds,
        "negative_worlds_with_false_event": negative_worlds_with_false,
        "negative_world_false_rate_wilson_upper95": _wilson_upper(
            negative_worlds_with_false, negative_worlds
        ),
        "by_pattern": {key: dict(value) for key, value in sorted(by_pattern.items())},
        "world_scores": world_scores,
    }


def score_crowded_results(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Legacy synthetic score using the confirmed event arrival timestamp."""

    return _score_crowded_results(results, matcher=_match_world)


def score_crowded_results_physical_interval(
    results: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Score capture intervals using the legacy synthetic timing tolerance."""

    return _score_crowded_results(results, matcher=_match_world_physical_interval)


def score_crowded_results_anonymous_physical_interval(
    results: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Score anonymous passage occurrence while retaining identity diagnostics."""

    return _score_crowded_results(results, matcher=_match_world_anonymous_physical_interval)


def oracle_fragment_filter(
    results: Sequence[dict[str, Any]],
    *,
    window_ms: float,
) -> list[dict[str, Any]]:
    """Return a scorer-only ceiling with perfect local fragment knowledge.

    An event is removed when private actor truth says either its disappearing
    source reappears under another track on the same camera shortly afterward,
    or its arriving actor was already present under another local track shortly
    beforehand. This intentionally uses unavailable ground truth and therefore
    is an upper-bound diagnostic, never a deployable candidate.
    """

    filtered: list[dict[str, Any]] = []
    for result in results:
        kept_events: list[dict[str, Any]] = []
        for event in result["events"]:
            diagnostic = event.get("scorer_local_fragment_oracle") or {}
            source_after = diagnostic.get("source_same_actor_other_track_after_ms")
            arrival_before = diagnostic.get("arrival_same_actor_other_track_before_ms")
            reject = (
                source_after is not None and float(source_after) <= window_ms
            ) or (
                arrival_before is not None and float(arrival_before) <= window_ms
            )
            if not reject:
                kept_events.append(event)
        filtered.append({**result, "events": kept_events})
    return filtered


def run_benchmark(
    *,
    count: int,
    split: str,
    config_path: Path,
    tracker_path: Path,
) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    cameras = installed_research_cameras()
    scene = Scene()
    calibration = geometry_calibration(cameras, scene)
    policy = passage_policy(config)
    tracker_args = _tracker_args(tracker_path)
    worlds = generate_crowded_worlds(count, split=split)
    streams = {
        world.world_id: generate_crowded_detection_stream(
            world,
            cameras=cameras,
            scene=scene,
        )
        for world in worlds
    }
    variants = {
        "production_image_zones": (production_zones(config), None),
        "production_image_zones_plus_line": (production_zones(config), calibration.doorway_lines),
        "geometry_zones": (calibration.zones, None),
        "geometry_zones_plus_line": (calibration.zones, calibration.doorway_lines),
    }
    reports: dict[str, Any] = {}
    for name, (zones, doorway_lines) in variants.items():
        results = [
            run_crowded_world(
                world,
                cameras=cameras,
                zones=zones,
                doorway_lines=doorway_lines,
                policy=policy,
                tracker_args=tracker_args,
                detection_stream=streams[world.world_id],
            )
            for world in worlds
        ]
        reports[name] = {
            "zones": {role: dataclasses.asdict(zone) for role, zone in zones.items()},
            "doorway_lines": doorway_lines,
            "score": score_crowded_results(results),
            "world_results": results,
        }
    production_line_results = reports["production_image_zones_plus_line"]["world_results"]
    oracle_fragment_ceiling = {
        str(int(window_ms)): score_crowded_results(
            oracle_fragment_filter(production_line_results, window_ms=window_ms)
        )
        for window_ms in (250.0, 500.0, 750.0, 1000.0, 1500.0, 2000.0)
    }
    return {
        "schema_version": 1,
        "purpose": "multi-actor structural passage reconstruction smoke",
        "split": split,
        "count": count,
        "scoring_contract": {
            "truth_key": ["world_id", "actor_id", "occurrence", "direction"],
            "wrong_actor_pair": "false event; unmatched physical crossing remains a miss",
            "matching_tolerance_ms": 1500.0,
        },
        "stream_summary": {
            world_id: {
                "digest_sha256": stream["digest_sha256"],
                "max_simultaneous_detections": stream["max_simultaneous_detections"],
                "occlusion_drops": stream["occlusion_drops"],
            }
            for world_id, stream in streams.items()
        },
        "variants": reports,
        "oracle_local_fragment_ceiling": {
            "warning": (
                "Uses private synthetic actor truth to remove events and is not an observable "
                "or deployable passage candidate. It only measures the ceiling of perfect "
                "same-camera fragment knowledge."
            ),
            "base_variant": "production_image_zones_plus_line",
            "scores_by_window_ms": oracle_fragment_ceiling,
        },
        "fidelity_limits": [
            "Crowd observations remain articulated-body synthetic boxes, not YOLO outputs.",
            "Person-person occlusion is a deterministic image-space coverage proxy; detector box merging is not modeled.",
            "Inside camera FOV remains an archived 88-degree assumption rather than a verified installed calibration.",
            "This smoke is for tracker/reconciliation structure and false-pair discovery, not certification.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--split", default="crowd_smoke")
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument(
        "--tracker",
        type=Path,
        default=Path("pipeline/src/smartcampus/person/sfsort.yaml"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run_benchmark(
        count=args.count,
        split=args.split,
        config_path=args.config,
        tracker_path=args.tracker,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                name: value["score"]
                for name, value in report["variants"].items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
