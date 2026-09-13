"""Small, auditable profile deltas for V30-family passage research.

Production keeps one frozen profile in ``smartcampus.passage.v30_profile``.
Research candidates should normally describe only their semantic differences
from that profile instead of copying the whole historical candidate document.
This loader materializes those deltas and fails closed if the declared base or
declared change set does not match.
"""

from __future__ import annotations

from copy import deepcopy
import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from smartcampus.passage.logic import HandoffZone, PassagePolicy
from smartcampus.passage.v30 import EndpointEnvelopeTransitionDetector
from smartcampus.passage.v30_profile import V30_CANDIDATE_ID, V30_PROFILE


def canonical_profile_sha256(profile: Mapping[str, Any]) -> str:
    payload = json.dumps(
        profile,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


V30_PROFILE_SHA256 = canonical_profile_sha256(V30_PROFILE)

_LEGACY_POLICY_FIELDS = (
    "minimum_transition_ms",
    "maximum_transition_ms",
    "maximum_lateral_delta",
    "minimum_confidence",
    "pending_ttl_ms",
)

_RESEARCH_SYSTEM_EXTENSION_FIELDS = {
    "support_untracked_detections",
    "reject_source_return_after_arrival",
}


def research_system_extensions(candidate: Mapping[str, Any]) -> dict[str, bool]:
    """Return the explicitly frozen system-level research semantics.

    These switches sit above the V30 profile schema, so they are carried next
    to the profile delta rather than smuggled into unrelated profile fields.
    Unknown extension names fail closed to keep frozen transfer candidates
    self-describing and typo-resistant.
    """

    raw = candidate.get("research_system_extensions")
    if raw is None:
        return {key: False for key in sorted(_RESEARCH_SYSTEM_EXTENSION_FIELDS)}
    if not isinstance(raw, Mapping):
        raise RuntimeError("research_system_extensions must be an object")
    unknown = sorted(set(str(key) for key in raw) - _RESEARCH_SYSTEM_EXTENSION_FIELDS)
    if unknown:
        raise RuntimeError(
            "unsupported research_system_extensions: " + ", ".join(unknown)
        )
    return {
        key: bool(raw.get(key, False))
        for key in sorted(_RESEARCH_SYSTEM_EXTENSION_FIELDS)
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _leaf_paths(value: Mapping[str, Any], prefix: tuple[str, ...] = ()) -> list[str]:
    paths: list[str] = []
    for key, item in value.items():
        path = prefix + (str(key),)
        if isinstance(item, Mapping):
            if not item:
                raise RuntimeError(f"research profile patch has empty object at {'.'.join(path)}")
            paths.extend(_leaf_paths(item, path))
        else:
            paths.append(".".join(path))
    return paths


def _apply_profile_patch(
    target: dict[str, Any],
    patch: Mapping[str, Any],
    prefix: tuple[str, ...] = (),
) -> None:
    for key, value in patch.items():
        path = prefix + (str(key),)
        if isinstance(value, Mapping):
            current = target.get(key)
            if not isinstance(current, dict):
                raise RuntimeError(
                    f"research profile patch cannot create object {'.'.join(path)}"
                )
            _apply_profile_patch(current, value, path)
            continue
        target[key] = deepcopy(value)


def load_research_candidate(
    path: Path,
    *,
    require_frozen: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load a legacy full candidate or materialize a V30-based delta candidate."""

    document = json.loads(path.read_text(encoding="utf-8-sig"))
    candidate_id = str(document.get("candidate_id") or "").strip()
    if not candidate_id:
        raise RuntimeError("research candidate has no candidate_id")
    if require_frozen and not bool(document.get("do_not_tune_on_transfer")):
        raise RuntimeError("candidate must be frozen before transfer scoring")

    extensions = research_system_extensions(document)
    patch = document.get("profile_patch")
    if patch is None:
        if any(extensions.values()):
            document["research_system_extensions"] = extensions
        return document, {
            "kind": "legacy_full_candidate",
            "path": str(path),
            "sha256": _file_sha256(path),
            "candidate_id": candidate_id,
            "do_not_tune_on_transfer": bool(document.get("do_not_tune_on_transfer")),
            "research_system_extensions": extensions,
        }
    if not isinstance(patch, Mapping) or not patch:
        raise RuntimeError("research profile patch must be a non-empty object")

    base = document.get("base_profile")
    if not isinstance(base, Mapping):
        raise RuntimeError("delta candidate requires base_profile")
    if str(base.get("kind") or "") != "production_v30":
        raise RuntimeError("delta candidate base_profile.kind must be production_v30")
    if str(base.get("candidate_id") or "") != V30_CANDIDATE_ID:
        raise RuntimeError("delta candidate V30 base candidate_id does not match production")
    if str(base.get("profile_sha256") or "") != V30_PROFILE_SHA256:
        raise RuntimeError("delta candidate V30 base profile hash does not match production")

    actual_paths = sorted(_leaf_paths(patch))
    declared_paths = document.get("expected_profile_changes")
    if not isinstance(declared_paths, list) or not all(
        isinstance(item, str) and item for item in declared_paths
    ):
        raise RuntimeError("delta candidate requires expected_profile_changes string list")
    if sorted(declared_paths) != actual_paths:
        raise RuntimeError(
            "delta candidate profile patch differs from expected_profile_changes: "
            f"declared={sorted(declared_paths)!r} actual={actual_paths!r}"
        )

    materialized = deepcopy(V30_PROFILE)
    _apply_profile_patch(materialized, patch)
    materialized["candidate_id"] = candidate_id
    materialized["do_not_tune_on_transfer"] = bool(document.get("do_not_tune_on_transfer"))
    materialized["research_system_extensions"] = extensions
    for key in ("frozen_at", "status", "acceptance_note"):
        if key in document:
            materialized[key] = deepcopy(document[key])

    return materialized, {
        "kind": "v30_profile_delta_candidate",
        "path": str(path),
        "sha256": _file_sha256(path),
        "candidate_id": candidate_id,
        "do_not_tune_on_transfer": bool(document.get("do_not_tune_on_transfer")),
        "base_candidate_id": V30_CANDIDATE_ID,
        "base_profile_sha256": V30_PROFILE_SHA256,
        "expected_profile_changes": actual_paths,
        "research_system_extensions": extensions,
        "materialized_profile_sha256": canonical_profile_sha256(
            {key: materialized[key] for key in V30_PROFILE}
        ),
    }


def policy_from_candidate(base: PassagePolicy, candidate: Mapping[str, Any]) -> PassagePolicy:
    """Overlay candidate-owned reconciler policy fields on a base policy."""

    pairing = candidate.get("passage_pairing")
    if not isinstance(pairing, Mapping):
        return base
    replacements: dict[str, Any] = {}
    for field in (
        "minimum_transition_ms",
        "maximum_transition_ms",
        "maximum_lateral_delta",
        "minimum_confidence",
        "pending_ttl_ms",
    ):
        if field in pairing:
            replacements[field] = float(pairing[field])
    return dataclasses.replace(base, **replacements)


def base_policy_for_candidate(
    config: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> PassagePolicy:
    """Build a research base policy from modern or complete legacy config.

    Current production config intentionally no longer carries the five passage
    policy scalars. Research candidates do. Older configs may still contain a
    complete copy, which remains supported for historical replay. A partial
    legacy copy fails closed instead of silently mixing config and candidate.
    """

    passage = config.get("passage")
    if not isinstance(passage, Mapping):
        raise RuntimeError("config passage section is missing or is not an object")
    present = [field for field in _LEGACY_POLICY_FIELDS if field in passage]
    if present:
        missing = [field for field in _LEGACY_POLICY_FIELDS if field not in passage]
        if missing:
            raise RuntimeError(
                "legacy passage policy is partial; missing fields: " + ", ".join(missing)
            )
        return PassagePolicy(
            enabled=True,
            shadow_only=True,
            minimum_transition_ms=float(passage["minimum_transition_ms"]),
            maximum_transition_ms=float(passage["maximum_transition_ms"]),
            maximum_lateral_delta=float(passage["maximum_lateral_delta"]),
            minimum_confidence=float(passage["minimum_confidence"]),
            pending_ttl_ms=float(passage["pending_ttl_ms"]),
        )

    pairing = candidate.get("passage_pairing")
    if not isinstance(pairing, Mapping):
        raise RuntimeError("candidate passage_pairing section is missing or is not an object")
    missing = [field for field in _LEGACY_POLICY_FIELDS if field not in pairing]
    if missing:
        raise RuntimeError(
            "candidate passage_pairing is missing policy fields: " + ", ".join(missing)
        )
    return PassagePolicy(
        enabled=True,
        shadow_only=True,
        minimum_transition_ms=float(pairing["minimum_transition_ms"]),
        maximum_transition_ms=float(pairing["maximum_transition_ms"]),
        maximum_lateral_delta=float(pairing["maximum_lateral_delta"]),
        minimum_confidence=float(pairing["minimum_confidence"]),
        pending_ttl_ms=float(pairing["pending_ttl_ms"]),
    )


def transition_from_candidate(
    candidate: Mapping[str, Any],
    *,
    fallback_zones: Mapping[str, HandoffZone] | None = None,
) -> EndpointEnvelopeTransitionDetector | None:
    """Materialize the candidate endpoint detector when one is declared."""

    endpoint = candidate.get("endpoint_detector")
    if not isinstance(endpoint, Mapping):
        return None
    emerge = endpoint["emerge_any_role"]
    inside = endpoint["inside_approach"]
    outside = endpoint["outside_approach"]
    return EndpointEnvelopeTransitionDetector(
        history_window_ms=float(endpoint["history_window_ms"]),
        missing_after_ms=float(endpoint["missing_after_ms"]),
        minimum_observations=int(endpoint["minimum_observations"]),
        emerge_min_height=float(emerge["minimum_max_box_height"]),
        emerge_min_foot_y=float(emerge["minimum_max_foot_y"]),
        inside_approach_min_height=float(inside["minimum_max_box_height"]),
        inside_approach_min_foot_y=float(inside["minimum_max_foot_y"]),
        inside_approach_min_box_aspect_ratio=float(
            inside.get("minimum_max_box_aspect_ratio", 0.0)
        ),
        inside_approach_min_last_box_aspect_ratio=float(
            inside.get("minimum_last_box_aspect_ratio", 0.0)
        ),
        outside_approach_min_height=float(outside["minimum_max_box_height"]),
        outside_approach_min_foot_y=float(outside["minimum_max_foot_y"]),
        outside_approach_min_center_x=float(outside["minimum_max_center_x"]),
        fallback_zones=fallback_zones,
    )


def crowded_runtime_kwargs(
    candidate: Mapping[str, Any],
    *,
    fallback_zones: Mapping[str, HandoffZone] | None = None,
    capture_pair_diagnostics: bool = False,
) -> dict[str, Any]:
    """Translate one candidate profile into the complete crowded-harness contract.

    Keeping this in one place prevents transfer evaluators from silently
    exercising only an old subset of the current production semantics.
    """

    local = candidate["local_appearance"]
    pairing = candidate["passage_pairing"]
    appearance_cfg = candidate.get("appearance_gallery", {})
    turnover = candidate.get("local_turnover_suppression", {})
    source_continuity = candidate.get("source_continuity", {})
    physical_entry_gate = candidate.get("physical_entry_gate")
    physical_exit_gate = candidate.get("physical_exit_gate")
    endpoint_transition = transition_from_candidate(candidate, fallback_zones=fallback_zones)
    raw_shadow_enabled = bool(source_continuity.get("enabled"))

    pair_threshold = pairing.get("personvit_match_threshold", pairing.get("match_threshold"))
    if pair_threshold is None:
        raise RuntimeError("candidate passage_pairing has no PersonViT match threshold")
    pair_top_k = pairing.get("personvit_top_k", pairing.get("top_k", 5))
    appearance_novelty = float(
        appearance_cfg.get("novelty_similarity", local.get("gallery_novelty_similarity", 0.9995))
    )

    return {
        "stabilize_local_appearance": True,
        "appearance_match_threshold": float(local["match_threshold"]),
        "appearance_continuation_threshold": float(local["continuation_threshold"]),
        "appearance_minimum_margin": float(local["minimum_margin"]),
        "appearance_stitch_window_ms": float(local["stitch_window_ms"]),
        "appearance_raw_trust_gap_ms": float(local["raw_trust_gap_ms"]),
        "appearance_gallery_size": int(local.get("gallery_size", 5)),
        "appearance_gallery_top_k": int(local.get("gallery_top_k", 0)),
        "appearance_gallery_novelty_similarity": float(
            local.get("gallery_novelty_similarity", 0.9995)
        ),
        "transition_detector": endpoint_transition,
        "raw_source_transition_detector": (
            transition_from_candidate(candidate, fallback_zones=fallback_zones)
            if raw_shadow_enabled
            else None
        ),
        "raw_shadow_emit_approach": bool(source_continuity.get("emit_approach", True)),
        "raw_shadow_emit_emergence": bool(source_continuity.get("emit_emergence")),
        "raw_shadow_emergence_use_stable_id": bool(
            source_continuity.get("emergence_use_stable_id")
        ),
        "raw_timing_require_same_lineage_turnover_at_release": bool(
            source_continuity.get("timing_require_same_lineage_turnover_at_release")
        ),
        "raw_timing_drop_if_stable_same_endpoint": bool(
            source_continuity.get("timing_drop_if_stable_same_endpoint")
        ),
        "raw_source_require_single_active_lifetime": bool(
            source_continuity.get("require_single_active_source_lifetime")
        ),
        "raw_source_isolation_history_ms": float(
            source_continuity.get("source_isolation_history_ms", 0.0)
        ),
        "raw_source_proxy_stable_fragments": bool(
            source_continuity.get("proxy_source_to_stable_fragments")
        ),
        "raw_source_proxy_first_fragment_only": bool(
            source_continuity.get("proxy_first_stable_fragment_only")
        ),
        "raw_source_proxy_last_fragment_only": bool(
            source_continuity.get("proxy_last_stable_fragment_only")
        ),
        "raw_source_fragment_history_ms": float(
            source_continuity.get(
                "source_fragment_history_ms",
                appearance_cfg.get("source_history_ms", 0.0),
            )
        ),
        "raw_source_suppress_stable_while_active": bool(
            source_continuity.get("suppress_stable_source_while_raw_active", True)
        ),
        "raw_source_suppress_stable_while_active_even_if_contested": bool(
            source_continuity.get(
                "suppress_stable_source_while_raw_active_even_if_contested", False
            )
        ),
        "raw_source_suppress_stable_only_while_same_fragment_active": bool(
            source_continuity.get(
                "suppress_stable_source_only_while_same_fragment_active", False
            )
        ),
        "passage_appearance_match_threshold": float(pair_threshold),
        "passage_appearance_top_k": int(pair_top_k),
        "passage_appearance_weight": float(pairing["appearance_weight"]),
        "passage_appearance_gallery_size": 1000,
        "passage_appearance_novelty_similarity": appearance_novelty,
        "passage_decision_delay_ms": float(pairing["decision_delay_ms"]),
        "passage_reject_active_source": bool(pairing["reject_active_source"]),
        "passage_defer_better_active_arrival": bool(
            pairing.get("defer_better_active_arrival", False)
        ),
        "passage_ignore_same_lineage_active_arrival": bool(
            pairing.get("ignore_same_raw_lineage_active_arrival", False)
        ),
        "passage_ignore_preexisting_active_arrival_for_entry": bool(
            pairing.get("ignore_preexisting_active_arrival_for_entry", False)
        ),
        "passage_reject_preexisting_arrival_lineage": bool(
            pairing.get("reject_preexisting_arrival_lineage", False)
        ),
        "passage_minimum_entry_transition_ms": (
            0.0
            if not isinstance(physical_entry_gate, Mapping)
            else float(physical_entry_gate.get("minimum_transition_ms", 0.0))
        ),
        "passage_maximum_entry_transition_ms": (
            None
            if not isinstance(physical_entry_gate, Mapping)
            or physical_entry_gate.get("maximum_transition_ms") is None
            else float(physical_entry_gate["maximum_transition_ms"])
        ),
        "passage_minimum_exit_transition_ms": float(
            pairing.get("minimum_exit_transition_ms", 0.0)
        ),
        "passage_entry_lineage_source_dedup_ms": (
            0.0
            if not isinstance(physical_entry_gate, Mapping)
            else float(physical_entry_gate.get("lineage_source_dedup_ms", 0.0))
        ),
        "passage_exit_lineage_source_dedup_ms": (
            0.0
            if not isinstance(physical_exit_gate, Mapping)
            else float(physical_exit_gate.get("lineage_source_dedup_ms", 0.0))
        ),
        "passage_entry_lineage_source_dedup_similarity_threshold": (
            None
            if not isinstance(physical_entry_gate, Mapping)
            or physical_entry_gate.get("lineage_source_dedup_similarity_threshold") is None
            else float(physical_entry_gate["lineage_source_dedup_similarity_threshold"])
        ),
        "passage_exit_lineage_source_dedup_similarity_threshold": (
            None
            if not isinstance(physical_exit_gate, Mapping)
            or physical_exit_gate.get("lineage_source_dedup_similarity_threshold") is None
            else float(physical_exit_gate["lineage_source_dedup_similarity_threshold"])
        ),
        "passage_entry_lineage_pair_dedup_ms": (
            0.0
            if not isinstance(physical_entry_gate, Mapping)
            else float(physical_entry_gate.get("lineage_pair_dedup_ms", 0.0))
        ),
        "passage_entry_lineage_source_repeat_ms": (
            0.0
            if not isinstance(physical_entry_gate, Mapping)
            else float(physical_entry_gate.get("lineage_source_repeat_ms", 0.0))
        ),
        "passage_entry_lineage_source_similarity_threshold": (
            None
            if not isinstance(physical_entry_gate, Mapping)
            or physical_entry_gate.get("lineage_source_similarity_threshold") is None
            else float(physical_entry_gate["lineage_source_similarity_threshold"])
        ),
        "passage_physical_entry_gate_model": (
            None if not isinstance(physical_entry_gate, Mapping) else physical_entry_gate["model"]
        ),
        "passage_physical_entry_gate_threshold": (
            None
            if not isinstance(physical_entry_gate, Mapping)
            else float(physical_entry_gate["threshold"])
        ),
        "passage_physical_entry_gate_appearance_threshold": (
            None
            if not isinstance(physical_entry_gate, Mapping)
            or physical_entry_gate.get("appearance_threshold") is None
            else float(physical_entry_gate["appearance_threshold"])
        ),
        "passage_physical_entry_gate_appearance_override_threshold": (
            None
            if not isinstance(physical_entry_gate, Mapping)
            or physical_entry_gate.get("appearance_override_physical_threshold") is None
            else float(physical_entry_gate["appearance_override_physical_threshold"])
        ),
        "passage_physical_exit_gate_model": (
            None if not isinstance(physical_exit_gate, Mapping) else physical_exit_gate["model"]
        ),
        "passage_physical_exit_gate_threshold": (
            None
            if not isinstance(physical_exit_gate, Mapping)
            else float(physical_exit_gate["threshold"])
        ),
        "passage_exit_lineage_overlap_dedup_source_similarity_threshold": (
            None
            if not isinstance(physical_exit_gate, Mapping)
            or physical_exit_gate.get("lineage_overlap_dedup_source_similarity_threshold") is None
            else float(
                physical_exit_gate["lineage_overlap_dedup_source_similarity_threshold"]
            )
        ),
        "passage_exit_lineage_pair_dedup_ms": (
            0.0
            if not isinstance(physical_exit_gate, Mapping)
            else float(physical_exit_gate.get("lineage_pair_dedup_ms", 0.0))
        ),
        "passage_suppress_recent_local_turnover": bool(turnover.get("enabled", False)),
        "passage_turnover_requires_resurrection": bool(
            turnover.get("resurrected_local_id_required", False)
        ),
        "capture_pair_diagnostics": bool(capture_pair_diagnostics),
    }
