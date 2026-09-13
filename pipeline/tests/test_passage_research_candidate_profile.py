from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import pytest

from smartcampus.passage.v30_profile import V30_CANDIDATE_ID, V30_PROFILE
from smartcampus.passage.production_profile import (
    PRODUCTION_PASSAGE_CANDIDATE_ID,
    PRODUCTION_PASSAGE_PROFILE,
    PRODUCTION_PASSAGE_PROFILE_SHA256,
)
from pipeline.validation.experiments.passage_research.research_candidate_profile import (
    V30_PROFILE_SHA256,
    crowded_runtime_kwargs,
    load_research_candidate,
    research_system_extensions,
)


def _write_candidate(tmp_path: Path, **overrides: object) -> Path:
    document: dict[str, object] = {
        "schema_version": 1,
        "candidate_id": "test-v31",
        "do_not_tune_on_transfer": False,
        "base_profile": {
            "kind": "production_v30",
            "candidate_id": V30_CANDIDATE_ID,
            "profile_sha256": V30_PROFILE_SHA256,
        },
        "expected_profile_changes": [
            "physical_entry_gate.appearance_override_physical_threshold",
            "physical_entry_gate.lineage_source_dedup_ms",
        ],
        "profile_patch": {
            "physical_entry_gate": {
                "appearance_override_physical_threshold": 0.85,
                "lineage_source_dedup_ms": 3000.0,
            }
        },
    }
    document.update(overrides)
    path = tmp_path / "candidate.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_delta_candidate_materializes_from_exact_v30_without_mutating_base(tmp_path: Path) -> None:
    before = deepcopy(V30_PROFILE)
    candidate, provenance = load_research_candidate(_write_candidate(tmp_path))

    assert candidate["physical_entry_gate"]["appearance_override_physical_threshold"] == 0.85
    assert candidate["physical_entry_gate"]["lineage_source_dedup_ms"] == 3000.0
    assert candidate["physical_entry_gate"]["lineage_pair_dedup_ms"] == 500
    assert candidate["passage_pairing"] == V30_PROFILE["passage_pairing"]
    assert provenance["kind"] == "v30_profile_delta_candidate"
    assert V30_PROFILE == before


def test_delta_candidate_fails_if_base_profile_changes(tmp_path: Path) -> None:
    path = _write_candidate(
        tmp_path,
        base_profile={
            "kind": "production_v30",
            "candidate_id": V30_CANDIDATE_ID,
            "profile_sha256": "0" * 64,
        },
    )
    with pytest.raises(RuntimeError, match="base profile hash"):
        load_research_candidate(path)


def test_delta_candidate_fails_on_hidden_or_missing_declared_change(tmp_path: Path) -> None:
    path = _write_candidate(
        tmp_path,
        expected_profile_changes=["physical_entry_gate.lineage_source_dedup_ms"],
    )
    with pytest.raises(RuntimeError, match="differs from expected_profile_changes"):
        load_research_candidate(path)


def test_transfer_loader_requires_explicit_freeze(tmp_path: Path) -> None:
    path = _write_candidate(tmp_path)
    with pytest.raises(RuntimeError, match="must be frozen"):
        load_research_candidate(path, require_frozen=True)


def test_production_profile_is_exact_frozen_v32_transfer_candidate() -> None:
    candidate, provenance = load_research_candidate(
        Path(
            "pipeline/validation/experiments/passage_research/frozen/"
            "candidate_v32_appearance_conditioned_occurrence_v1.json"
        ),
        require_frozen=True,
    )

    materialized_semantics = {key: candidate[key] for key in V30_PROFILE}
    assert PRODUCTION_PASSAGE_CANDIDATE_ID == candidate["candidate_id"]
    assert PRODUCTION_PASSAGE_PROFILE == materialized_semantics
    assert PRODUCTION_PASSAGE_PROFILE_SHA256 == provenance["materialized_profile_sha256"]


def test_v32_keeps_legacy_raw_source_retirement_semantics() -> None:
    candidate, _ = load_research_candidate(
        Path(
            "pipeline/validation/experiments/passage_research/frozen/"
            "candidate_v32_appearance_conditioned_occurrence_v1.json"
        ),
        require_frozen=True,
    )
    kwargs = crowded_runtime_kwargs(candidate)

    assert kwargs["raw_source_suppress_stable_only_while_same_fragment_active"] is False
    assert kwargs["raw_source_proxy_first_fragment_only"] is True
    assert kwargs["raw_source_proxy_last_fragment_only"] is False


def test_successor_profile_can_make_retirement_follow_current_stable_fragment(
    tmp_path: Path,
) -> None:
    path = _write_candidate(
        tmp_path,
        expected_profile_changes=[
            "source_continuity.proxy_first_stable_fragment_only",
            "source_continuity.proxy_last_stable_fragment_only",
            "source_continuity.suppress_stable_source_only_while_same_fragment_active",
        ],
        profile_patch={
            "source_continuity": {
                "proxy_first_stable_fragment_only": False,
                "proxy_last_stable_fragment_only": True,
                "suppress_stable_source_only_while_same_fragment_active": True,
            }
        },
    )
    candidate, _ = load_research_candidate(path)
    kwargs = crowded_runtime_kwargs(candidate)

    assert kwargs["raw_source_suppress_stable_only_while_same_fragment_active"] is True
    assert kwargs["raw_source_proxy_first_fragment_only"] is False
    assert kwargs["raw_source_proxy_last_fragment_only"] is True


def test_delta_candidate_carries_explicit_research_system_extensions(tmp_path: Path) -> None:
    path = _write_candidate(
        tmp_path,
        research_system_extensions={
            "support_untracked_detections": True,
            "reject_source_return_after_arrival": True,
        },
    )

    candidate, provenance = load_research_candidate(path)

    assert research_system_extensions(candidate) == {
        "reject_source_return_after_arrival": True,
        "support_untracked_detections": True,
    }
    assert provenance["research_system_extensions"] == research_system_extensions(candidate)


def test_research_system_extensions_fail_closed_on_unknown_name(tmp_path: Path) -> None:
    path = _write_candidate(
        tmp_path,
        research_system_extensions={"support_untracked_detection": True},
    )

    with pytest.raises(RuntimeError, match="unsupported research_system_extensions"):
        load_research_candidate(path)
