from __future__ import annotations

import json
from pathlib import Path

import pytest

from pipeline.validation.experiments.passage_research.research_candidate_profile import (
    _LEGACY_POLICY_FIELDS,
    base_policy_for_candidate,
    policy_from_candidate,
)
from pipeline.validation.experiments.passage_research.physical_harness import passage_policy


_CANDIDATE_PATH = Path(
    "pipeline/validation/experiments/passage_research/frozen/"
    "candidate_v30_ignore_preexisting_active_arrival.json"
)


def _candidate() -> dict:
    return json.loads(_CANDIDATE_PATH.read_text(encoding="utf-8"))


def test_complete_legacy_policy_preserves_previous_behavior() -> None:
    candidate = _candidate()
    config = json.loads(Path("config.json").read_text(encoding="utf-8"))
    config["passage"].update(
        {
            "minimum_transition_ms": 125.0,
            "maximum_transition_ms": 3125.0,
            "maximum_lateral_delta": 0.41,
            "minimum_confidence": 0.61,
            "pending_ttl_ms": 5125.0,
        }
    )

    previous = policy_from_candidate(passage_policy(config), candidate)
    current = policy_from_candidate(base_policy_for_candidate(config, candidate), candidate)

    assert current == previous


def test_current_config_derives_all_policy_fields_from_frozen_candidate() -> None:
    candidate = _candidate()
    config = json.loads(Path("config.json").read_text(encoding="utf-8"))
    passage = config["passage"]
    assert not any(field in passage for field in _LEGACY_POLICY_FIELDS)

    policy = base_policy_for_candidate(config, candidate)
    pairing = candidate["passage_pairing"]

    for field in _LEGACY_POLICY_FIELDS:
        assert getattr(policy, field) == pytest.approx(float(pairing[field]))


def test_partial_legacy_policy_fails_closed() -> None:
    candidate = _candidate()
    config = json.loads(Path("config.json").read_text(encoding="utf-8"))
    config["passage"]["minimum_transition_ms"] = 250.0

    with pytest.raises(RuntimeError, match="legacy passage policy is partial"):
        base_policy_for_candidate(config, candidate)
