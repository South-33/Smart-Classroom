"""Frozen production passage V32 semantics.

V32 is an exact five-field delta from the immutable V30 production profile.
The base and materialized hashes are asserted at import time so a later edit to
V30 cannot silently change the promoted V32 runtime.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from typing import Any, Mapping

from .v30_profile import V30_MODEL_SHA256, V30_PROFILE


V32_CANDIDATE_ID = "passage_v32_appearance_conditioned_occurrence_v1"
V32_MODEL_SHA256 = V30_MODEL_SHA256
V32_BASE_PROFILE_SHA256 = "69b2cc37133a791761e7399fc35015a331fb4128764a1c78c4d92c452e3a57bd"
V32_PROFILE_SHA256 = "f5ac44ef13a8607644b6eb699342ad9293c25eee83390ac55a963669bca6b9ab"


def _profile_sha256(profile: Mapping[str, Any]) -> str:
    payload = json.dumps(
        profile,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


if _profile_sha256(V30_PROFILE) != V32_BASE_PROFILE_SHA256:
    raise RuntimeError("V32 frozen V30 base profile hash changed")

V32_PROFILE = deepcopy(V30_PROFILE)
V32_PROFILE["physical_entry_gate"].update(
    {
        "appearance_override_physical_threshold": 0.85,
        "lineage_source_dedup_ms": 3000.0,
        "lineage_source_dedup_similarity_threshold": 0.5,
    }
)
V32_PROFILE["physical_exit_gate"].update(
    {
        "lineage_source_dedup_ms": 3000.0,
        "lineage_source_dedup_similarity_threshold": 0.5,
    }
)

if _profile_sha256(V32_PROFILE) != V32_PROFILE_SHA256:
    raise RuntimeError("V32 materialized profile differs from the frozen transfer candidate")
