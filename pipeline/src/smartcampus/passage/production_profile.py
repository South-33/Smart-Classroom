"""Single production passage semantic binding.

Operational enablement and handoff-zone geometry still come from root
``config.json``. This module selects the one frozen detector profile used by the
live engine without copying any detector thresholds.
"""

from __future__ import annotations

from .v32_profile import (
    V32_CANDIDATE_ID,
    V32_MODEL_SHA256,
    V32_PROFILE,
    V32_PROFILE_SHA256,
)


PRODUCTION_PASSAGE_CANDIDATE_ID = V32_CANDIDATE_ID
PRODUCTION_PASSAGE_MODEL_SHA256 = V32_MODEL_SHA256
PRODUCTION_PASSAGE_PROFILE = V32_PROFILE
PRODUCTION_PASSAGE_PROFILE_SHA256 = V32_PROFILE_SHA256
PRODUCTION_PASSAGE_MODE = "v32_personvit"
