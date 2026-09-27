"""Qualification runtime for the short-track Passage residual candidate.

The primary one-second model owns normal lifecycle decisions. A separately
trained shorter-horizon model is consulted only when a track retires before the
primary start horizon. The remaining settlement policy is fixed here so the
candidate cannot drift through independent production config knobs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .pilot_runtime import PassagePilotRuntime


class PassageRetirementResidualRuntime(PassagePilotRuntime):
    """One reproducible model/runtime policy for qualification."""

    POLICY_VERSION = "retirement-residual-v1"
    UNPAIRED_OUTSIDE_END_MIN_CONFIDENCE = 0.85

    def __init__(
        self,
        *,
        parent_model_path: str | Path,
        retirement_start_model_path: str | Path,
        run_id: str,
        candidate_id: str | None = None,
    ) -> None:
        super().__init__(
            model_path=parent_model_path,
            retirement_start_model_path=retirement_start_model_path,
            run_id=run_id,
            collapse_balanced_ambiguity=True,
            suppress_unpaired_outside_start=True,
            unpaired_outside_end_min_confidence=(
                self.UNPAIRED_OUTSIDE_END_MIN_CONFIDENCE
            ),
            candidate_id=candidate_id,
        )
        if candidate_id is None:
            residual_sha = self.retirement_start_model_sha256
            if residual_sha is None:
                raise RuntimeError("retirement residual model hash was not resolved")
            self.candidate_id = (
                f"retirement-residual-{self.model_sha256[:12]}-{residual_sha[:12]}"
            )

    def snapshot(self) -> dict[str, Any]:
        payload = super().snapshot()
        payload["mode"] = "retirement_residual"
        payload["parent_model_sha256"] = self.model_sha256
        payload["retirement_start_model_sha256"] = self.retirement_start_model_sha256
        payload["retirement_residual_policy"] = {
            "version": self.POLICY_VERSION,
            "collapse_balanced_ambiguity": True,
            "suppress_unpaired_outside_start": True,
            "unpaired_outside_end_min_confidence": (
                self.UNPAIRED_OUTSIDE_END_MIN_CONFIDENCE
            ),
            "retirement_start_observe_seconds": self.retirement_start_observe_seconds,
        }
        return payload
