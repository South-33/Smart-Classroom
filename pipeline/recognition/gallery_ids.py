"""Stable pseudonymous identifiers shared by candidate-face review tooling."""

from __future__ import annotations

import hashlib


def candidate_encounter_id(
    run_id: str,
    slot_id: str,
    track_id: int,
    epoch_frame_index: int | None,
    backend_id: str,
) -> str:
    """Identify one backend-specific recognition epoch without identity data."""
    epoch = "legacy" if epoch_frame_index is None else str(int(epoch_frame_index))
    source = ":".join(
        (
            str(run_id),
            str(slot_id),
            str(int(track_id)),
            epoch,
            str(backend_id),
        )
    )
    return hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]
