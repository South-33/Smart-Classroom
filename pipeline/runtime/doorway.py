from __future__ import annotations

from typing import Sequence


PASSAGE_BOTTOM_CONTACT_RATIO = 0.95
PASSAGE_CONTACT_PAIR_SECONDS = 2.0


def touches_bottom(bbox: Sequence[float], frame_height: int) -> bool:
    """Shared recording/review geometry; contact alone does not prove crossing."""
    return frame_height > 0 and bbox[3] >= frame_height * PASSAGE_BOTTOM_CONTACT_RATIO
