"""Saved review ownership, independent of the media preparation tools."""

import json
from pathlib import Path


DEFAULT_REVIEW_ROOT = Path(__file__).resolve().parent / "data" / "reviews"


def recording_has_saved_review(session_id: str) -> bool:
    """Keep source footage for saved review evidence, including deferred cases."""
    directory = DEFAULT_REVIEW_ROOT / session_id
    if (directory / "frozen_truth.json").is_file():
        return True
    try:
        review = json.loads((directory / "review.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return False
    except (OSError, ValueError):
        # Unreadable saved state is not permission to remove its source pixels.
        return True
    if not isinstance(review, dict):
        return True
    return any(review.get(key) for key in (
        "findings", "retractions", "reviewed_intervals", "deferred_intervals",
        "resolved_deferred_intervals",
    ))
