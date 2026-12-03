"""Bounded runtime event history with an absolute producer cursor."""
from itertools import islice
from typing import Any, Mapping, Sequence

EVENT_HISTORY_LIMIT = 256


def events_since(history: Sequence[Mapping[str, Any]], total: int, seen: int) -> tuple[Mapping[str, Any], ...]:
    """Read each retained event once; refuse a reset or missed history window."""
    missing = total - seen
    if missing < 0 or missing > len(history):
        raise RuntimeError("Passage event history overrun or producer reset")
    if not missing:
        return ()
    return tuple(islice(history, len(history) - missing, None))
