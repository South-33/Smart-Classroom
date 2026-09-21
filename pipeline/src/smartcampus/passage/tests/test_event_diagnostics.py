from dataclasses import replace

from smartcampus.passage.settlement import SettledEvent
from smartcampus.passage.training.event_diagnostics import merge_causal_rescues


def _event(name, emitted, evidence=1000.0):
    return SettledEvent("world", "exit", emitted, (name,), (evidence,), "single")


def test_future_base_event_cannot_rewrite_an_earlier_rescue():
    rescue = _event("rescue", 2000.0)
    future = _event("base", 4000.0)
    before = merge_causal_rescues([], [rescue], suppression_ms=3000.0)
    after = merge_causal_rescues([future], [rescue], suppression_ms=3000.0)
    assert before == (rescue,)
    assert after == (rescue, future)  # Keep any resulting duplicate visible.


def test_only_already_emitted_same_stream_and_direction_can_suppress():
    rescue = _event("rescue", 2000.0)
    base = _event("base", 2000.0)
    assert merge_causal_rescues([base], [rescue], suppression_ms=3000.0) == (base,)
    for independent in (replace(base, stream_id="other"), replace(base, direction="entry")):
        assert merge_causal_rescues([independent], [rescue], suppression_ms=3000.0) == (independent, rescue)
    distant = _event("distant", 0.0, evidence=-3000.0)
    assert merge_causal_rescues([distant], [rescue], suppression_ms=3000.0) == (distant, rescue)


def test_competing_rescue_pairs_are_not_silently_stitched_or_discarded():
    first = replace(_event("first", 2000.0), evidence_ids=("source", "destination-1"))
    second = replace(first, evidence_ids=("source", "destination-2"))
    assert merge_causal_rescues([], [second, first], suppression_ms=3000.0) == (first, second)
