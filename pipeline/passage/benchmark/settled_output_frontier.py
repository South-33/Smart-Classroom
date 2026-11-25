"""Hindsight capacity of choosing entire already-scored scene outputs.

This is an optimistic diagnostic, never a candidate selector. It cannot bound
new outputs formed by composing mechanisms or changing the observation.
"""
from __future__ import annotations

from collections.abc import Mapping


def _curve(options):
    # Exact TP -> minimum FP, using one indivisible output per scene.
    curve = {0: 0}
    for choices in options:
        next_curve = {}
        for tp, fp in curve.items():
            for a, b in choices:
                n, m = tp + a, fp + b
                next_curve[n] = min(next_curve.get(n, m), m)
        curve = next_curve
    return curve


def frontier(scenes: Mapping, truths: Mapping, *, zero_negative=False,
             counterflow_min_tp=0, counterflow_max_fp=None):
    """Compute the exact nondominated (TP, FP, FN) scene-choice frontier.

    Keys are (scene family, arm). Each value maps method to settled score.
    Truth counts must come from an independently bound common scene plan.
    Optional constraints apply to complete negative/counterflow strata.
    """
    if not truths or scenes.keys() != truths.keys():
        raise ValueError("incomplete or different scene scope")
    groups = {"counterflow": [], "other": []}
    unresolved = []
    for key, expected in sorted(truths.items()):
        if type(expected) is not int or expected < 0:
            raise ValueError("invalid truth count")
        choices = set()
        for row in scenes[key].values():
            tp, fp, fn = (row[k] for k in ("tp", "fp", "fn"))
            if (any(type(v) is not int or v < 0 for v in (tp, fp, fn))
                    or tp + fn != expected):
                raise ValueError("score not consistent with common truth")
            choices.add((tp, fp))
        if not choices:
            raise ValueError("scene has no observed output")
        if (expected, 0) not in choices:
            unresolved.append({"key": list(key), "truths": expected,
                               "min_errors": min(expected-a+b for a,b in choices)})
        if key[1] == "negative":
            if expected:
                raise ValueError("negative scene contains truth")
            if zero_negative:
                choices = {(a,b) for a,b in choices if b == 0}
        groups["counterflow" if key[1] == "counterflow" else "other"].append(choices)
    cf = _curve(groups["counterflow"])
    other = _curve(groups["other"])
    cf = {a:b for a,b in cf.items() if a >= counterflow_min_tp and
          (counterflow_max_fp is None or b <= counterflow_max_fp)}
    total = _curve([list(cf.items()), list(other.items())])
    points = []
    best_fp = float("inf")
    count = sum(truths.values())
    for tp, fp in sorted(total.items(), reverse=True):
        if fp < best_fp:
            points.append(dict(tp=tp, fp=fp, fn=count-tp))
            best_fp = fp
    return dict(scenes=len(scenes), truths=count, frontier=points,
                unresolved_scenes=unresolved,
                minimum_scene_error=sum(row["min_errors"] for row in unresolved))
