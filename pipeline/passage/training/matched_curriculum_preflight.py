"""Prediction-blind preflight for matched physical curriculum render specs.

Checks the sampled physical source, not renderer pixels or model outputs.
Exact split-overlap detection is not a statistical independence guarantee.
"""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
import math
from typing import Mapping


def _digest(value) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def physical_events(spec: Mapping, doorway: tuple[float, float]) -> list[dict]:
    """Interpolate doorway-plane crossings from present actor samples."""
    fps = float(spec["fps"])
    duration = float(spec["duration_seconds"])
    if not math.isfinite(fps) or fps <= 0 or not math.isfinite(duration) or duration <= 0:
        raise ValueError("invalid source clock")
    count = round(duration * fps) + 1
    ids = set()
    events = []
    for actor in spec["actors"]:
        actor_id = actor["actor_id"]
        if actor_id in ids:
            raise ValueError("duplicate actor")
        ids.add(actor_id)
        samples = actor["trajectory"]["samples"]
        if len(samples) != count:
            raise ValueError("incomplete physical trajectory")
        for i, row in enumerate(samples):
            if (row["source_frame"] != i or
                    not math.isclose(row["timestamp_ms"], i * 1000 / fps, abs_tol=.001) or
                    type(row["actor_present"]) is not bool or
                    len(row["position_m"]) != 3 or
                    not all(math.isfinite(v) for v in row["position_m"])):
                raise ValueError("invalid sampled physical clock or position")
        for a, b in zip(samples, samples[1:]):
            if not a["actor_present"] or not b["actor_present"]:
                continue
            x0, y0, _ = a["position_m"]
            x1, y1, _ = b["position_m"]
            if not (y0 <= 0 < y1 or y1 <= 0 < y0):
                continue
            fraction = -y0 / (y1-y0)
            x = x0 + fraction * (x1-x0)
            if not doorway[0] <= x <= doorway[1]:
                raise ValueError(f"crossing outside doorway: {actor_id}")
            t = a["timestamp_ms"] + fraction * (b["timestamp_ms"]-a["timestamp_ms"])
            events.append(dict(actor_id=actor_id,direction="entry" if y1>y0 else "exit",
                               timestamp_ms=round(t,6)))
    if not ids:
        raise ValueError("empty actor set")
    return sorted(events,key=lambda e:(e["timestamp_ms"],e["actor_id"],e["direction"]))


def layout_digest(spec: Mapping) -> str:
    """Exact optical geometry only; metadata/name changes do not make new layouts."""
    cameras=spec["cameras"]
    if set(cameras)!={"inside","outside"}:
        raise ValueError("expected paired cameras")
    return _digest({role:{k:camera[k] for k in ("origin","forward","hfov_deg")}
                    for role,camera in cameras.items()})


def _physical_digest(spec: Mapping) -> str:
    # Ignore actor IDs, scenarios, rendering phase and output directory.
    paths=sorted(_digest([(s["timestamp_ms"],s["actor_present"],s["position_m"])
                          for s in a["trajectory"]["samples"]]) for a in spec["actors"])
    return _digest(paths)


def audit_groups(groups: list[dict], doorway: tuple[float,float]) -> list[dict]:
    """Validate scene/split separation and matched positive/retreat/counterflow arms.

    Each group contains name, split, direction, and arms (render specs).
    All actors except 'second' must be identical in every arm.
    """
    if len(doorway)!=2 or not all(math.isfinite(v) for v in doorway) or doorway[0]>=doorway[1]:
        raise ValueError("invalid doorway bounds")
    names=set()
    layouts={}
    worlds={}
    output=[]
    for group in groups:
        name,split,direction=(group[k] for k in ("name","split","direction"))
        if name in names or not name or not split or direction not in ("entry","exit"):
            raise ValueError("invalid or duplicate group")
        names.add(name)
        arms=group["arms"]
        if set(arms)!={"positive","retreat","counterflow"}:
            raise ValueError("incomplete matched arms")
        other="exit" if direction=="entry" else "entry"
        expected={"positive":Counter({direction:2}),"retreat":Counter({direction:1}),
                  "counterflow":Counter({direction:1,other:1})}
        base=arms["positive"]
        base_layout=layout_digest(base)
        if layouts.setdefault(base_layout,split)!=split:
            raise ValueError("exact camera layout crosses splits")
        fixed={a["actor_id"]:a for a in base["actors"] if a["actor_id"]!="second"}
        if "first" not in fixed:
            raise ValueError("missing first target")
        arm_rows={}
        for arm,spec in arms.items():
            if layout_digest(spec)!=base_layout or any(spec[k]!=base[k] for k in
                    ("fps","duration_seconds","width","height","animation_phase_seed","scene_glb")):
                raise ValueError("matched arm camera or render clock differs")
            if {a["actor_id"]:a for a in spec["actors"] if a["actor_id"]!="second"}!=fixed:
                raise ValueError("matched arm changes fixed actor")
            if sum(a["actor_id"]=="second" for a in spec["actors"])!=1:
                raise ValueError("missing second target")
            events=physical_events(spec,doorway)
            if (Counter(e["direction"] for e in events)!=expected[arm] or
                    Counter(e["actor_id"] for e in events)!=Counter(
                        {"first":1} if arm=="retreat" else {"first":1,"second":1}) or
                    next(e["direction"] for e in events if e["actor_id"]=="first")!=direction):
                raise ValueError(f"physical truth mismatch: {name}/{arm}")
            world=_physical_digest(spec)
            if worlds.setdefault(world,name)!=name:
                raise ValueError("duplicate physical world across groups")
            arm_rows[arm]=dict(physical_sha256=world,events=events)
        output.append(dict(name=name,split=split,layout_sha256=base_layout,arms=arm_rows))
    return output
