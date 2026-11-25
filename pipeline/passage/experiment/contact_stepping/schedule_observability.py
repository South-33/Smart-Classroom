"""Audit native contact schedules before rendering inspection footage.

Scheduled stance is not measured foot contact. Sampling coverage is a
warning about evidence resolution, not a natural-gait acceptance criterion.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from pipeline.passage.experiment.transfer_feasibility.local_pair_evidence import bound_bytes


def intervals(flags):
    spans = []
    for i, flag in enumerate(flags):
        if flag:
            if spans and spans[-1][1] == i - 1:
                spans[-1][1] = i
            else:
                spans.append([i, i])
    return spans


def audit(samples, rows, fps, stride=4):
    if not math.isfinite(fps) or fps <= 0 or type(stride) is not int or stride < 1:
        raise ValueError("invalid clock or sample stride")
    if len(samples) != len(rows) or len(rows) < 2:
        raise ValueError("incomplete schedule")
    for i, (sample, row) in enumerate(zip(samples, rows, strict=True)):
        if (sample["source_frame"] != i or set(row) != {"l", "r"}
                or any(type(f["stance"]) is not bool for f in row.values())):
            raise ValueError("invalid native row")
        if abs(sample["timestamp_ms"] - samples[0]["timestamp_ms"] - i * 1000 / fps) > 1e-4:
            raise ValueError("nonuniform native clock")
        if not all(math.isfinite(x) for x in (*sample["position_m"], *sample["heading_xy"])):
            raise ValueError("invalid root or heading")
        if math.hypot(*sample["heading_xy"]) == 0:
            raise ValueError("undefined heading")
    headings = [math.atan2(*s["heading_xy"][::-1]) for s in samples]
    steps = [math.atan2(math.sin(b-a), math.cos(b-a)) for a,b in zip(headings,headings[1:])]
    unwrapped = [headings[0]]
    for step in steps:
        unwrapped.append(unwrapped[-1] + step)
    # Every swing gets its middle native tick, immediate neighbors, and
    # all native samples within it. Always retain start/end frame.
    review_ticks = {0, len(rows)-1}
    feet = {}
    for name in ("l", "r"):
        spans = intervals([not row[name]["stance"] for row in rows])
        for a,b in spans:
            review_ticks.update(range(max(0,a-1),min(len(rows),b+2)))
        feet[name] = dict(
            swing_intervals=spans,
            single_tick_swings=sum(a==b for a,b in spans),
            missed_at_stride_phases=[
                sum(not any(t%stride==phase for t in range(a,b+1)) for a,b in spans)
                for phase in range(stride)],
            final_stance=rows[-1][name]["stance"])
    for i, step in enumerate(steps):
        if abs(step)>1e-8:
            review_ticks.update((i,i+1))
    return dict(native_frames=len(rows), native_tick_seconds=1/fps,
                heading_range_deg=math.degrees(max(unwrapped)-min(unwrapped)),
                max_heading_step_deg=math.degrees(max(map(abs,steps))),
                sample_stride=stride, feet=feet, review_ticks=sorted(review_ticks),
                limits="Scheduled stance and root headings only. No evaluated mesh, measured floor contact, natural gait or full-motion visual qualification. Review ticks are supplemental evidence, not a substitute for full independent review.")


def inspect(spec_path, spec_sha256, actor, stride=4):
    spec = json.loads(bound_bytes(spec_path, spec_sha256))
    cfg = spec["renderer"]
    if "contact_schedules" in cfg:
        schedule = cfg["contact_schedules"][actor]
    else:
        if cfg["contact_actor"] != actor:
            raise ValueError("actor differs from schedule")
        schedule = cfg["contact_schedule"]
    rows, _ = json.loads(bound_bytes(Path(schedule["path"]), schedule["sha256"]))["schedule"]
    bound_bytes(Path(schedule["neutral_path"]), schedule["neutral_sha256"])
    targets = [a for a in spec["actors"] if a["actor_id"] == actor]
    if len(targets) != 1:
        raise ValueError("ambiguous actor")
    return dict(actor=actor, spec_sha256=spec_sha256, schedule_sha256=schedule["sha256"],
                neutral_sha256=schedule["neutral_sha256"],
                **audit(targets[0]["trajectory"]["samples"],rows,spec["fps"],stride))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--spec-sha256", required=True)
    parser.add_argument("--actor", required=True)
    parser.add_argument("--stride", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(inspect(args.spec,args.spec_sha256,args.actor,args.stride),indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
