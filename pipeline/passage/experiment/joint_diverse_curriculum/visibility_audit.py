"""Training-only audit: distinguish rendered occlusion from lost predicted masks."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.benchmark.mask_observations import read_cache, source_rows
from pipeline.passage.benchmark.mask_state_rows import audit_credits
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import OUT, publish, read_bound, verify_plan
from pipeline.passage.training.source_binding import sha256_file

GROUPS = ("train-00", "train-29")
ACTORS = ("first", "second")
ROLES = ("outside", "inside")
WINDOW_MS = 3875.  # Frozen compact model's temporal receptive field.
LEVELS = ("visible", "credit50", "credit98")


def audit(row, positive, model_hash):
    spec = read_bound(Path(row["spec_path"]), row["spec_sha256"])
    folder = Path(spec["output_dir"])
    checkpoint = Path(row["spec_path"]).parent / "observation.json"
    done = json.loads(checkpoint.read_bytes())
    source = done["source"]
    if (source["spec_sha256"] != row["spec_sha256"] or done["model_sha256"] != model_hash or
            done["split"] != "train" or done["group"] != row["group"] or done["arm"] != row["arm"]):
        raise ValueError("checkpoint does not match frozen training scene")
    frames, digest = source_rows(folder, source["source_sha256"])
    manifest = json.loads((folder / "render-manifest.json").read_bytes())
    cache = Path(done["observation_path"])
    if sha256_file(cache) != done["observation_sha256"]:
        raise ValueError("observation bytes differ")
    with np.load(cache, allow_pickle=False) as raw:
        binding = json.loads(str(raw["binding"].item()))
    if binding["source_sha256"] != digest or binding["model_sha256"] != model_hash:
        raise ValueError("cache provenance differs")
    data = read_cache(cache, binding, frames)
    credits = audit_credits(data, manifest["actor_masks"], folder)
    evidence = {level: defaultdict(set) for level in LEVELS}
    for mask_row in manifest["actor_masks"]:
        actor = mask_row["actor_id"]
        if actor not in ACTORS:
            continue
        mask = cv2.imread(str(folder / mask_row["path"]), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError("missing bound actor mask")
        if mask.any():
            evidence["visible"][actor, mask_row["role"]].add(mask_row["source_frame"])
    for i, frame in enumerate(frames):
        for j in range(data["offsets"][i], data["offsets"][i+1]):
            actor, share = credits[j]
            for level, threshold in (("credit50", .5), ("credit98", .98)):
                if actor in ACTORS and share >= threshold:
                    evidence[level][actor, frame["role"]].add(frame["source_frame"])
    times = {f["source_frame"]: f["timestamp_ms"] for f in frames}
    events = {e["actor_id"]: e for e in row["events"]}
    positive_events = {e["actor_id"]: e for e in positive["events"]}
    actors = []
    for actor in ACTORS:
        event = events.get(actor, positive_events[actor])
        t, direction = event["timestamp_ms"], event["direction"]
        origin, destination = ROLES if direction == "entry" else ROLES[::-1]
        if actor not in events:  # Retreat: expected return to the original side.
            destination = origin
        sides = {}
        for period, expected in (("before", origin), ("after", destination)):
            sides[period] = {"expected_role": expected, "roles": {}}
            for role in ROLES:
                selected = {}
                for level in LEVELS:
                    offsets = sorted(times[f] - t for f in evidence[level][actor, role])
                    offsets = [d for d in offsets if (-WINDOW_MS <= d < 0 if period == "before" else 0 <= d <= WINDOW_MS)]
                    selected[level] = dict(frames=len(offsets), nearest_ms=round(min(map(abs, offsets)), 3) if offsets else None)
                sides[period]["roles"][role] = selected
        actors.append(dict(actor=actor, direction=direction, crossing=actor in events, reference_ms=t, sides=sides))
    # Distinct credited instances in one frame, not two fragments at different times.
    pair = {}
    t = positive_events["first"]["timestamp_ms"]
    for role in ROLES:
        pair[role] = {}
        for level in LEVELS:
            ticks = evidence[level][ACTORS[0], role] & evidence[level][ACTORS[1], role]
            pair[role][level] = dict(before=sum(-WINDOW_MS <= times[f]-t < 0 for f in ticks),
                                    after=sum(0 <= times[f]-t <= WINDOW_MS for f in ticks))
    return dict(group=row["group"], arm=row["arm"], source_sha256=digest,
                observation_sha256=done["observation_sha256"], checkpoint_sha256=sha256_file(checkpoint),
                actors=actors, pair=pair)


def main():
    receipt, plan = verify_plan()
    rows = [r for r in plan["rows"] if r["group"] in GROUPS and r["split"] == "train"]
    if len(rows) != 6:
        raise ValueError("training-only audit scope differs")
    positives = {r["group"]: r for r in rows if r["arm"] == "positive"}
    result = [audit(r, positives[r["group"]], receipt["bindings"]["segmenter_sha256"]) for r in rows]
    path = OUT / "training-visibility-audit.json"
    if path.exists():
        raise FileExistsError(path)
    publish(path, dict(plan_sha256=receipt["plan_sha256"], helper_sha256=sha256_file(Path(__file__)),
                       groups=GROUPS, window_ms=WINDOW_MS, rows=result))
    for row in result:
        print(row["group"], row["arm"], flush=True)
        for actor in row["actors"]:
            print(actor["actor"], "cross" if actor["crossing"] else "retreat", actor["sides"], flush=True)
        print("pair", row["pair"], flush=True)
    print("result_sha256", sha256_file(path), flush=True)


if __name__ == "__main__":
    main()
