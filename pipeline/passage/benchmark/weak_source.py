"""Test anonymous second crossings from unclaimed detector rows. Synthetic only.

The frozen runtime always runs first, on the original tracks. A separate TrackPair
state may add a *count*, never an identity link or a replacement for a v7 event.
All state is clip-local. This is a replay experiment, not an engine component.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import json
from pathlib import Path
from typing import Sequence
from unittest.mock import patch

from pipeline.passage.training.source_binding import sha256_file, source_bindings
from pipeline.runtime.types import PersonTrack

_MODEL = Path("pipeline/passage/tri_passage_v7.pt")
_LOSS_MS = 300.0
_WINDOW_MS = 600.0
_NEAR_MS = 1_200.0


def _overlap(a, b) -> tuple[float, float]:
    """IoU links successive boxes. Intersection over smaller box rejects fragments."""
    x, y, u, v = a[:4]
    lft, top, right, bottom = b[:4]
    area = (u - x) * (v - y)
    other = (right - lft) * (bottom - top)
    common = max(0, min(u, right) - max(x, lft)) * max(0, min(v, bottom) - max(y, top))
    return common / max(1, area + other - common), common / max(1, min(area, other))


class _Camera:
    def __init__(self):
        self._chains = {}
        self._next = 0
        self.stable = set()
        self.boxes = defaultdict(dict)
        self.samples = []

    def observe(self, timestamp, frame, rows, tracks):
        occupied = [row for row in rows if row[4] >= .18]
        occupied.extend(p.bbox for p in tracks)
        self.samples.append((timestamp, occupied))
        self._chains = {
            key: chain for key, chain in self._chains.items()
            if timestamp - chain[-1][0] < _LOSS_MS
        }
        extra = []
        used = set()
        for row in rows:
            # TrackTrack's recovery range only. Never relax its birth threshold.
            if not .05 <= row[4] < .30:
                continue
            if any(_overlap(row, p.bbox)[1] >= .5 for p in (*tracks, *extra)):
                continue
            best, key = max(
                ((_overlap(row, chain[-1][1])[0], key)
                 for key, chain in self._chains.items() if key not in used),
                default=(0., 0),
            )
            if best < .30:
                self._next -= 1
                key = self._next
                self._chains[key] = []
            used.add(key)
            chain = self._chains[key]
            chain.append((timestamp, row))
            if (len(chain) >= 3 and timestamp - chain[0][0] >= _LOSS_MS
                    and any(box[4] >= .18 for _, box in chain)):
                self.stable.add(key)
            extra.append(PersonTrack(key, tuple(round(v) for v in row[:4]), row[4]))
        for person in (*tracks, *extra):
            self.boxes[person.track_id][frame] = (timestamp, person.bbox)
        return extra

    def distinct(self, key, peer=None, *, born_after=None):
        """Demand simultaneous evidence, not two IDs from a single track split."""
        for other, boxes in self.boxes.items():
            if other <= 0 or other == key or (peer is not None and peer != other):
                continue
            if born_after is not None and min(t for t, _ in boxes.values()) <= born_after:
                continue
            times = [
                t for frame, (t, box) in self.boxes.get(key, {}).items()
                if frame in boxes and _overlap(box, boxes[frame][1])[1] < .5
            ]
            if times and max(times) - min(times) >= 60.:
                return True
        return False

    def consistent(self, before, after, subjects, *, arrival):
        """Reject apparent transfers caused by two people turning back.

        Test only the paths of this group. Other people may walk elsewhere,
        and the same occupied area may persist through all three windows.
        Never bridge a gap long enough to manufacture a disappearance.
        """
        end = after + _WINDOW_MS
        windows = [[], [], []]
        starts = (before, (before + after) / 2., after)
        ticks = [0, 0, 0]
        last = before
        for t, occupied in self.samples:
            if not before <= t <= end:
                continue
            if t - last > _LOSS_MS:
                return False
            last = t
            for i, start in enumerate(starts):
                if start <= t <= start + _WINDOW_MS:
                    ticks[i] += 1
                    windows[i].extend(occupied)
        if end - last > _LOSS_MS or min(ticks) < 2:
            return False
        paths = [
            box for key in subjects for t, box in self.boxes.get(key, {}).values()
            if before <= t <= end
        ]
        if not paths:
            return False
        early, middle, late = windows
        check, opposite = (early, late) if arrival else (late, early)
        for box in check:
            if any(_overlap(box, path)[0] >= .30 for path in paths):
                if not all(any(_overlap(box, b)[0] >= .5 for b in window) for window in (middle, opposite)):
                    return False
        return True


class _Probe:
    def __init__(self, runtime, rows):
        from pipeline.passage.track_pair import TrackPairRuntime

        self.base = runtime
        self.shadow = TrackPairRuntime(model=runtime.track_pair.model, cache_key=runtime.model_sha256)
        self.rows = rows
        self.cameras = defaultdict(_Camera)
        self.added = []
        self.settle_ms = runtime.settle_ms
        self.snapshot = runtime.snapshot
        self.flush = runtime.flush  # No invented clear frames after clip end.

    def observe_stream(self, **kw):
        self.base.observe_stream(**kw)
        role, frame = kw["camera_role"], kw["frame_index"]
        tracks = kw["person_tracks"]
        extra = self.cameras[role].observe(
            kw["timestamp_ms"], frame, self.rows.get((role, frame), ()), tracks
        )
        kw["person_tracks"] = (*tracks, *extra)
        self.shadow.observe_stream(**kw)

    def advance(self, timestamp):
        from pipeline.passage.track_pair import SETTLE_COMPETE_MS

        self.base.advance(timestamp)
        tp = self.shadow
        for key, src in list(tp._src_endpoints.items()):
            if src.track_id not in self.cameras[src.camera_role].stable:
                tp._remove_endpoint(key)
        for key, dst in list(tp._dst_endpoints.items()):
            if dst.track_id < 0:
                tp._remove_endpoint(key)
        tp._score_unscored_pairs(timestamp)
        for (s, d), p in sorted(tp._pair_probs.items(), key=lambda row: -row[1]):
            src, dst = tp._src_endpoints[s], tp._dst_endpoints[d]
            direction = tp._pair_direction(src, dst)
            if p < self.base.pair_solo_th[direction]:
                continue
            if timestamp < max(src.ready_ms, dst.ready_ms) + SETTLE_COMPETE_MS:
                continue
            stamp = .5 * (src.anchor_ms + dst.anchor_ms)
            if not self._independent(src, dst, direction, stamp, timestamp):
                continue
            self.added.append(dict(
                timestamp_ms=stamp, emitted_at_ms=timestamp, direction=direction,
                settlement="anonymous_second", evidence_ids=[s, d],
            ))
        tp._prune(timestamp)

    def _independent(self, src, dst, direction, stamp, now):
        def near(event):
            return event["direction"] == direction and abs(event["timestamp_ms"] - stamp) <= _NEAR_MS

        prior = [e for e in self.base._events if near(e)]
        if len(prior) != 1 or "source" not in prior[0] or "arrival" not in prior[0]:
            return False
        if any(dst.endpoint_id in e["evidence_ids"] for e in self.base._events):
            return False
        if any(near(e) or src.endpoint_id in e["evidence_ids"] or dst.endpoint_id in e["evidence_ids"]
               for e in self.added):
            return False
        source, arrival = prior[0]["source"], prior[0]["arrival"]
        a, b = source["evidence_timestamp_ms"], arrival["evidence_timestamp_ms"]
        if abs(src.anchor_ms - a) > _NEAR_MS or abs(dst.anchor_ms - b) > _NEAR_MS:
            return False
        before, after = min(src.anchor_ms, a) - _WINDOW_MS, max(dst.anchor_ms, b)
        origin, destination = self.cameras[src.camera_role], self.cameras[dst.camera_role]
        return (
            now >= after + _WINDOW_MS
            and origin.distinct(src.track_id, source["track_id"])
            and destination.distinct(dst.track_id, born_after=min(src.anchor_ms, a))
            and destination.consistent(before, after, (dst.track_id, arrival["track_id"]), arrival=True)
            and origin.consistent(before, after, (src.track_id, source["track_id"]), arrival=False)
        )


def _worlds(seed: int, groups: int, mixed: bool, background: str | None = None):
    from pipeline.passage.training.crowded_worlds import generate_local_multiplicity_worlds
    from pipeline.passage.training.curriculum import CurriculumWorld
    from pipeline.passage.training.worlds import Actor

    if mixed:
        # Unmodified procedural controls: varied FPS, dropouts, camera geometry.
        # Omit the separate dense-crowd simulator, not installed on the pilot.
        from pipeline.passage.training.curriculum import CurriculumCounts, build_curriculum
        from pipeline.passage.training.train_track_pair import _with_domain_randomization

        counts = CurriculumCounts(
            ordinary=4, crowded=8, mirrored_crowded=8, reverse_edge_negative=4,
            slow_out_and_back=4, archive_failure_per_pattern=0, multi_crossing=8,
            continuous_stream=4, local_multiplicity=36, handoff_robustness=8,
            doorway_pause_crossing=4, long_gap_unrelated=4,
        )
        items = build_curriculum(split="weak-confirm", counts=counts, base_seed=seed)
        yield from _with_domain_randomization(items, seed_salt="hold")
        return

    if not background:
        for world in generate_local_multiplicity_worlds(6, split="compare", base_seed=5678):
            for fps in (8, 15, 30):
                yield CurriculumWorld("reference", world, {"fps": fps})

    # Each group supplies an entry and exit with the same cadence. Only the
    # treatment changes: clean double, weak double, or a single plus retreats.
    for i, world in enumerate(generate_local_multiplicity_worlds(
        groups * 6, split="source-dev", base_seed=seed
    )):
        if i % 6 > 1:
            continue
        options = {"fps": (8, 15, 30)[i // 6 % 3], "detector": {"difficult_confidence_scale": 1.}}
        first, other = world.actors
        sign = -1 if first.scenario == "entry" else 1
        bystanders = ()
        if background:
            def walker(name, x, y, destination):
                return Actor(
                    actor_id=name, scenario="goal_walk", x=x, height=1.70,
                    start_ms=first.start_ms, end_ms=max(first.end_ms, other.end_ms) + 1800.,
                    floor_trajectory=((0., x, y), (1., destination, y)),
                )

            moving = background == "moving"
            bystanders = (
                walker("background-A", .5, 3.35, 3.50 if moving else .52),
                walker("background-B", 4.45, -2.65, 1.15 if moving else 4.47),
            )

        def observations(actor):
            if background != "occluded":
                return options
            # Hide the second approach, not the camera. Apply the same
            # intervention to the near-side actor in the retreat control.
            return dict(
                options,
                visibility={"forced_actor_blackout_progress": (
                    ("outside" if sign == -1 else "inside", actor.actor_id, .21, .31),
                )},
                detector_artifacts={"merge_probability": .24, "merge_burst_min_frames": 1,
                                    "merge_burst_max_frames": 4},
                cadence={"gap_start_probability": .035, "gap_min_ms": 80., "gap_max_ms": 220.},
            )

        pair = replace(world, actors=(first, other, *bystanders))
        yield CurriculumWorld("clean", pair, observations(other))
        yield CurriculumWorld("weak", pair, observations(other))

        def turn(side, direction):
            x = other.x
            y, near = 1.50 * direction, .28 * direction
            return Actor(
                actor_id=f"{other.actor_id}-{side}", scenario="goal_walk", x=x, height=other.height,
                start_ms=other.start_ms, end_ms=other.end_ms,
                floor_trajectory=((0., x, y), (.42, x, near), (.58, x, near), (1., x, y)),
            )

        near_turn = turn("near", sign)
        turns = replace(world, actors=(first, near_turn, turn("far", -sign), *bystanders))
        yield CurriculumWorld("retreat", turns, observations(near_turn))


def _simulate(item):
    from pipeline.passage.training import synthetic
    from pipeline.passage.training.train import samples_for_world

    raw = {}
    original = synthetic._detector_artifacts

    def collect(*args, **kw):
        # Intervene on the simulated detector only. The scorer's actor IDs
        # never reach the probe or the runtime. Do not change positions.
        result = original(*args, **kw)
        role = kw["role"]
        if item.family in {"weak", "retreat"}:
            first, target = item.world.actors[:2]
            source = "outside" if first.scenario == "entry" else "inside"
            if role == source:
                for i, actor in enumerate(result[1]):
                    if actor == target.actor_id:
                        result[0][i, 4] = min(.22, float(result[0][i, 4]))
        raw[role, kw["frame_index"]] = result[0].tolist()
        return result

    # Only inside this single-worker synthetic experiment, after detector
    # artifacts and before tracking. No changes to production or saved tapes.
    with patch.object(synthetic, "_detector_artifacts", collect):
        build = samples_for_world(item, start_observe_seconds=1.)
    if not raw:
        raise RuntimeError("No detector observations; cannot test weak-source recovery")
    return raw, build


def _score(item):
    from pipeline.passage.scene_crossing import SceneCrossingRuntime
    from pipeline.passage.training.runtime_replay import replay_runtime_tape, settled_events_from_snapshot
    from pipeline.passage.training.train import _score_settled_events, _truth_events

    raw, build = _simulate(item)
    sid = item.world.world_id
    runtime = SceneCrossingRuntime(checkpoint_path=_MODEL, run_id=sid)
    probe = _Probe(runtime, raw)
    base = replay_runtime_tape(probe, build.tape)["events"]
    truth = _truth_events(item)

    def score(events):
        metrics = _score_settled_events(
            settled_events_from_snapshot({"events": events}, stream_id=sid),
            truth_events=truth, observable_event_keys=build.observable_event_keys,
            family_by_stream={sid: item.family},
        )
        return dict(metrics["confusion"], duplicates=metrics["duplicates"], wrong=metrics["wrong_direction"])

    return {"baseline": score(base), "candidate": score([*base, *probe.added])}


def _write(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="dev.ps1 validate passage weak-source", description=__doc__)
    parser.add_argument("--seed", type=int, default=20261213)
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument("--groups", type=int, default=12, help="Entry/exit pairs, cycled over 8/15/30 FPS")
    suite.add_argument("--mixed", action="store_true", help="Run 92 unmodified varied scenes instead")
    parser.add_argument("--background", choices=("still", "moving", "occluded"),
                        help="Add bystanders to the paired controls; skip the repeated reference")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.groups < 1:
        parser.error("groups must be positive")
    if args.background and args.mixed:
        parser.error("--background is for paired controls only")

    from pipeline.passage.training.resource_policy import initialize_cpu_worker
    initialize_cpu_worker()

    def bindings():
        return dict(
            seed=args.seed, groups=args.groups, mixed=args.mixed, background=args.background,
            model=sha256_file(_MODEL),
            helper_sha256=sha256_file(Path(__file__)), source=source_bindings(scored_runtime_only=True),
        )

    root = args.output
    meta = root / "bindings.json"
    expected = bindings()
    if meta.exists():
        if json.loads(meta.read_bytes()) != expected:
            raise ValueError("Source, model, or recipe changed. Use a fresh output directory.")
    else:
        root.mkdir(parents=True, exist_ok=True)
        if any(root.iterdir()):
            raise ValueError("Refusing to use an unbound output directory.")
        _write(meta, expected)
    totals = defaultdict(lambda: {"baseline": Counter(), "candidate": Counter()})
    for item in _worlds(args.seed, args.groups, args.mixed, args.background):
        fps = item.observation_options["fps"]
        path = root / f"{item.family}-{item.world.seed}-{fps}.json"
        if not path.exists():
            score = _score(item)
            if bindings() != expected:
                raise RuntimeError("Source or model changed during replay; discard this run.")
            _write(path, score)
        result = json.loads(path.read_bytes())
        for arm in ("baseline", "candidate"):
            totals["mixed" if args.mixed else item.family][arm].update(result[arm])
    if bindings() != expected:
        raise RuntimeError("Source or model changed during replay; discard this run.")
    print(json.dumps(totals, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
