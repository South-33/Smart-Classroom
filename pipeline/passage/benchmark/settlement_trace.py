"""Lossless offline proposal and settlement trace of the unchanged runtime.

Capture at producer boundaries rather than sampling bounded public histories.
Never install this subclass in live serving.
"""
from dataclasses import asdict, replace
import argparse
import hashlib
import json
from pathlib import Path

from pipeline.passage.benchmark.support_query_trace import capture_support_queries
from pipeline.passage.scene_crossing import SceneCrossingRuntime, EVENT_LANES
from pipeline.passage.training.runtime_replay import replay_runtime_tape
from pipeline.passage.training.runtime_tape import (
    CameraSample, RuntimeTape, TrackBoundary, RUNTIME_OBSERVATION_KEYS,
)
from pipeline.passage.training.source_binding import sha256_file


def read_tape(path: Path, expected_sha256: str) -> RuntimeTape:
    """Read the existing anonymous rendered runtime tape format."""
    if sha256_file(path) != expected_sha256:
        raise ValueError("tape hash differs")
    data = json.loads(path.read_bytes())
    if data["schema_version"] != 1:
        raise ValueError("unsupported tape version")
    if any(set(r) - RUNTIME_OBSERVATION_KEYS for r in data["observations"]):
        raise ValueError("non-runtime observation field")
    samples = tuple(CameraSample(**r) for r in data["camera_samples"])
    keys = {(s.slot_id, s.frame_index): s for s in samples}
    if not samples or len(keys) != len(samples):
        raise ValueError("missing or duplicate camera samples")
    for r in data["observations"]:
        sample = keys.get((r["slot_id"], r["frame_index"]))
        if sample is None or (sample.camera_role, sample.timestamp_ms) != (
                r["camera_role"], r["timestamp_ms"]):
            raise ValueError("observation clock differs")
    return RuntimeTape(tuple(data["observations"]),
                       tuple(TrackBoundary(**r) for r in data["boundaries"]),
                       frozenset(tuple(r) for r in data["censored_births"]), samples)


class TracedRuntime(SceneCrossingRuntime):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.trace = dict(scores=[], proposals=[], decisions=[], edges=[], emissions=[])

    def settle_frame(self, frame, probabilities):
        # Exact floating point probabilities at the actual decoder input.
        self.trace["scores"].append(dict(timestamp_ms=float(frame.timestamp_ms),
                                         probabilities=[list(map(float, r)) for r in probabilities]))
        super().settle_frame(frame, probabilities)
        self.trace["scores"][-1]["population"] = dict(self._latest_scores)

    def _accept_or_defer(self, *, lane_index, decoded, now_ms):
        self.trace["proposals"].append(dict(lane=EVENT_LANES[lane_index],
                                            observed_at_ms=float(now_ms), **asdict(decoded)))
        return super()._accept_or_defer(lane_index=lane_index, decoded=decoded, now_ms=now_ms)

    def _record_support_decision(self, **kwargs):
        super()._record_support_decision(**kwargs)
        self.trace["decisions"].append(dict(self._support_decision_history[-1]))

    def _append_support_edge(self, **kwargs):
        super()._append_support_edge(**kwargs)
        if kwargs["capacity"] > 0:
            self.trace["edges"].append(dict(self._support_edge_history[-1]))

    def _emit_decoded(self, **kwargs):
        super()._emit_decoded(**kwargs)
        self.trace["emissions"].append(dict(self._events[-1]))


def replay_trace(tape, *, checkpoint_path, run_id, expected_events):
    """Record every producer call; require parity with the original replay."""
    runtime = TracedRuntime(checkpoint_path=checkpoint_path, run_id=run_id)
    with capture_support_queries() as queries:
        snapshot = replay_runtime_tape(runtime, tape)
    if snapshot["events"] != expected_events or runtime.trace["emissions"] != expected_events:
        raise ValueError("traced emission parity differs")
    if len(runtime.trace["scores"]) != snapshot["inference_total"]:
        raise ValueError("score trace extent differs")
    if len(runtime.trace["edges"]) != runtime._next_support_edge_id:
        raise ValueError("support edge extent differs")
    return dict(**runtime.trace, support_queries=queries,
                thresholds=snapshot["thresholds"], peak_prominence=snapshot["peak_prominence"],
                model_sha256=snapshot["model_sha256"],
                totals={k: snapshot[k] for k in ("support_deferred_total",
                    "support_confirmed_total", "support_expired_total", "pending_boundary_evidence")})


def compare_replay(reference, candidate):
    """Compare bound runtime tape semantics and P065 events modulo local IDs.

    Establish a slot-local bijection from ordered observations. All remaining
    fields, clocks, boundaries, birth censoring, event payloads and scores
    must agree. No fuzzy matching, reordering, or source-equivalence claim.
    """
    a = read_tape(Path(reference["tape_path"]), reference["tape_sha256"])
    b = read_tape(Path(candidate["tape_path"]), candidate["tape_sha256"])
    mapping, inverse = {}, {}

    def report(difference=None):
        return dict(equal=difference is None, difference=difference,
                    exact_tape_hash=reference["tape_sha256"] == candidate["tape_sha256"],
                    exact_events=reference["events"] == candidate["events"],
                    observations=len(a.observations), boundaries=len(a.boundaries),
                    camera_samples=len(a.camera_samples), events=len(reference["events"]),
                    track_mapping=[dict(slot_id=slot, candidate_id=track, reference_id=target)
                                   for (slot, track), target in sorted(mapping.items())])

    if a.camera_samples != b.camera_samples:
        return report("camera_samples")
    if len(a.observations) != len(b.observations):
        return report("observation_count")
    for i, (left, right) in enumerate(zip(a.observations, b.observations, strict=True)):
        slot = right["slot_id"]
        source, target = right["local_track_id"], left["local_track_id"]
        if left != dict(right, local_track_id=target):
            return report(f"observations[{i}]")
        if ((slot, source) in mapping and mapping[slot, source] != target or
                (slot, target) in inverse and inverse[slot, target] != source):
            return report(f"track_bijection[{i}]")
        mapping[slot, source] = target
        inverse[slot, target] = source
    try:
        normalized = tuple(replace(row, local_track_id=mapping[row.slot_id, row.local_track_id])
                           for row in b.boundaries)
        if normalized != a.boundaries:
            return report("boundaries")
        if frozenset((slot, mapping[slot, track]) for slot, track in b.censored_births) != a.censored_births:
            return report("censored_births")
    except KeyError:
        return report("unmapped_lifecycle_track")
    events = []
    for i, event in enumerate(candidate["events"]):
        normalized = dict(event)
        for name in ("source", "arrival"):
            endpoint = event.get(name)
            if endpoint is not None and endpoint.get("track_id") is not None:
                key = endpoint.get("slot_id"), endpoint["track_id"]
                if key not in mapping:
                    return report(f"events[{i}].{name}.unmapped_track")
                normalized[name] = dict(endpoint, track_id=mapping[key])
        events.append(normalized)
    if events != reference["events"]:
        return report("events")
    if reference["scores"] != candidate["scores"]:
        return report("scores")
    return report()


def _bound_record(path, digest):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("replay record hash differs")
    return json.loads(raw)


def main():
    parser = argparse.ArgumentParser(description=compare_replay.__doc__)
    parser.add_argument("--reference", nargs=2, required=True, metavar=("PATH", "SHA256"))
    parser.add_argument("--candidate", nargs=2, required=True, metavar=("PATH", "SHA256"))
    args = parser.parse_args()
    report = compare_replay(_bound_record(*args.reference), _bound_record(*args.candidate))
    print(json.dumps(report, indent=2))
    if not report["equal"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
