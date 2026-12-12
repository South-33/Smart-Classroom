"""Compare pending-slot choices on the same recorded, already processed sources.

Only the image and spacing outcome is observable for a rate rejection. The
archive cannot tell us that both alternatives were pending together, provide
missing embeddings, prove physical visits or reproduce device throughput.
"""

from __future__ import annotations

import argparse
from collections import Counter, OrderedDict, defaultdict
from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sqlite3

import numpy as np

from pipeline.recognition.candidate_gallery import _ALL_CAPTURE_VIEWS, _COMPLETE_VIEW_SCORE
from pipeline.recognition.candidate_profiles import capture_quality, face_on_track
from pipeline.recognition.capture_yield import verified_gallery
from pipeline.recognition.freeze_half_sample import _sha256
from pipeline.recognition.live import IdentityEvidence
from pipeline.recognition.pose_face_crop import PoseFaceCalibration, PoseFaceGeometry, pose_face_geometry
from pipeline.recording.sidecars import open_jsonl_binary, samples_path
from pipeline.runtime.config import load_production_config
from pipeline.runtime.types import PersonTrack


@dataclass(frozen=True)
class Decision:
    frame: int
    timestamp: float
    status: str
    image_ready: bool
    geometry: PoseFaceGeometry | None


def _choices(a: Decision, b: Decision, first: sqlite3.Row | None, burst_ms: float) -> tuple[bool, bool]:
    """Compare the old preferred-view policy with the actual current queue rank."""
    needed = _ALL_CAPTURE_VIEWS
    state = IdentityEvidence("offline")
    due = -math.inf
    if first is not None:
        quality = capture_quality(first)
        if quality["eligible"] and quality["selection_score"] >= _COMPLETE_VIEW_SCORE:
            needed = needed - {quality["view"]}
        due = first["timestamp_ms"] + burst_ms
        state.second_capture_due = (None, due)

    def ranks(source: Decision):
        g = source.geometry
        assert g is not None
        rank = state.rank_opportunity(g, g.bbox, g.score, needed, None, source.timestamp)
        return (rank[1] == 2, g.score), rank

    a_old, a_new = ranks(a)
    b_old, b_new = ranks(b)
    before = b if b_old > a_old else a
    after = b if b_new > a_new else a
    return (before.image_ready and before.timestamp >= due, after.image_ready and after.timestamp >= due)


def _recorded_sources(folder: Path, manifest: dict, config, calibration, seen):
    """Join delayed observations to the original pose, never a later track snapshot."""
    samples = samples_path(folder)
    digest = hashlib.sha256()
    epochs = defaultdict(dict)
    recent = OrderedDict()
    counts = Counter()
    with open_jsonl_binary(samples) as stream:
        for line in stream:
            digest.update(line)
            if not line.strip():
                continue
            record = json.loads(line)
            counts["samples"] += 1
            for slot in ("A", "B"):
                tracks = (record.get("tracks", {}).get(slot) or {}).get("tracks") or []
                counts["peak_tracks"] = max(counts["peak_tracks"], len(tracks))
                camera = record.get(slot) or {}
                if not tracks or camera.get("frame_index") is None:
                    continue
                run = manifest["metadata"]["engine_run_id"]
                if camera.get("engine_run_id") != run:
                    raise ValueError("camera and session disagree on engine run")
                frame = camera["frame_index"]
                width, height = manifest["source_frame_sizes"][slot]
                for track in tracks:
                    tid = track.get("track_id")
                    if tid is None:
                        continue
                    if track.get("frame_index") == frame:
                        recent[slot, tid, frame] = (
                            track["bbox"], track.get("pose_keypoints"),
                            (track.get("track_association") or {}).get("ambiguous"),
                        )
                        if len(recent) > 4096:
                            recent.popitem(last=False)
                    cap = track.get("face_capture") or {}
                    source = cap.get("source_frame_index")
                    start = cap.get("track_epoch_frame_index")
                    if source is None or start is None or cap.get("source_timestamp_ms") is None:
                        continue
                    status = cap.get("status")
                    ready = (status in ("queued", "rate") and cap.get("pad_status") == "live"
                             and (cap.get("quality") or {}).get("eligible") is True)
                    timestamp = float(cap["source_timestamp_ms"])
                    if not math.isfinite(timestamp) or source > frame:
                        raise ValueError("invalid recorded source time or frame")
                    source_key = (run, slot, tid, start, source)
                    facts = status, ready, timestamp
                    if source_key in seen:
                        if seen[source_key] != facts:
                            raise ValueError("conflicting decisions for one source")
                        continue
                    seen[source_key] = facts
                    geometry = None
                    pose = recent.get((slot, tid, source))
                    if pose is not None and not pose[2]:
                        person = PersonTrack(tid, tuple(pose[0]), 0.0, pose_keypoints=pose[1])
                        geometry, _ = pose_face_geometry(person, (height, width, 3), config.app.face, calibration)
                        if geometry is not None and not face_on_track(geometry.bbox, person.bbox):
                            geometry = None
                    epochs[run, slot, tid, start][source] = Decision(source, timestamp, status, ready, geometry)

    if counts["samples"] != manifest["paired_samples"]:
        raise ValueError("incomplete recording samples")
    return epochs, counts, digest.hexdigest()


def _compare(epochs, saved, totals, clip, burst_epochs, policy):
    burst = policy.burst_interval_seconds * 1000
    minimum = policy.min_interval_seconds * 1000
    for key, sources in epochs.items():
        counts = totals[key[1]]
        retained = saved.get(key, [])
        previous = None
        for source in sorted(sources.values(), key=lambda s: s.timestamp):
            counts["decisions"] += 1
            counts["with_source_pose"] += source.geometry is not None
            clip["decisions"] += 1
            if source.status == "queued":
                counts["queued"] += 1
                row = next((r for r in retained if r["frame_index"] == source.frame), None)
                if row is not None:
                    counts["confirmed_saved"] += 1
                    if source.geometry is not None:
                        counts["saved_with_pose"] += 1
                        landmarks = json.loads(row["quality_json"]).get("source_face_landmarks")
                        if landmarks and np.allclose(source.geometry.source_landmarks, landmarks, atol=0.5, rtol=0):
                            counts["pose_controls"] += 1
                            clip["pose_controls"] += 1
            prior = [r for r in retained if r["timestamp_ms"] < source.timestamp]
            if source.status == "rate" and source.image_ready and len(prior) == 1:
                delta = source.timestamp - prior[0]["timestamp_ms"]
                if burst <= delta < minimum:
                    counts["rate_in_burst_window"] += 1
                    if key not in burst_epochs:
                        burst_epochs.add(key)
                        counts["burst_epochs"] += 1
                        counts["singleton_epochs"] += len(retained) == 1
                    if len(retained) == 1:
                        counts["singleton_opportunities"] += 1
                        clip[f"{key[1]}_singleton_opportunities"] += 1
            if previous and len(prior) < 2 and source.geometry and previous.geometry:
                gap = source.timestamp - previous.timestamp
                if 0 < gap <= 100.1 and (not prior or prior[0]["timestamp_ms"] < previous.timestamp):
                    old, new = _choices(previous, source, prior[0] if prior else None, burst)
                    counts["compared_pairs"] += 1
                    if old != new:
                        outcome = "gains" if new else "losses"
                        counts[outcome] += 1
                        clip[outcome] += 1
            previous = source


def replay(packet: Path, recordings: Path, reference: dict | None = None) -> dict:
    """Scan linked runs or replay only the hash-bound cases from an earlier report."""
    frozen, uri = verified_gallery(packet)
    gallery_hash = frozen["files"]["gallery-full.sqlite3"]["sha256"]
    cases = reference["cases"] if reference is not None else None
    if reference is not None and (not cases or reference["gallery_sha256"] != gallery_hash):
        raise ValueError("empty case selection or wrong frozen gallery")
    config = load_production_config()
    settings = config.recognition
    calibration = PoseFaceCalibration(
        min_keypoint_confidence=settings.pose_min_keypoint_confidence,
        min_eye_span_ratio=settings.pose_min_eye_span_ratio,
        max_nose_offset_ratio=settings.pose_max_nose_offset_ratio,
    )
    saved = defaultdict(list)
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        for row in db.execute(
            "SELECT run_id,slot_id,track_id,track_epoch_frame_index,frame_index,"
            "timestamp_ms,quality_json,face_bbox_json FROM captures ORDER BY timestamp_ms"
        ):
            saved[tuple(row[:4])].append(row)
    runs = {k[0] for k in saved}
    clips = {}
    seen = {}
    burst_epochs = set()
    totals = defaultdict(Counter)
    for path in sorted(recordings.glob("*/manifest.json")):
        digest = _sha256(path)
        if cases and digest not in cases:
            continue
        manifest = json.loads(path.read_text(encoding="utf-8-sig"))
        if manifest.get("metadata", {}).get("engine_run_id") not in runs:
            continue
        epochs, clip, sample_hash = _recorded_sources(path.parent, manifest, config, calibration, seen)
        if cases and sample_hash != cases[digest]["samples_sha256"]:
            raise ValueError("selected recording samples changed")
        _compare(epochs, saved, totals, clip, burst_epochs, config.face_gallery)
        clips[digest] = {**clip, "samples_sha256": sample_hash}
    if not clips or (cases and cases.keys() != clips.keys()):
        raise ValueError("no matching sessions or requested cases missing")
    picks = {}
    for field in (
        "peak_tracks", "decisions", "pose_controls",
        "A_singleton_opportunities", "B_singleton_opportunities", "gains", "losses",
    ):
        best = max(clips, key=lambda k: (clips[k].get(field, 0), k))
        if clips[best].get(field, 0):
            picks[field] = best
    return {
        "gallery_sha256": gallery_hash,
        "sessions": len(clips), "by_slot": dict(totals), "picks": picks,
        "cases": clips if cases else {k: clips[k] for k in sorted(set(picks.values()))},
        "scope": "Matched runs in the full backup, not the freeze interval. Adjacent sampled choices "
                 "within 100.1 ms in one session, before a second save. Live PAD and native quality "
                 "plus current spacing only. No inference about actual queue residency, missing vectors, "
                 "identity, missed visitors or throughput.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("recordings", type=Path)
    parser.add_argument("--reference", type=Path, help="Replay the selected cases from a saved report.")
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text(encoding="utf-8-sig")) if args.reference else None
    print(json.dumps(replay(args.packet, args.recordings, reference), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
