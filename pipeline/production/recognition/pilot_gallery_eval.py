"""Read-only, privacy-minimized diagnostics for a proposed provisional face gallery.

No face recognition models are loaded. Recording sidecars establish capture
coverage, not identity truth. Only manually reviewed, visit-separated vectors
may be used to measure cross-visit recognition.

Examples::

    python -m pipeline.production.recognition.pilot_gallery_eval inventory \
        pipeline/production/recording/data
    python -m pipeline.production.recognition.pilot_gallery_eval registry \
        data/runtime/enrollment_registry.json
    python -m pipeline.production.recognition.pilot_gallery_eval visits \
        data/private/reviewed_face_visits.jsonl
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any
from itertools import combinations

import numpy as np


def _unit(values: Any, *, dimension: int | None = None) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float32).reshape(-1)
    if not len(vector) or not np.all(np.isfinite(vector)):
        raise ValueError("Embeddings must be nonempty and finite")
    if dimension is not None and len(vector) != dimension:
        raise ValueError("Cannot compare embeddings with different dimensions")
    norm = float(np.linalg.norm(vector))
    if norm <= 0:
        raise ValueError("Cannot compare zero-length embeddings")
    return vector / norm


def _quantiles(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "min": None, "median": None, "max": None}
    return {
        "n": len(values),
        "min": round(min(values), 4),
        "median": round(float(np.median(values)), 4),
        "max": round(max(values), 4),
    }


def registry_diagnostics(path: Path) -> dict[str, Any]:
    """Report only aggregate statistics; never print names or embeddings."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    stores = payload.get("stores", [payload])
    reports: list[dict[str, Any]] = []
    for store in stores:
        people = [p for p in store.get("identities", []) if p.get("enabled", True)]
        raw: list[np.ndarray] = []
        for person in people:
            samples = person.get("samples") or []
            vectors = person.get("embeddings") or []
            if samples and len(samples) != len(vectors):
                raise ValueError("Enrollment samples and embedding vectors disagree")
            chosen = [v for v, s in zip(vectors, samples) if not s.get("is_template")] if samples else vectors
            raw.append(np.stack([_unit(vector) for vector in chosen]) if chosen else np.empty((0, 0)))

        within: list[float] = []
        between: list[float] = []
        own_wins = 0
        evaluated = 0
        for index, query_vectors in enumerate(raw):
            for sample_index, query in enumerate(query_vectors):
                own_others = np.delete(query_vectors, sample_index, axis=0)
                if not len(own_others):
                    continue
                own = float((own_others @ query).max())
                within.append(own)
                rivals = [float((others @ query).max()) for j, others in enumerate(raw) if j != index and len(others)]
                if rivals:
                    rival = max(rivals)
                    between.append(rival)
                    own_wins += own > rival
                    evaluated += 1

        reports.append({
            "backend": store.get("embedding_backend"),
            "enabled_profiles": len(people),
            "source_samples": sum(len(v) for v in raw),
            "other_sample_similarity": _quantiles(between),
            "same_profile_leave_one_out_similarity": _quantiles(within),
            "samples_closer_to_own_profile": own_wins,
            "samples_with_competing_profiles": evaluated,
            "evidence_kind": "guided_enrollment_in_sample_only",
        })
    return {"stores": reports, "cross_visit_accuracy": "not_measured"}


def recording_inventory(root: Path) -> dict[str, Any]:
    """Summarize existing sidecars without extracting faces or identities."""
    sessions: list[dict[str, Any]] = []
    for directory in sorted(root.iterdir()):
        if not directory.is_dir():
            continue
        sidecar = next(iter(sorted(directory.glob("samples.jsonl*"))), None)
        if sidecar is None:
            continue
        rows = 0
        tracks = 0
        face_rows = 0
        quality_rows = 0
        camera_tracks: set[tuple[str, int]] = set()
        camera_tracks_with_face: set[tuple[str, int]] = set()
        camera_tracks_with_large_face: set[tuple[str, int]] = set()
        pad = Counter()
        opener = gzip.open if sidecar.suffix == ".gz" else open
        with opener(sidecar, "rt", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                sample = json.loads(line)
                rows += 1
                for camera in ("A", "B"):
                    for track in (sample.get("tracks", {}).get(camera, {}).get("tracks") or []):
                        tracks += 1
                        track_key = ((camera, int(track["track_id"]))
                                     if track.get("track_id") is not None else None)
                        if track_key is not None:
                            camera_tracks.add(track_key)
                        if track.get("face_bbox"):
                            face_rows += 1
                            if track_key is not None:
                                camera_tracks_with_face.add(track_key)
                                face_box = track["face_bbox"]
                                if (len(face_box) == 4 and
                                        min(float(face_box[2]) - float(face_box[0]),
                                            float(face_box[3]) - float(face_box[1])) >= 50):
                                    camera_tracks_with_large_face.add(track_key)
                        if track.get("face_quality_score") is not None or track.get("face_quality_metrics"):
                            quality_rows += 1
                        if track.get("pad_status"):
                            pad[str(track["pad_status"])] += 1
        sessions.append({
            "session": directory.name,
            "paired_recording_samples": rows,
            "track_rows": tracks,
            "distinct_camera_track_ids": len(camera_tracks),
            "camera_track_ids_with_face_bbox": len(camera_tracks_with_face),
            "camera_track_ids_with_face_side_at_least_50px": len(camera_tracks_with_large_face),
            "track_rows_with_face_bbox": face_rows,
            "track_rows_with_face_quality": quality_rows,
            "pad_status_rows": dict(sorted(pad.items())),
        })
    return {
        "sessions": sessions,
        "note": "Repeated sidecar rows and tracker IDs are NOT distinct faces, people, visits, or verified identity labels.",
    }


def review_candidates(root: Path, *, per_session: int = 8) -> dict[str, Any]:
    """Find a few promising existing recording moments for human review.

    No face crops are extracted. The suggested camera track is only a search
    hint for the recording browser; it is not a persistent person identity.
    """
    candidates: list[dict[str, Any]] = []
    for directory in sorted(root.iterdir()):
        if not directory.is_dir():
            continue
        sidecar = next(iter(sorted(directory.glob("samples.jsonl*"))), None)
        if sidecar is None:
            continue
        best_by_track: dict[tuple[str, int], dict[str, Any]] = {}
        opener = gzip.open if sidecar.suffix == ".gz" else open
        with opener(sidecar, "rt", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                sample = json.loads(line)
                for camera in ("A", "B"):
                    for track in (sample.get("tracks", {}).get(camera, {}).get("tracks") or []):
                        bbox = track.get("face_bbox")
                        track_id = track.get("track_id")
                        if not isinstance(bbox, list) or len(bbox) != 4 or track_id is None:
                            continue
                        face_side = min(float(bbox[2]) - float(bbox[0]),
                                        float(bbox[3]) - float(bbox[1]))
                        if face_side <= 0:
                            continue
                        pad = str(track.get("pad_status") or "unavailable")
                        raw_quality = track.get("face_quality_score")
                        quality = float(raw_quality) if isinstance(raw_quality, (int, float)) else None
                        if quality is not None and not np.isfinite(quality):
                            quality = None
                        # Rank large usable faces, with live PAD and available
                        # quality evidence. This selects review moments, not IDs.
                        rank = (pad == "live", quality is not None,
                                -1.0 if quality is None else quality, face_side)
                        key = (camera, int(track_id))
                        prior = best_by_track.get(key)
                        if prior is not None and rank <= prior["rank"]:
                            continue
                        best_by_track[key] = {
                            "rank": rank,
                            "session": directory.name,
                            "camera": camera,
                            "track_id": int(track_id),
                            "sample_index": int(sample["sample_index"]),
                            "face_side_px": round(face_side, 1),
                            "quality_score": quality,
                            "pad_status": pad,
                            "pose_direction": str(track.get("pose_direction") or "unknown"),
                            "automatic_recognition_status": str(track.get("decision_status") or "unknown"),
                        }
        selected = sorted(best_by_track.values(), key=lambda x: x["rank"], reverse=True)[:per_session]
        for row in selected:
            row.pop("rank")
        candidates.extend(selected)
    return {
        "candidate_moments": candidates,
        "caution": "Review hints only, not verified distinct people or cross-visit identity truth. Inspect source footage before assigning independent labels.",
    }


def reviewed_identity_candidates(recording_root: Path, review_root: Path) -> dict[str, Any]:
    """Find cross-day review targets without exposing identity labels.

    Passage truth decides which camera-track fragments belong to one reviewed
    crossing. Recognition output is then used only to nominate an enrolled
    identity for that exact event. It does not become evaluation truth.
    """
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    conflicts: list[dict[str, Any]] = []
    reviewed_events = 0
    mapped_events = 0

    for truth_path in sorted(review_root.glob("*/frozen_truth.json")):
        session_id = truth_path.parent.name
        session = recording_root / session_id
        sidecar = next(iter(sorted(session.glob("samples.jsonl*"))), None)
        if sidecar is None:
            continue
        truth = json.loads(truth_path.read_text(encoding="utf-8"))
        events = truth.get("events") or []
        windows: dict[tuple[str, int], list[tuple[int, int, int]]] = defaultdict(list)
        event_track_refs: list[list[dict[str, Any]]] = [[] for _ in events]
        for event_index, event in enumerate(events):
            review_timing = (event.get("details") or {}).get("review_timing") or {}
            reviewed_start = review_timing.get("source_start_frame")
            reviewed_end = review_timing.get("source_end_frame")
            reviewed_start = None if reviewed_start is None else int(reviewed_start)
            reviewed_end = None if reviewed_end is None else int(reviewed_end)
            for fragment in (event.get("details") or {}).get("track_fragments") or []:
                camera = "A" if fragment.get("camera") == "inside" else "B"
                if (
                    fragment.get("track_id") is None
                    or fragment.get("start_frame") is None
                    or fragment.get("end_frame") is None
                ):
                    continue
                track_id = int(fragment["track_id"])
                track_start_frame = int(fragment["start_frame"])
                track_end_frame = int(fragment["end_frame"])
                start_frame = (
                    track_start_frame
                    if reviewed_start is None
                    else max(track_start_frame, reviewed_start)
                )
                end_frame = (
                    track_end_frame
                    if reviewed_end is None
                    else min(track_end_frame, reviewed_end)
                )
                if end_frame < start_frame:
                    continue
                windows[(camera, track_id)].append((event_index, start_frame, end_frame))
                event_track_refs[event_index].append({
                    "camera": camera,
                    "track_id": track_id,
                    "start_frame": start_frame,
                    "end_frame": end_frame,
                    "track_start_frame": track_start_frame,
                    "track_end_frame": track_end_frame,
                })
        if not windows:
            continue

        evidence: list[Counter[str]] = [Counter() for _ in events]
        accepted_scores: list[dict[str, list[float]]] = [defaultdict(list) for _ in events]
        opener = gzip.open if sidecar.suffix == ".gz" else open
        with opener(sidecar, "rt", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                sample_index = row.get("sample_index")
                if sample_index is None:
                    continue
                sample_index = int(sample_index)
                for camera in ("A", "B"):
                    for track in (row.get("tracks", {}).get(camera, {}).get("tracks") or []):
                        if track.get("track_id") is None:
                            continue
                        key = (camera, int(track["track_id"]))
                        track_windows = windows.get(key)
                        if not track_windows or track.get("decision_status") != "accepted":
                            continue
                        label = str(track.get("decision_label") or "").strip()
                        if label:
                            for event_index, start_frame, end_frame in track_windows:
                                # Passage review frames refer to the saved-media
                                # / sidecar sample timebase, not the camera's
                                # long-running source frame_index.
                                if start_frame <= sample_index <= end_frame:
                                    evidence[event_index][label] += 1
                                    raw_score = track.get("decision_score")
                                    if raw_score is None:
                                        raw_score = track.get("candidate_score")
                                    if isinstance(raw_score, (int, float)) and np.isfinite(float(raw_score)):
                                        accepted_scores[event_index][label].append(float(raw_score))

        for event_index, event in enumerate(events):
            reviewed_events += 1
            event_evidence = evidence[event_index]
            track_refs = event_track_refs[event_index]
            if len(event_evidence) == 1:
                label, accepted_rows = event_evidence.most_common(1)[0]
                pseudonym = hashlib.sha256(label.encode("utf-8")).hexdigest()[:12]
                mapped_events += 1
                grouped[pseudonym].append({
                    "session": session_id,
                    "date": session_id[:8],
                    "event_id": event.get("event_id"),
                    "direction": event.get("direction"),
                    "start_seconds": event.get("start_seconds"),
                    "end_seconds": event.get("end_seconds"),
                    "accepted_track_rows": int(accepted_rows),
                    "accepted_live_score": _quantiles(accepted_scores[event_index].get(label, [])),
                    "track_refs": track_refs,
                })
            elif len(event_evidence) > 1:
                conflicts.append({
                    "session": session_id,
                    "event_id": event.get("event_id"),
                    "candidate_count": len(event_evidence),
                    "track_refs": track_refs,
                })

    cross_day = []
    for pseudonym, events in grouped.items():
        days = sorted({str(event["date"]) for event in events})
        if len(days) < 2:
            continue
        cross_day.append({
            "candidate_id": pseudonym,
            "days": days,
            "events": sorted(events, key=lambda row: (str(row["date"]), str(row["session"]), str(row["event_id"]))),
        })
    cross_day.sort(key=lambda row: (-len(row["days"]), row["candidate_id"]))
    return {
        "reviewed_events_with_recording_sidecars": reviewed_events,
        "events_with_one_event_specific_accepted_identity": mapped_events,
        "events_with_conflicting_accepted_identities": len(conflicts),
        "cross_day_candidate_count": len(cross_day),
        "cross_day_candidates": cross_day,
        "conflicts": conflicts,
        "caution": (
            "Recognition labels only nominate human review targets. They are not independent identity truth and must not be used as evaluation labels without separate verification. "
            "accepted_live_score summarizes cached recorder rows inside one reviewed encounter; repeated rows are not independent face samples."
        ),
    }


def known_visit_candidates(root: Path) -> dict[str, Any]:
    """Rank multi-day accepted live-PAD identity tracks for human review.

    Automatic enrolled labels are pseudonymized and used only as search hints.
    Repeated recorder rows are collapsed into one camera-track encounter, so a
    cached accepted decision cannot masquerade as many independent samples.
    """
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    sessions_seen = 0
    sessions_scanned = 0
    accepted_rows = 0
    live_rows = 0

    for directory in sorted(root.iterdir()):
        if not directory.is_dir():
            continue
        sessions_seen += 1
        manifest_path = directory / "manifest.json"
        manifest: dict[str, Any] = {}
        if manifest_path.is_file():
            try:
                raw = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    manifest = raw
            except (OSError, json.JSONDecodeError, TypeError):
                manifest = {}
        review_summary = manifest.get("review_summary")
        if isinstance(review_summary, dict):
            known_count = int(review_summary.get("known_count") or 0)
            known_labels = review_summary.get("known_labels") or []
            if known_count <= 0 and not known_labels:
                continue

        sidecar = next(iter(sorted(directory.glob("samples.jsonl*"))), None)
        if sidecar is None:
            continue
        sessions_scanned += 1
        by_track: dict[tuple[str, int, str], dict[str, Any]] = {}
        opener = gzip.open if sidecar.suffix == ".gz" else open
        with opener(sidecar, "rt", encoding="utf-8") as stream:
            for order, line in enumerate(stream):
                if not line.strip():
                    continue
                sample = json.loads(line)
                sample_index = int(sample.get("sample_index", order))
                for camera in ("A", "B"):
                    tracks = sample.get("tracks", {}).get(camera, {}).get("tracks") or []
                    for track in tracks:
                        if track.get("decision_status") != "accepted":
                            continue
                        label = str(track.get("decision_label") or "").strip()
                        track_id = track.get("track_id")
                        if not label or not isinstance(track_id, int):
                            continue
                        accepted_rows += 1
                        if str(track.get("pad_status") or "") != "live":
                            continue
                        live_rows += 1
                        key = (camera, int(track_id), label)
                        item = by_track.setdefault(key, {
                            "camera": camera,
                            "track_id": int(track_id),
                            "first_sample": sample_index,
                            "last_sample": sample_index,
                            "scores": [],
                            "match_frames": set(),
                            "pose_directions": set(),
                            "face_sides": [],
                        })
                        item["first_sample"] = min(int(item["first_sample"]), sample_index)
                        item["last_sample"] = max(int(item["last_sample"]), sample_index)
                        score = track.get("decision_score")
                        if score is None:
                            score = track.get("candidate_score")
                        if isinstance(score, (int, float)) and np.isfinite(float(score)):
                            item["scores"].append(float(score))
                        match_frame = track.get("match_frame_index")
                        if isinstance(match_frame, int):
                            item["match_frames"].add(int(match_frame))
                        pose = str(track.get("pose_direction") or "").strip()
                        if pose:
                            item["pose_directions"].add(pose)
                        bbox = track.get("face_bbox")
                        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                            side = min(
                                float(bbox[2]) - float(bbox[0]),
                                float(bbox[3]) - float(bbox[1]),
                            )
                            if side > 0:
                                item["face_sides"].append(side)

        day = directory.name[:8]
        for (_camera, _track_id, label), item in by_track.items():
            candidate_id = hashlib.sha256(label.encode("utf-8")).hexdigest()[:8]
            grouped[candidate_id][day].append({
                "session": directory.name,
                "camera": item["camera"],
                "track_id": item["track_id"],
                "first_sample": item["first_sample"],
                "last_sample": item["last_sample"],
                "accepted_live_score": _quantiles(item["scores"]),
                "unique_match_frames": len(item["match_frames"]),
                "pose_directions": sorted(item["pose_directions"]),
                "face_side_px": _quantiles(item["face_sides"]),
            })

    candidates: list[dict[str, Any]] = []
    for candidate_id, days in grouped.items():
        if len(days) < 2:
            continue
        visits = [
            visit
            for day in sorted(days)
            for visit in sorted(
                days[day],
                key=lambda row: (
                    str(row["session"]),
                    str(row["camera"]),
                    int(row["track_id"]),
                ),
            )
        ]
        candidates.append({
            "candidate_id": candidate_id,
            "days": sorted(days),
            "camera_track_encounters": len(visits),
            "visits": visits,
        })
    candidates.sort(
        key=lambda row: (
            -len(row["days"]),
            -int(row["camera_track_encounters"]),
            str(row["candidate_id"]),
        )
    )
    return {
        "sessions_seen": sessions_seen,
        "sessions_scanned_for_known_evidence": sessions_scanned,
        "accepted_identity_rows": accepted_rows,
        "accepted_live_pad_rows": live_rows,
        "multi_day_candidate_count": len(candidates),
        "candidates": candidates,
        "caution": (
            "Candidate-search hints only. Automatic recognition labels are not independent identity truth; "
            "human review must decide whether visits are the same person before evaluation uses them."
        ),
    }


def _bbox_iou(left: Any, right: Any) -> float:
    if not (
        isinstance(left, (list, tuple))
        and isinstance(right, (list, tuple))
        and len(left) == 4
        and len(right) == 4
    ):
        return 0.0
    lx1, ly1, lx2, ly2 = (float(value) for value in left)
    rx1, ry1, rx2, ry2 = (float(value) for value in right)
    ix1, iy1 = max(lx1, rx1), max(ly1, ry1)
    ix2, iy2 = min(lx2, rx2), min(ly2, ry2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    left_area = max(0.0, lx2 - lx1) * max(0.0, ly2 - ly1)
    right_area = max(0.0, rx2 - rx1) * max(0.0, ry2 - ry1)
    union = left_area + right_area - intersection
    return 0.0 if union <= 0.0 else intersection / union


def runtime_risk_diagnostics(
    root: Path,
    *,
    date_prefixes: tuple[str, ...] = (),
    thresholds: tuple[float, ...] = (0.2, 0.3, 0.4, 0.42, 0.5, 0.6),
    policy_margin: float = 0.06,
    collision_min_score: float = 0.3,
    collision_max_iou: float = 0.2,
) -> dict[str, Any]:
    """Measure live gallery pressure from recorded production decisions.

    Candidate labels are never emitted. A distinct face result is keyed by the
    source ``match_frame_index`` so cached decisions repeated over many recorder
    rows do not masquerade as independent evidence.
    """
    sessions = 0
    sidecars = 0
    track_rows = 0
    candidate_rows = 0
    candidate_rows_without_match_frame = 0
    candidate_rows_by_camera: Counter[str] = Counter()
    distinct_tracks: set[tuple[str, str, int]] = set()
    unique_matches: dict[tuple[str, str, int, int], dict[str, Any]] = {}
    track_candidate_labels: dict[tuple[str, str, int], set[str]] = defaultdict(set)
    collision_pairs: dict[tuple[str, str, int, int, str], dict[str, Any]] = {}
    accepted_collision_pairs: set[tuple[str, str, int, int, str]] = set()

    for directory in sorted(root.iterdir()):
        if not directory.is_dir():
            continue
        session_id = directory.name
        if date_prefixes and not any(session_id.startswith(prefix) for prefix in date_prefixes):
            continue
        sessions += 1
        sidecar = next(iter(sorted(directory.glob("samples.jsonl*"))), None)
        if sidecar is None:
            continue
        sidecars += 1
        opener = gzip.open if sidecar.suffix == ".gz" else open
        with opener(sidecar, "rt", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                sample = json.loads(line)
                sample_index = int(sample.get("sample_index", 0))
                for camera in ("A", "B"):
                    tracks = sample.get("tracks", {}).get(camera, {}).get("tracks") or []
                    scored_tracks: list[dict[str, Any]] = []
                    for track in tracks:
                        track_rows += 1
                        if track.get("track_id") is None:
                            continue
                        track_id = int(track["track_id"])
                        track_key = (session_id, camera, track_id)
                        distinct_tracks.add(track_key)
                        score = track.get("candidate_score")
                        label = str(track.get("candidate_label") or "").strip()
                        if score is None or not label:
                            continue
                        candidate_rows += 1
                        candidate_rows_by_camera[camera] += 1
                        score = float(score)
                        margin = track.get("candidate_margin")
                        margin = None if margin is None else float(margin)
                        match_frame = track.get("match_frame_index")
                        if match_frame is None:
                            candidate_rows_without_match_frame += 1
                        else:
                            match_key = (session_id, camera, track_id, int(match_frame))
                            face_age = track.get("face_age_frames")
                            face_age = (
                                None
                                if not isinstance(face_age, (int, float))
                                else float(face_age)
                            )
                            face_bbox = track.get("face_bbox")
                            face_side = None
                            if isinstance(face_bbox, (list, tuple)) and len(face_bbox) == 4:
                                side = min(
                                    float(face_bbox[2]) - float(face_bbox[0]),
                                    float(face_bbox[3]) - float(face_bbox[1]),
                                )
                                if side > 0:
                                    face_side = side
                            match_value = {
                                "score": score,
                                "margin": margin,
                                "status": str(track.get("decision_status") or "unknown"),
                                "pad_status": str(track.get("pad_status") or "unavailable"),
                                "label": label,
                                "face_side_px": face_side,
                                "face_age_frames": face_age,
                                "face_blur_score": track.get("face_blur_score"),
                                "face_brightness_score": track.get("face_brightness_score"),
                                "pad_live_score": track.get("pad_live_score"),
                                "pad_spoof_score": track.get("pad_spoof_score"),
                                "pose_direction": str(track.get("pose_direction") or "unknown"),
                            }
                            prior = unique_matches.get(match_key)
                            prior_age = None if prior is None else prior.get("face_age_frames")
                            if (
                                prior is None
                                or (
                                    face_age is not None
                                    and (prior_age is None or face_age < float(prior_age))
                                )
                            ):
                                # A cached result can repeat over many recorder
                                # rows. Keep the row closest to the actual face
                                # match so age/quality diagnostics are not biased
                                # toward the last stale repetition.
                                unique_matches[match_key] = match_value
                            track_candidate_labels[track_key].add(label)
                        scored_tracks.append({
                            "track_id": track_id,
                            "label": label,
                            "score": score,
                            "status": str(track.get("decision_status") or "unknown"),
                            "bbox": track.get("bbox"),
                        })

                    for left_index, left in enumerate(scored_tracks):
                        for right in scored_tracks[left_index + 1:]:
                            if left["label"] != right["label"]:
                                continue
                            iou = _bbox_iou(left["bbox"], right["bbox"])
                            if iou > collision_max_iou:
                                continue
                            first, second = sorted((int(left["track_id"]), int(right["track_id"])))
                            pair_key = (session_id, camera, first, second, left["label"])
                            if left["status"] == "accepted" and right["status"] == "accepted":
                                accepted_collision_pairs.add(pair_key)
                            minimum_score = min(float(left["score"]), float(right["score"]))
                            if minimum_score < collision_min_score:
                                continue
                            prior = collision_pairs.get(pair_key)
                            if prior is None or minimum_score > prior["minimum_score"]:
                                collision_pairs[pair_key] = {
                                    "session": session_id,
                                    "sample_index": sample_index,
                                    "camera": camera,
                                    "track_ids": [first, second],
                                    "minimum_score": round(minimum_score, 4),
                                    "iou": round(iou, 4),
                                    "both_accepted": left["status"] == "accepted" and right["status"] == "accepted",
                                }

    matches = list(unique_matches.values())
    scores = [float(match["score"]) for match in matches]
    margins = [float(match["margin"]) for match in matches if match["margin"] is not None]
    pad = Counter(str(match["pad_status"]) for match in matches)
    statuses = Counter(str(match["status"]) for match in matches)
    threshold_counts = {
        f"at_least_{threshold:.2f}": sum(score >= threshold for score in scores)
        for threshold in thresholds
    }
    policy_ready = sum(
        float(match["score"]) >= 0.5
        and match["margin"] is not None
        and float(match["margin"]) >= policy_margin
        for match in matches
    )
    unstable_tracks = sum(len(labels) > 1 for labels in track_candidate_labels.values())
    collisions = sorted(
        collision_pairs.values(),
        key=lambda row: (-float(row["minimum_score"]), str(row["session"]), int(row["sample_index"])),
    )
    per_camera: dict[str, dict[str, Any]] = {}
    for camera in ("A", "B"):
        camera_matches = [
            value
            for key, value in unique_matches.items()
            if key[1] == camera
        ]
        camera_scores = [float(match["score"]) for match in camera_matches]
        camera_face_sides = [
            float(match["face_side_px"])
            for match in camera_matches
            if match.get("face_side_px") is not None
        ]
        camera_face_ages = [
            float(match["face_age_frames"])
            for match in camera_matches
            if match.get("face_age_frames") is not None
        ]
        camera_blur = [
            float(match["face_blur_score"])
            for match in camera_matches
            if isinstance(match.get("face_blur_score"), (int, float))
        ]
        camera_brightness = [
            float(match["face_brightness_score"])
            for match in camera_matches
            if isinstance(match.get("face_brightness_score"), (int, float))
        ]
        camera_pad_live = [
            float(match["pad_live_score"])
            for match in camera_matches
            if isinstance(match.get("pad_live_score"), (int, float))
        ]
        camera_pad_spoof = [
            float(match["pad_spoof_score"])
            for match in camera_matches
            if isinstance(match.get("pad_spoof_score"), (int, float))
        ]
        camera_pad = Counter(str(match["pad_status"]) for match in camera_matches)
        camera_status = Counter(str(match["status"]) for match in camera_matches)
        camera_pose = Counter(str(match["pose_direction"]) for match in camera_matches)
        per_camera[camera] = {
            "distinct_session_tracks": sum(
                track_camera == camera
                for _session, track_camera, _track_id in distinct_tracks
            ),
            "candidate_rows": int(candidate_rows_by_camera[camera]),
            "unique_face_match_results": len(camera_matches),
            "candidate_score": _quantiles(camera_scores),
            "face_side_px": _quantiles(camera_face_sides),
            "face_age_frames": _quantiles(camera_face_ages),
            "face_blur_score": _quantiles(camera_blur),
            "face_brightness_score": _quantiles(camera_brightness),
            "pad_live_score": _quantiles(camera_pad_live),
            "pad_spoof_score": _quantiles(camera_pad_spoof),
            "pose_direction_counts": dict(sorted(camera_pose.items())),
            "match_result_status": dict(sorted(camera_status.items())),
            "match_result_pad_status": dict(sorted(camera_pad.items())),
        }
    return {
        "date_prefixes": list(date_prefixes),
        "sessions_considered": sessions,
        "sessions_with_sidecars": sidecars,
        "track_rows": track_rows,
        "distinct_session_camera_tracks": len(distinct_tracks),
        "candidate_rows": candidate_rows,
        "candidate_rows_without_match_frame": candidate_rows_without_match_frame,
        "unique_face_match_results": len(matches),
        "candidate_score": _quantiles(scores),
        "candidate_margin": _quantiles(margins),
        "candidate_score_counts": threshold_counts,
        "match_results_meeting_0_50_and_margin": policy_ready,
        "match_result_status": dict(sorted(statuses.items())),
        "match_result_pad_status": dict(sorted(pad.items())),
        "per_camera": per_camera,
        "tracks_with_multiple_candidate_labels": unstable_tracks,
        "same_candidate_low_overlap_track_pairs_at_0_30": len(collisions),
        "simultaneous_low_overlap_pairs_both_accepted_same_identity": len(accepted_collision_pairs),
        "collision_review_candidates": collisions[:20],
        "caution": (
            "These are production score/stability diagnostics, not identity ground truth. "
            "A non-accepted track is not automatically an unknown person, and tracker fragmentation can create duplicate boxes."
        ),
    }


def shadow_gallery_diagnostics(path: Path) -> dict[str, Any]:
    """Summarize passive full-resolution evidence without exposing vectors/names."""
    if not path.exists():
        return {"available": False, "observations": 0}
    with sqlite3.connect(path) as database:
        columns = {
            str(row[1])
            for row in database.execute("PRAGMA table_info(observations)").fetchall()
        }
        required = {
            "run_id", "slot_id", "track_id", "backend_id", "embedding",
            "embedding_dim", "embedding_norm", "pad_status", "decision_status",
            "decision_label", "best_score", "face_bbox_json", "association_ambiguous",
        }
        if not required.issubset(columns):
            raise ValueError("shadow gallery database does not match the expected observation schema")
        total = int(database.execute("SELECT COUNT(*) FROM observations").fetchone()[0])
        backend_counts = dict(database.execute(
            "SELECT backend_id, COUNT(*) FROM observations GROUP BY backend_id ORDER BY backend_id"
        ).fetchall())
        decision_counts = dict(database.execute(
            "SELECT decision_status, COUNT(*) FROM observations GROUP BY decision_status ORDER BY decision_status"
        ).fetchall())
        pad_counts = dict(database.execute(
            "SELECT pad_status, COUNT(*) FROM observations GROUP BY pad_status ORDER BY pad_status"
        ).fetchall())
        epoch_aware = "track_epoch_frame_index" in columns
        if epoch_aware:
            distinct_tracks = int(database.execute(
                "SELECT COUNT(*) FROM ("
                "SELECT DISTINCT run_id, slot_id, track_id, track_epoch_frame_index "
                "FROM observations)"
            ).fetchone()[0])
        else:
            distinct_tracks = int(database.execute(
                "SELECT COUNT(*) FROM (SELECT DISTINCT run_id, slot_id, track_id FROM observations)"
            ).fetchone()[0])
        distinct_runs = int(database.execute("SELECT COUNT(DISTINCT run_id) FROM observations").fetchone()[0])
        distinct_named = int(database.execute(
            "SELECT COUNT(DISTINCT decision_label) FROM observations "
            "WHERE decision_label IS NOT NULL AND TRIM(decision_label) != ''"
        ).fetchone()[0])
        ambiguous = int(database.execute(
            "SELECT COUNT(*) FROM observations WHERE association_ambiguous != 0"
        ).fetchone()[0])
        score_rows = database.execute(
            "SELECT decision_status, best_score, embedding_norm, face_bbox_json, embedding_dim, LENGTH(embedding) "
            "FROM observations"
        ).fetchall()

    by_status_scores: dict[str, list[float]] = defaultdict(list)
    norms: list[float] = []
    face_sides: list[float] = []
    malformed_vectors = 0
    for status, score, norm, face_bbox_json, dimension, byte_count in score_rows:
        if score is not None:
            by_status_scores[str(status or "unknown")].append(float(score))
        if norm is not None:
            norms.append(float(norm))
        if int(byte_count or 0) != int(dimension or 0) * 4:
            malformed_vectors += 1
        try:
            bbox = json.loads(face_bbox_json)
        except (TypeError, ValueError, json.JSONDecodeError):
            bbox = None
        if isinstance(bbox, list) and len(bbox) == 4:
            face_sides.append(float(min(float(bbox[2]) - float(bbox[0]), float(bbox[3]) - float(bbox[1]))))
    return {
        "available": True,
        "observations": total,
        "database_bytes": path.stat().st_size,
        "runs": distinct_runs,
        "camera_track_encounters": distinct_tracks,
        "track_epoch_aware": epoch_aware,
        "distinct_accepted_labels": distinct_named,
        "backend_counts": backend_counts,
        "decision_status_counts": decision_counts,
        "pad_status_counts": pad_counts,
        "association_ambiguous_observations": ambiguous,
        "embedding_norm": _quantiles(norms),
        "face_side_px": _quantiles(face_sides),
        "best_score_by_decision": {
            status: _quantiles(values)
            for status, values in sorted(by_status_scores.items())
        },
        "malformed_vector_rows": malformed_vectors,
        "privacy": "Aggregate only: no identity labels, embeddings, or face pixels are returned.",
    }


def ranked_anchor_scores(
    probes: np.ndarray, anchors: dict[str, np.ndarray]
) -> list[tuple[str, float]]:
    """Rank against frozen references, never against accepted probe updates.

    A median over a probe encounter limits a single lucky/high-scoring frame;
    it does not establish independence between adjacent frames.
    """
    if not len(probes):
        return []
    return sorted(
        (
            (person, float(np.median((probes @ reference.T).max(axis=1))))
            for person, reference in anchors.items()
        ),
        key=lambda item: item[1],
        reverse=True,
    )


@dataclass(frozen=True, slots=True)
class _StableProfile:
    profile_id: str
    birth_encounter_id: str
    anchors: np.ndarray


def simulate_stable_gallery(
    encounters: list[tuple[str, np.ndarray]],
    *,
    accept_threshold: float,
    review_threshold: float,
    margin: float,
) -> dict[str, Any]:
    """Simulate the minimum no-chaining provisional-gallery policy.

    Each new profile freezes the vectors from its birth encounter. Later
    encounters may associate with that profile, but never become anchors and
    never cause profile-to-profile merges. A near/ambiguous observation is
    abstained instead of creating a competing profile beside a plausible one.

    Thresholds are experiment inputs, not production defaults.
    """
    if not -1.0 <= review_threshold <= accept_threshold <= 1.0:
        raise ValueError("expected -1 <= review_threshold <= accept_threshold <= 1")
    if margin < 0.0:
        raise ValueError("margin must be non-negative")

    profiles: list[_StableProfile] = []
    actions: list[dict[str, Any]] = []
    dimension: int | None = None
    for encounter_id, raw_vectors in encounters:
        vectors = np.asarray(raw_vectors, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        if vectors.ndim != 2 or not len(vectors):
            raise ValueError("each encounter needs at least one embedding")
        normalized = np.stack([
            _unit(row, dimension=dimension)
            for row in vectors
        ])
        if dimension is None:
            dimension = int(normalized.shape[1])

        if not profiles:
            anchors = normalized.copy()
            anchors.setflags(write=False)
            profile = _StableProfile("P1", str(encounter_id), anchors)
            profiles.append(profile)
            actions.append({
                "encounter_id": str(encounter_id),
                "action": "new_profile",
                "profile_id": profile.profile_id,
                "best_score": None,
                "runner_up_score": None,
                "margin": None,
            })
            continue

        scores = ranked_anchor_scores(
            normalized,
            {profile.profile_id: profile.anchors for profile in profiles},
        )
        best_profile, best_score = scores[0]
        runner_up_score = None if len(scores) < 2 else float(scores[1][1])
        score_margin = None if runner_up_score is None else float(best_score - runner_up_score)
        separated = score_margin is None or score_margin >= margin

        if best_score >= accept_threshold and separated:
            action = "associate"
            selected_profile = best_profile
        elif best_score >= review_threshold:
            action = "abstain"
            selected_profile = None
        else:
            anchors = normalized.copy()
            anchors.setflags(write=False)
            selected_profile = f"P{len(profiles) + 1}"
            profiles.append(
                _StableProfile(selected_profile, str(encounter_id), anchors)
            )
            action = "new_profile"

        actions.append({
            "encounter_id": str(encounter_id),
            "action": action,
            "profile_id": selected_profile,
            "best_profile_id": best_profile,
            "best_score": round(float(best_score), 6),
            "runner_up_score": (
                None if runner_up_score is None else round(runner_up_score, 6)
            ),
            "margin": None if score_margin is None else round(score_margin, 6),
        })

    return {
        "profiles": [
            {
                "profile_id": profile.profile_id,
                "birth_encounter_id": profile.birth_encounter_id,
                "anchor_count": int(len(profile.anchors)),
            }
            for profile in profiles
        ],
        "actions": actions,
        "policy": {
            "accept_threshold": accept_threshold,
            "review_threshold": review_threshold,
            "margin": margin,
            "later_observations_become_anchors": False,
            "automatic_profile_merge": False,
        },
    }


def reviewed_provisional_store_diagnostics(path: Path) -> dict[str, Any]:
    """Measure human-reviewed provisional pairs from the durable review DB.

    The review database is opened SQLite read-only. Final profile membership
    supplies positive same-person labels; final cannot-link edges supply
    reviewed negative labels. Only aggregate score distributions are returned.
    """
    source = Path(path)
    if not source.is_file():
        return {
            "available": False,
            "saved_encounters": 0,
            "positive_pairs": 0,
            "negative_pairs": 0,
            "reason": "durable provisional review database does not exist",
        }
    database = sqlite3.connect(
        f"{source.resolve().as_uri()}?mode=ro",
        uri=True,
        timeout=2.0,
    )
    database.row_factory = sqlite3.Row
    try:
        tables = {
            str(row[0])
            for row in database.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        required = {"saved_encounters", "review_actions"}
        if not required.issubset(tables):
            raise ValueError("provisional review database does not match the expected schema")
        saved_rows = database.execute(
            "SELECT encounter_id,backend_id,anchor_count,embedding_dim,anchors "
            "FROM saved_encounters ORDER BY encounter_id"
        ).fetchall()
        action_rows = database.execute(
            "SELECT sequence,action,encounter_id,other_encounter_id "
            "FROM review_actions ORDER BY sequence"
        ).fetchall()
    finally:
        database.close()

    anchors: dict[str, dict[str, Any]] = {}
    backend_counts = Counter()
    for row in saved_rows:
        encounter_id = str(row["encounter_id"])
        backend = str(row["backend_id"])
        count = int(row["anchor_count"])
        dimension = int(row["embedding_dim"])
        flat = np.frombuffer(row["anchors"], dtype="<f4").copy()
        if count < 1 or dimension < 1 or flat.size != count * dimension:
            raise ValueError("saved encounter anchor payload is malformed")
        matrix = flat.reshape(count, dimension)
        normalized = np.stack([_unit(vector, dimension=dimension) for vector in matrix])
        anchors[encounter_id] = {
            "backend": backend,
            "anchor_count": count,
            "dimension": dimension,
            "anchors": normalized,
        }
        backend_counts[backend] += 1

    profiles: dict[str, set[str]] = {
        encounter_id: {encounter_id}
        for encounter_id in anchors
    }
    profile_of = {encounter_id: encounter_id for encounter_id in anchors}
    cannot_link: set[frozenset[str]] = set()
    replay = Counter()

    def conflicts(encounter_id: str, target_profile: str) -> bool:
        return any(
            frozenset((encounter_id, other)) in cannot_link
            for other in profiles[target_profile]
            if other != encounter_id
        )

    for row in action_rows:
        action = str(row["action"])
        first = str(row["encounter_id"])
        second = None if row["other_encounter_id"] is None else str(row["other_encounter_id"])
        required_ids = [first] + ([] if second is None else [second])
        if any(encounter_id not in anchors for encounter_id in required_ids):
            replay["stale"] += 1
            continue
        if action == "link":
            assert second is not None
            target = profile_of[second]
            current = profile_of[first]
            if current == target:
                replay["noop"] += 1
                replay["applied"] += 1
                continue
            if conflicts(first, target):
                replay["invalid"] += 1
                continue
            profiles[current].remove(first)
            if not profiles[current]:
                del profiles[current]
            profiles[target].add(first)
            profile_of[first] = target
        elif action == "split":
            current = profile_of[first]
            if len(profiles[current]) == 1:
                replay["noop"] += 1
                replay["applied"] += 1
                continue
            profiles[current].remove(first)
            target = f"split:{int(row['sequence'])}:{first}"
            profiles[target] = {first}
            profile_of[first] = target
        elif action == "cannot_link":
            assert second is not None
            if profile_of[first] == profile_of[second]:
                replay["invalid"] += 1
                continue
            cannot_link.add(frozenset((first, second)))
        elif action == "allow_link":
            assert second is not None
            cannot_link.discard(frozenset((first, second)))
        elif action == "trust":
            # Trust selection does not change human same/different labels.
            pass
        else:
            replay["invalid"] += 1
            continue
        replay["applied"] += 1

    positive_pairs = {
        frozenset(pair)
        for members in profiles.values()
        for pair in combinations(sorted(members), 2)
    }
    negative_pairs = {
        pair for pair in cannot_link
        if len(pair) == 2 and all(encounter_id in anchors for encounter_id in pair)
    }
    invariant_conflicts = positive_pairs & negative_pairs

    def pair_score(pair: frozenset[str]) -> float | None:
        first_id, second_id = sorted(pair)
        first = anchors[first_id]
        second = anchors[second_id]
        if (
            first["backend"] != second["backend"]
            or first["dimension"] != second["dimension"]
            or first["anchor_count"] != second["anchor_count"]
        ):
            return None
        a = first["anchors"]
        b = second["anchors"]
        forward = float(np.median(np.max(a @ b.T, axis=1)))
        reverse = float(np.median(np.max(b @ a.T, axis=1)))
        return min(forward, reverse)

    positive_scores: list[float] = []
    negative_scores: list[float] = []
    skipped_unequal = 0
    for pair, target in (
        *((pair, positive_scores) for pair in sorted(positive_pairs, key=lambda value: sorted(value))),
        *((pair, negative_scores) for pair in sorted(negative_pairs, key=lambda value: sorted(value))),
    ):
        score = pair_score(pair)
        if score is None:
            skipped_unequal += 1
        else:
            target.append(score)

    observed_gap = None
    score_overlap = None
    if positive_scores and negative_scores:
        observed_gap = min(positive_scores) - max(negative_scores)
        score_overlap = observed_gap <= 0.0

    return {
        "available": True,
        "saved_encounters": len(anchors),
        "backend_counts": dict(sorted(backend_counts.items())),
        "final_profiles": len(profiles),
        "multi_encounter_profiles": sum(len(members) > 1 for members in profiles.values()),
        "positive_pairs": len(positive_pairs),
        "negative_pairs": len(negative_pairs),
        "positive_score": _quantiles(positive_scores),
        "negative_score": _quantiles(negative_scores),
        "unscored_unequal_budget_or_backend_pairs": skipped_unequal,
        "review_invariant_conflicts": len(invariant_conflicts),
        "action_replay": {
            "actions": len(action_rows),
            "applied": replay["applied"],
            "noop": replay["noop"],
            "stale": replay["stale"],
            "invalid": replay["invalid"],
        },
        "observed_min_positive_minus_max_negative": (
            None if observed_gap is None else round(float(observed_gap), 4)
        ),
        "observed_score_overlap": score_overlap,
        "automatic_threshold_validated": False,
        "privacy": "Aggregate only: no encounter IDs, identity names, embeddings, or face pixels are returned.",
        "caution": (
            "Human-reviewed durable provisional state only. Pair counts must span enough independent visits "
            "before any threshold or automatic association policy is considered."
        ),
    }


def reviewed_visit_diagnostics(
    path: Path, *, thresholds: tuple[float, ...] = (0.4, 0.5, 0.6, 0.7),
    margins: tuple[float, ...] = (0.06, 0.15),
) -> dict[str, Any]:
    """Evaluate 1:N proposals using independent human-reviewed encounters.

    Input is private JSONL: each line has encounter_id, capture_group_id,
    person_id (a pseudonym), split (reference/probe), reviewed=true, backend,
    and embedding (float vector). Multiple lines may belong to one encounter.
    A capture group (recording/session/day) cannot span reference and probe.
    """
    encounters: dict[str, dict[str, Any]] = {}
    capture_groups: dict[str, str] = {}
    namespace: str | None = None
    dimension: int | None = None
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("reviewed") is not True:
                raise ValueError(f"Line {line_number}: independent human review is required")
            split = record.get("split")
            if split not in {"reference", "probe"}:
                raise ValueError(f"Line {line_number}: expected reference/probe split")
            group_id = record.get("capture_group_id")
            encounter_id = record.get("encounter_id")
            person_id = record.get("person_id")
            backend = record.get("backend")
            if not all(isinstance(value, str) and value.strip() for value in
                       (group_id, encounter_id, person_id, backend)):
                raise ValueError(f"Line {line_number}: missing reviewed encounter/provenance")
            if group_id in capture_groups and capture_groups[group_id] != split:
                raise ValueError("Capture group leakage between references and probes")
            capture_groups[group_id] = split
            if namespace is not None and backend != namespace:
                raise ValueError("Cannot compare different AdaFace model namespaces")
            namespace = backend
            vector = _unit(record.get("embedding"), dimension=dimension)
            dimension = len(vector)
            entry = encounters.setdefault(encounter_id, {
                "split": split, "person": person_id, "group": group_id, "vectors": [],
            })
            if (entry["split"], entry["person"], entry["group"]) != (split, person_id, group_id):
                raise ValueError("One encounter must identify one reviewed person and capture group")
            entry["vectors"].append(vector)

    anchor_rows: dict[str, list[np.ndarray]] = defaultdict(list)
    probes: list[dict[str, Any]] = []
    for entry in encounters.values():
        if entry["split"] == "reference":
            anchor_rows[entry["person"]].extend(entry["vectors"])
        else:
            probes.append(entry)
    if not anchor_rows or not probes:
        raise ValueError("Evaluation needs both reviewed reference and held-out probe encounters")
    anchors = {person: np.stack(rows) for person, rows in anchor_rows.items()}
    ranked = [(entry["person"], ranked_anchor_scores(np.stack(entry["vectors"]), anchors)) for entry in probes]

    points = []
    for threshold in thresholds:
        for margin in margins:
            counts = Counter()
            for truth, scores in ranked:
                best, score = scores[0]
                lead = score - scores[1][1] if len(scores) > 1 else float("inf")
                accepted = score >= threshold and lead >= margin
                known = truth in anchors
                if not known:
                    counts["unknown_false_identified" if accepted else "unknown_rejected"] += 1
                elif not accepted:
                    counts["known_abstained"] += 1
                elif best == truth:
                    counts["known_correct"] += 1
                else:
                    counts["known_wrong_identity"] += 1
            points.append({
                "threshold": threshold, "margin": margin,
                **{key: counts[key] for key in (
                    "known_correct", "known_wrong_identity", "known_abstained",
                    "unknown_false_identified", "unknown_rejected",
                )},
            })

    return {
        "backend": namespace,
        "reference_identities": len(anchors),
        "reference_encounters": sum(e["split"] == "reference" for e in encounters.values()),
        "held_out_probe_encounters": len(probes),
        "held_out_known_encounters": sum(e["person"] in anchors for e in probes),
        "held_out_nonmember_encounters": sum(e["person"] not in anchors for e in probes),
        "experimental_operating_points": points,
        "caution": "Human-reviewed cross-visit evidence only; no threshold has been validated or promoted to production.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    for name in ("inventory", "review", "registry", "shadow", "visits", "review-store"):
        subcommands.add_parser(name).add_argument("path", type=Path)
    crossday = subcommands.add_parser("crossday")
    crossday.add_argument("path", type=Path, help="recording archive root")
    crossday.add_argument("--reviews", type=Path, required=True, help="canonical Passage review root")
    known_visits = subcommands.add_parser("known-visits")
    known_visits.add_argument("path", type=Path, help="recording archive root")
    runtime = subcommands.add_parser("runtime")
    runtime.add_argument("path", type=Path, help="recording archive root")
    runtime.add_argument(
        "--dates",
        default="",
        help="optional comma-separated session/date prefixes, for example 20261013,20261014",
    )
    args = parser.parse_args()
    if args.command == "inventory":
        result = recording_inventory(args.path)
    elif args.command == "review":
        result = review_candidates(args.path)
    elif args.command == "crossday":
        result = reviewed_identity_candidates(args.path, args.reviews)
    elif args.command == "known-visits":
        result = known_visit_candidates(args.path)
    elif args.command == "shadow":
        result = shadow_gallery_diagnostics(args.path)
    elif args.command == "runtime":
        prefixes = tuple(value.strip() for value in str(args.dates).split(",") if value.strip())
        result = runtime_risk_diagnostics(args.path, date_prefixes=prefixes)
    elif args.command == "registry":
        result = registry_diagnostics(args.path)
    elif args.command == "review-store":
        result = reviewed_provisional_store_diagnostics(args.path)
    else:
        result = reviewed_visit_diagnostics(args.path)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
