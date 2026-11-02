"""Read-only diagnostics for automatically collected face profiles.

No face recognition models are loaded. Recording sidecars establish capture
coverage, not identity truth. Only manually reviewed, visit-separated vectors
may be used to measure cross-visit recognition. The compare command keeps
reference similarity separate from exact operator-confirmed source provenance.

Examples::

    python -m pipeline.recognition.pilot_gallery_eval inventory \
        pipeline/recording/data
    python -m pipeline.recognition.pilot_gallery_eval registry \
        data/runtime/enrollment_registry.json
    python -m pipeline.recognition.pilot_gallery_eval candidates \
        data/runtime/candidate_faces.sqlite3
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
from typing import Any
from datetime import date, datetime, time, timedelta
from itertools import combinations

import numpy as np

from pipeline.runtime.config import load_production_config
from pipeline.attendance.store import read_attendance_events
from pipeline.recognition.candidate_gallery import (
    _capture_rows,
    read_source_confirmations,
    replay_review_topology,
)
from pipeline.recognition.candidate_profiles import (
    CAPTURE_CONTRACT, PROFILE_MATCH_THRESHOLD, PROFILE_MATCH_MARGIN,
    build_candidate_profiles, capture_quality, matching_root, sample_quality, select_capture_ids,
)
from pipeline.recognition.identity import EnrollmentStore
from pipeline.recognition.label_audit import audit_labels
from pipeline.recording.library import SITE_TIME_ZONE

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


def replay_half_enrollment(
    rows: list[dict[str, Any]], initial_references: dict[str, list[np.ndarray]], *,
    minimum_embedding_norm: float | None = 20.0,
    forced_admission: tuple[int, str] | None = None,
) -> tuple[list[dict[str, str]], dict[str, list[int]], list[dict[str, Any]]]:
    """Causal candidate replay over retained sources, not the live person store.

    Initial full-enrollment IDs start with full:. Half IDs use the first source's
    immutable ID. No capture labels or reviewer quality enter this function.
    The optional forced admission is an explicit offline poisoning stress case.
    Full matcher references stay fixed; half references use at most five current
    quality/view representatives. Retained photos do not rename earlier sources.
    """
    if len({(row["backend_id"], row["embedding_dim"]) for row in rows}) > 1:
        raise ValueError("Half-enrollment replay requires one embedding namespace")
    if not rows:
        return [], {}, []
    vectors, references = [], {}
    for person, embeddings in initial_references.items():
        references[person] = list(range(len(vectors), len(vectors) + len(embeddings)))
        vectors.extend(_unit(vector) for vector in embeddings)
    offset = len(vectors)
    vectors.extend(_unit(np.frombuffer(row["embedding"], dtype="<f4")) for row in rows)
    matrix = np.stack(vectors)
    similarities = matrix @ matrix.T
    qualities = [capture_quality(row) for row in rows]
    by_id = {row["capture_id"]: i for i, row in enumerate(rows)}
    retained, bindings, assignments, trace = {}, {}, [], []
    for i, row in enumerate(rows):
        ranked = sorted(((person, float(similarities[offset + i, refs].max()))
                         for person, refs in references.items()), key=lambda item: (-item[1], item[0]))
        best, score = ranked[0] if ranked else (None, -float("inf"))
        margin = score - ranked[1][1] if len(ranked) > 1 else float("inf")
        binding = bindings.get(row["encounter_id"])
        target, reason = None, "quality"
        eligible = qualities[i]["eligible"] and (
            minimum_embedding_norm is None or float(row["embedding_norm"] or 0) >= minimum_embedding_norm)
        if eligible:
            if forced_admission is not None and i == forced_admission[0]:
                target, reason = forced_admission[1], "forced_stress_admission"
            elif score >= PROFILE_MATCH_THRESHOLD and margin >= PROFILE_MATCH_MARGIN:
                if binding is None or best == binding:
                    target, reason = best, "match"
                else:
                    reason = "track_contradiction"
            elif score >= PROFILE_MATCH_THRESHOLD:
                reason = "ambiguous"
            elif binding is not None:
                reason = "track_face_below_floor"
            else:
                target, reason = "half:" + row["capture_id"], "new"
        if target is not None:
            bindings[row["encounter_id"]] = target
            options = retained.get(target, []) + [i]
            kept = select_capture_ids([rows[j] for j in options], maximum=5)
            retained[target] = [by_id[capture] for capture in kept]
            if target.startswith("half:"):
                references[target] = [offset + j for j in retained[target]]
        assignments.append({"item_id": row["capture_id"], "source_sha256": row["face_sha256"],
                            "group_id": target or "unresolved:" + row["capture_id"]})
        trace.append({"capture_id": row["capture_id"], "target": target, "reason": reason,
                      "best": ranked[:2], "scores": ranked})
    return assignments, retained, trace


def _quantiles(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "min": None, "median": None, "max": None}
    return {
        "n": len(values),
        "min": round(min(values), 4),
        "median": round(float(np.median(values)), 4),
        "max": round(max(values), 4),
    }


def _seed_pose_diagnostics(raw: list[np.ndarray], poses: list[list[str]]) -> dict[str, Any]:
    """Compare fixed references with distinct source probes in one namespace."""
    pose_pairs: dict[str, list[float]] = defaultdict(list)
    counts: Counter[str] = Counter()
    for person, vectors in enumerate(raw):
        for first, second in combinations(range(len(vectors)), 2):
            roots = vectors[[first, second]]
            pair_score = float(roots[0] @ roots[1])
            pose_pair = "__".join(sorted((poses[person][first], poses[person][second])))
            pose_pairs[pose_pair].append(pair_score)
            counts["source_seed_pairs"] += 1
            if pair_score < PROFILE_MATCH_THRESHOLD:
                counts["incoherent_seed_pairs"] += 1
                continue
            counts["coherent_seed_pairs"] += 1
            centroid = _unit(roots.mean(axis=0))
            for index, query in enumerate(vectors):
                if index in (first, second):
                    continue
                counts["distinct_held_out_pose_queries"] += 1
                counts["fixed_pair_passes"] += float((roots @ query).min()) >= PROFILE_MATCH_THRESHOLD
                counts["fixed_centroid_passes"] += float(centroid @ query) >= PROFILE_MATCH_THRESHOLD
            for other_person, other in enumerate(raw):
                if other_person == person:
                    continue
                counts["other_person_probes"] += len(other)
                if len(other):
                    counts["fixed_pair_other_person_passes"] += int(np.count_nonzero((other @ roots.T).min(axis=1) >= PROFILE_MATCH_THRESHOLD))
                    counts["fixed_centroid_other_person_passes"] += int(np.count_nonzero(other @ centroid >= PROFILE_MATCH_THRESHOLD))
    return {
        "similarity_threshold": PROFILE_MATCH_THRESHOLD,
        "counts": dict(counts),
        "same_person_pose_similarity": {key: _quantiles(values) for key, values in sorted(pose_pairs.items())},
        "evidence_kind": "same_session_source_pose_holdout",
        "caution": (
            "Seed images and derived templates are excluded from probes. Pose buckets are labels, not measured angles. "
            "Pass counts apply the similarity threshold only; they do not apply a competitor margin or establish "
            "cross-visit accuracy. A fixed centroid broadens the acceptance region at the same threshold. "
            "This diagnostic does not change live references or enrollment."
        ),
    }


def _registry_admission_diagnostics(
    raw: list[np.ndarray], source_ids: list[list[str | None]], poses: list[list[str]],
) -> dict[str, Any]:
    """Exercise the live numerical rule on source-bound, held-out pairs."""
    owners: dict[str, set[int]] = defaultdict(set)
    for person, sources in enumerate(source_ids):
        for source in sources:
            if source:
                owners[source].add(person)
    counts: Counter[str] = Counter()
    abstention_poses: Counter[tuple[str, str]] = Counter()
    distinct: list[np.ndarray] = []
    distinct_poses: list[list[str]] = []
    for vectors, sources, source_poses in zip(raw, source_ids, poses):
        seen: set[str] = set()
        selected = []
        selected_poses = []
        for vector, source, pose in zip(vectors, sources, source_poses):
            if not source:
                counts["unbound_source_rows_excluded"] += 1
            elif len(owners[source]) != 1:
                counts["conflicting_source_rows_excluded"] += 1
            elif source in seen:
                counts["duplicate_source_rows_excluded"] += 1
            else:
                selected.append(vector)
                selected_poses.append(pose)
                seen.add(source)
        distinct.append(np.stack(selected) if selected else np.empty((0, 0)))
        distinct_poses.append(selected_poses)
    pairs = [
        [pair for pair in combinations(range(len(vectors)), 2)
         if float(vectors[pair[0]] @ vectors[pair[1]]) >= PROFILE_MATCH_THRESHOLD]
        for vectors in distinct
    ]
    for person, vectors in enumerate(distinct):
        for panel, own_pair in enumerate(pairs[person]):
            # One frozen pair per identity. Cycle rival pairs deterministically;
            # do not fit references to the held-out query or enumerate a huge
            # Cartesian product of all enrollment reference choices.
            roots = [(owner, own_pair if owner == person else choices[panel % len(choices)])
                     for owner, choices in enumerate(pairs) if choices]
            root_vectors = np.stack([distinct[owner][list(pair)] for owner, pair in roots])
            held_out = [index for index in range(len(vectors)) if index not in own_pair]
            for query_pair in combinations(held_out, 2):
                query = vectors[list(query_pair)]
                if float(query[0] @ query[1]) < PROFILE_MATCH_THRESHOLD:
                    counts["incoherent_query_pairs_excluded"] += 1
                    continue
                scores = (query @ root_vectors.reshape(-1, query.shape[1]).T).reshape(2, len(roots), 2).min(axis=2)
                winner = matching_root(scores)
                counts["held_out_pair_cases"] += 1
                if winner is None:
                    counts["abstentions"] += 1
                    abstention_poses[(
                        "__".join(sorted(distinct_poses[person][index] for index in own_pair)),
                        "__".join(sorted(distinct_poses[person][index] for index in query_pair)),
                    )] += 1
                elif roots[winner][0] == person:
                    counts["correct_admissions"] += 1
                else:
                    counts["wrong_admissions"] += 1
                rivals = [index for index, (owner, _) in enumerate(roots) if owner != person]
                if not rivals:
                    counts["cases_without_competing_identities"] += 1
                    continue
                counts["withheld_identity_cases"] += 1
                counts["withheld_identity_false_admissions"] += matching_root(scores[:, rivals]) is not None
    return {
        "similarity_threshold": PROFILE_MATCH_THRESHOLD,
        "competitor_margin": PROFILE_MATCH_MARGIN,
        "source_bound_identities": sum(bool(len(vectors)) for vectors in distinct),
        "distinct_source_images": sum(len(vectors) for vectors in distinct),
        "coherent_reference_pairs": sum(map(len, pairs)),
        "counts": {key: counts[key] for key in (
            "held_out_pair_cases", "correct_admissions", "wrong_admissions", "abstentions",
            "cases_without_competing_identities", "withheld_identity_cases", "withheld_identity_false_admissions",
            "incoherent_query_pairs_excluded", "unbound_source_rows_excluded",
            "duplicate_source_rows_excluded", "conflicting_source_rows_excluded",
        )},
        "abstentions_by_pose_pair": [
            {"reference_poses": reference, "query_poses": query, "cases": count}
            for (reference, query), count in sorted(abstention_poses.items())
        ],
        "evidence_kind": "confirmed_enrollment_source_pair_holdout",
        "caution": (
            "Uses the live per-source threshold and competitor-margin rule, not capture, tracking or physical vetoes. "
            "Each target reference pair is tested against deterministic rival pairs; this is not exhaustive rival selection. "
            "Templates, reused source hashes and the target's seed images cannot be queries. "
            "Withheld-identity tests remove the query person's reference to probe rejection among the remaining people. "
            "Pose labels are not measured angles. Cases reuse the same guided images and are correlated, "
            "not independent visits or population trials. "
            "No passive group purity, cross-visit accuracy or production error bound is established."
        ),
    }


def registry_diagnostics(path: Path) -> dict[str, Any]:
    """Report only aggregate statistics; never print names or embeddings."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    stores = payload.get("stores", [payload])
    reports: list[dict[str, Any]] = []
    for store in stores:
        people = [p for p in store.get("identities", []) if p.get("enabled", True)]
        raw: list[np.ndarray] = []
        poses: list[list[str]] = []
        source_ids: list[list[str | None]] = []
        for person in people:
            samples = person.get("samples") or []
            vectors = person.get("embeddings") or []
            if samples and len(samples) != len(vectors):
                raise ValueError("Enrollment samples and embedding vectors disagree")
            chosen = [v for v, s in zip(vectors, samples) if not s.get("is_template")] if samples else vectors
            raw.append(np.stack([_unit(vector) for vector in chosen]) if chosen else np.empty((0, 0)))
            poses.append([
                str(sample.get("bucket") or sample.get("pose_bucket") or "unlabelled")
                for sample in samples if not sample.get("is_template")
            ] if samples else ["unlabelled"] * len(chosen))
            source_ids.append([
                sample.get("source_sha256") for sample in samples if not sample.get("is_template")
            ] if samples else [None] * len(chosen))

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
            "pose_reference_comparison": _seed_pose_diagnostics(raw, poses),
            "live_admission_holdout": _registry_admission_diagnostics(raw, source_ids, poses),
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
    """Find a few promising existing recording moments for blind visual agent review.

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
            "Recognition labels only nominate visual-review targets. They are not independent identity truth and must not be used as evaluation labels without separate review evidence. "
            "accepted_live_score summarizes cached recorder rows inside one reviewed encounter; repeated rows are not independent face samples."
        ),
    }


def known_visit_candidates(root: Path) -> dict[str, Any]:
    """Rank multi-day accepted live-PAD identity tracks for blind visual agent review.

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
            "a recognizer-blind visual review must decide whether visits are the same person before evaluation uses them."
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
    capture_results: dict[tuple, dict[str, set[Any]]] = {}
    rows_without_capture_decision = 0
    capture_rows_without_run = 0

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
        manifest_path = directory / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
        run_id = manifest.get("metadata", {}).get("engine_run_id")
        source_namespace = ("run", run_id) if run_id else ("session", session_id)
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
                        capture = track.get("face_capture")
                        if isinstance(capture, dict) and isinstance(capture.get("source_frame_index"), int):
                            key = (source_namespace, camera, track_id, capture.get("track_epoch_frame_index"), capture["source_frame_index"])
                            result = capture_results.setdefault(
                                key,
                                {
                                    "statuses": set(),
                                    "defects": set(),
                                    "seed_reference_counts": set(),
                                    "seed_similarity_values": set(),
                                },
                            )
                            result["statuses"].add(str(capture.get("status") or "unknown"))
                            result["defects"].update((capture.get("quality") or {}).get("defects", []))
                            seed_count = capture.get("seed_reference_count")
                            if isinstance(seed_count, int) and seed_count >= 0:
                                result["seed_reference_counts"].add(seed_count)
                            seed_similarity = capture.get("seed_similarity_min")
                            if isinstance(seed_similarity, (int, float)) and math.isfinite(
                                float(seed_similarity)
                            ):
                                result["seed_similarity_values"].add(float(seed_similarity))
                            capture_rows_without_run += int(not run_id)
                        else:
                            rows_without_capture_decision += 1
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
    stable_capture_results = [
        item
        for item in capture_results.values()
        if len(item["statuses"]) == 1
    ]
    stable_seed_counts = [
        next(iter(item["seed_reference_counts"]))
        for item in stable_capture_results
        if len(item["seed_reference_counts"]) == 1
    ]
    stable_seed_similarities = [
        next(iter(item["seed_similarity_values"]))
        for item in stable_capture_results
        if len(item["seed_similarity_values"]) == 1
    ]
    pad_two_seed_similarities = [
        next(iter(item["seed_similarity_values"]))
        for item in stable_capture_results
        if next(iter(item["statuses"])) == "pad"
        and item["seed_reference_counts"] == {2}
        and len(item["seed_similarity_values"]) == 1
    ]
    return {
        "date_prefixes": list(date_prefixes),
        "sessions_considered": sessions,
        "sessions_with_sidecars": sidecars,
        "track_rows": track_rows,
        "distinct_session_camera_tracks": len(distinct_tracks),
        "candidate_rows": candidate_rows,
        "candidate_rows_without_match_frame": candidate_rows_without_match_frame,
        "unique_face_match_results": len(matches),
        "collection_decisions": {
            "unique_recorded_sources": len(capture_results),
            "status_counts": dict(Counter(next(iter(item["statuses"])) for item in capture_results.values() if len(item["statuses"]) == 1)),
            "quality_defects": dict(Counter(defect for item in capture_results.values() for defect in item["defects"])),
            "sources_with_conflicting_statuses": sum(len(item["statuses"]) > 1 for item in capture_results.values()),
            "seed_diagnostics": {
                "sources_with_seed_reference_count": len(stable_seed_counts),
                "seed_reference_count_counts": dict(
                    sorted(Counter(stable_seed_counts).items())
                ),
                "sources_with_seed_similarity": len(stable_seed_similarities),
                "seed_similarity_min": _quantiles(stable_seed_similarities),
                "pad_rejected_sources_with_two_seed_references": len(
                    pad_two_seed_similarities
                ),
                "pad_rejected_two_seed_similarity_min": _quantiles(
                    pad_two_seed_similarities
                ),
                "pad_rejected_two_seed_similarity_at_least_0_60": sum(
                    value >= 0.60 for value in pad_two_seed_similarities
                ),
                "sources_with_conflicting_seed_diagnostics": sum(
                    len(item["seed_reference_counts"]) > 1
                    or len(item["seed_similarity_values"]) > 1
                    for item in capture_results.values()
                ),
                "scope": (
                    "Diagnostic agreement with the first two immutable encounter "
                    "seeds already owned by the candidate store. Similarity does "
                    "not establish same-person truth and does not imply that a "
                    "PAD-rejected source should be admitted."
                ),
            },
            "track_rows_without_decision": rows_without_capture_decision,
            "decision_rows_without_engine_run": capture_rows_without_run,
            "scope": "Latest collector decisions visible in recorded snapshots, deduplicated by run/camera/track/epoch/source frame. "
                     "Missing run IDs are isolated by session. Recording can omit attempts; queued is not durable-save proof. "
                     "Missing decisions and identity truth remain unknown.",
        },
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


def _chronological_candidate_diagnostics(
    rows: list[sqlite3.Row], truth: dict[str, tuple[str, str]], mixed: set[str],
) -> dict[str, Any]:
    """Replay retained source prefixes, never exposing later roots to a visit."""
    visits: dict[tuple[str, str], list[int]] = defaultdict(list)
    last_capture = {}
    for position, row in enumerate(rows):
        member = str(row["encounter_id"])
        last_capture[member] = position
        label = truth.get(member)
        if label is not None:
            visits[label].append(position)
    eligible_visits = [label for label, positions in visits.items()
                       if any(capture_quality(rows[position])["eligible"] for position in positions)]
    previous: dict[str, set[str]] = defaultdict(set)
    visit_counts: Counter[str] = Counter()
    returns: Counter[str] = Counter()
    third_visit = Counter()
    failures = []
    for label in sorted(eligible_visits, key=lambda label: min(visits[label])):
        person, _visit = label
        cutoff = max(visits[label]) + 1
        prefix = rows[:cutoff]
        members = {str(row["encounter_id"]) for row in prefix}
        profiles = build_candidate_profiles(prefix, replay_review_topology(members, []))
        profile_of = {member: profile for profile in profiles for member in profile["encounter_ids"]}
        current = {str(rows[position]["encounter_id"]) for position in visits[label]}
        current_profiles = {profile_of[member]["profile_id"]: profile_of[member] for member in current}
        included = {member for profile in current_profiles.values() for member in profile["encounter_ids"]}
        # A mixed encounter's later source must not contaminate an earlier
        # score; until all its reviewed pixels arrive it remains unresolved.
        complete_mixed = {member for member in mixed if last_capture[member] < cutoff}
        wrong = bool(included & complete_mixed) or any(member in truth and truth[member][0] != person for member in included)
        unresolved = bool(included - (truth.keys() | complete_mixed))
        if previous[person]:
            correct = not wrong and not unresolved and len(current_profiles) == 1 and bool(included & previous[person])
            outcome = "correct" if correct else "wrong_person" if wrong else "unreviewed_neighbours" if unresolved else "fragmented"
            returns[outcome] += 1
            if not correct:
                failures.append({"encounter_ids": sorted(current), "retained_source_prefix": cutoff, "reason": outcome})
        elif wrong:
            failures.append({"encounter_ids": sorted(current), "retained_source_prefix": cutoff, "reason": "wrong_person_first_visit"})
        visit_counts[person] += 1
        if visit_counts[person] == 3:
            third_visit["people_with_three_captured_eligible_visits"] += 1
            required = previous[person] | current
            third_visit["pure_useful_profile_by_third_captured_eligible_visit"] += (
                not wrong and not unresolved and len(current_profiles) == 1 and required <= included
                and next(iter(current_profiles.values()))["ready_to_review"]
            )
        previous[person].update(current)
    return_count = sum(returns.values())
    third_count = third_visit["people_with_three_captured_eligible_visits"]
    return {
        "captured_eligible_visits": len(eligible_visits),
        "captured_return_visits": return_count,
        "return_visit_outcomes": dict(returns),
        "correct_return_visit_fraction": returns["correct"] / return_count if return_count else None,
        "people_with_three_captured_eligible_visits": third_count,
        "pure_useful_profiles_by_third_visit": third_visit["pure_useful_profile_by_third_captured_eligible_visit"],
        "pure_useful_fraction_by_third_visit": third_visit["pure_useful_profile_by_third_captured_eligible_visit"] / third_count if third_count else None,
        "failure_cases": failures,
        "scope": "Retained sources in capture-sequence order, evaluated at each reviewed visit's last source. "
                 "Later roots and manual corrections are excluded. This cannot reconstruct evicted/replaced "
                 "historical pixels, missed visits, live scheduling or locked recognition. Reused labels/visits "
                 "are correlated; this is not an independent population error estimate.",
    }


def _quality_review_summary(rows: list, reviews: Path) -> dict[str, Any]:
    """Compare exact-source crop judgments with gates, never identity labels."""
    sources = {str(row["capture_id"]): row for row in rows}
    reviewed: set[str] = set()
    verdicts: Counter[str] = Counter()
    disagreements = []
    defects: Counter[str] = Counter()
    gate_reviews = {state: Counter() for state in ("accepted", "rejected")}
    cameras: dict[str, dict[str, Counter]] = {}
    accepted_reject_defects: Counter[str] = Counter()
    allowed_fields = {"capture_id", "source_face_sha256", "verdict", "defects", "notes"}
    for number, line in enumerate(reviews.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        if not isinstance(item, dict) or set(item) - allowed_fields:
            raise ValueError(f"quality review row {number} has unsupported fields; identity labels are not accepted")
        capture_id = item.get("capture_id")
        if not isinstance(capture_id, str) or capture_id not in sources or capture_id in reviewed:
            raise ValueError(f"quality review row {number} has an unknown or repeated capture_id")
        source = sources[capture_id]
        if item.get("source_face_sha256") != source["face_sha256"]:
            raise ValueError(f"quality review row {number} source image changed")
        verdict, reasons = item.get("verdict"), item.get("defects")
        if not isinstance(verdict, str) or verdict not in {"usable", "reject", "uncertain"} or not isinstance(reasons, list) or any(
            not isinstance(reason, str) or reason not in {"blur", "lighting", "occlusion", "crop", "noise", "uncertain"} for reason in reasons
        ) or (verdict == "reject" and not reasons) or (verdict == "usable" and reasons):
            raise ValueError(f"quality review row {number} requires a verdict and supported defect reasons")
        reviewed.add(capture_id)
        verdicts[verdict] += 1
        defects.update(set(reasons))
        gate = capture_quality(source)
        state = "accepted" if gate["eligible"] else "rejected"
        gate_reviews[state][verdict] += 1
        camera = str(source["camera_role"])
        if camera not in cameras:
            cameras[camera] = {key: Counter() for key in gate_reviews}
        cameras[camera][state][verdict] += 1
        if gate["eligible"] and verdict == "reject":
            accepted_reject_defects.update(set(reasons))
        if verdict != "uncertain" and gate["eligible"] != (verdict == "usable"):
            disagreements.append({"capture_id": capture_id, "review_verdict": verdict,
                                  "review_defects": reasons, "gate_eligible": gate["eligible"],
                                  "gate_defects": gate["defects"]})
    def counts(matrix: dict[str, Counter]) -> dict[str, dict[str, int]]:
        return {state: {verdict: matrix[state][verdict] for verdict in ("usable", "reject", "uncertain")}
                for state in ("accepted", "rejected")}

    return {"reviewed_captures": len(reviewed), "unreviewed_captures": len(rows) - len(reviewed),
            "verdicts": dict(verdicts), "defects": dict(defects), "gate_disagreements": disagreements,
            "gate_review_counts": counts(gate_reviews),
            "per_camera_gate_review_counts": {camera: counts(matrix) for camera, matrix in sorted(cameras.items())},
            "gate_accepted_review_reject_defects": dict(sorted(accepted_reject_defects.items())),
            "scope": "External image-quality judgments on exact saved pixels. Uncertain and missing rows remain unresolved. "
                     "This does not verify identities, group purity, duplicate people or population accuracy."}


def candidate_diagnostics(
    path: Path,
    labels: Path | None = None,
    *,
    quality_reviews: Path | None = None,
    crop_labels: Path | list[Path] | None = None,
) -> dict[str, Any]:
    """Audit native capture and optional independent, visit-separated labels.

    Private label JSONL rows require encounter_id, person_id, visit_id,
    reviewed=true and the exact source_face_sha256 list. Recognizer output and
    suggested groups are not truth labels.
    An optional crop-label packet scores encounters and final groups; it supplies
    neither independent review provenance nor person/visit labels for replay.
    """
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=2.0)) as database:
        database.row_factory = sqlite3.Row
        database.execute("BEGIN")
        rows = _capture_rows(database)
        has_scenes = database.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='capture_scenes'"
        ).fetchone() is not None
        scene_keys = (
            {(str(row["run_id"]), str(row["slot_id"]), int(row["frame_index"]))
             for row in database.execute("SELECT run_id,slot_id,frame_index FROM capture_scenes")}
            if has_scenes else set()
        )
    capture_keys = {
        (str(row["run_id"]), str(row["slot_id"]), int(row["frame_index"]))
        for row in rows
    }
    scene_captures = [
        row for row in rows
        if (str(row["run_id"]), str(row["slot_id"]), int(row["frame_index"])) in scene_keys
    ]
    saved_by_site_day = Counter(
        datetime.fromtimestamp(float(row["created_at"]), SITE_TIME_ZONE).date().isoformat()
        for row in rows
    )
    latest_saved = max((float(row["created_at"]) for row in rows), default=None)
    latest_scene_saved = max((float(row["created_at"]) for row in scene_captures), default=None)
    encounters = {str(row["encounter_id"]) for row in rows}
    decisions: list[dict[str, Any]] = []
    profiles = build_candidate_profiles(rows, replay_review_topology(encounters, []), decisions=decisions)
    captures = [capture_quality(row) for row in rows]
    current_members = {
        member
        for profile in profiles if profile["current_crop_contract"]
        for member in profile["encounter_ids"]
    }
    profile_of = {
        member: profile["profile_id"]
        for profile in profiles for member in profile["encounter_ids"]
    }
    source_hashes: dict[str, set[str]] = defaultdict(set)
    eligible_hashes = {member: set() for member in encounters}
    for row, quality in zip(rows, captures):
        member, source_hash = str(row["encounter_id"]), str(row["face_sha256"])
        source_hashes[member].add(source_hash)
        if quality["eligible"]:
            eligible_hashes[member].add(source_hash)
    truth = {}
    mixed: set[str] = set()
    if labels is not None:
        for line_number, line in enumerate(labels.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            item = json.loads(line)
            required = ("encounter_id",) if item.get("mixed") is True else ("encounter_id", "person_id", "visit_id")
            if item.get("reviewed") is not True or any(not isinstance(item.get(key), str) or not item[key].strip() for key in required):
                raise ValueError(f"label row {line_number} requires reviewed independent person/visit labels")
            identifier = item["encounter_id"]
            expected_hashes = item.get("source_face_sha256")
            if (
                not isinstance(expected_hashes, list) or not expected_hashes
                or any(not isinstance(value, str) for value in expected_hashes)
                or (identifier in encounters and set(expected_hashes) != source_hashes[identifier])
            ):
                raise ValueError(f"label row {line_number} source images changed since review or exact reviewed hashes are missing")
            if item.get("mixed") is True:
                if identifier in truth or item.get("person_id") or item.get("visit_id"):
                    raise ValueError("mixed encounter cannot also have one person/visit label")
                mixed.add(identifier)
                continue
            if identifier in mixed:
                raise ValueError("conflicting identity truth for one encounter")
            label = (item["person_id"], item["visit_id"])
            if identifier in truth and truth[identifier] != label:
                raise ValueError("conflicting identity truth for one encounter")
            truth[identifier] = label
    labels_without_current_sources = len((truth.keys() | mixed) - current_members)
    mixed &= current_members
    truth = {identifier: label for identifier, label in truth.items() if identifier in current_members}
    outcomes = Counter()
    labelled = sorted(truth)
    for index, first in enumerate(labelled):
        for second in labelled[index + 1:]:
            same_person = truth[first][0] == truth[second][0]
            if same_person and truth[first][1] == truth[second][1]:
                continue
            joined = profile_of[first] == profile_of[second]
            outcome = (
                "correct_return_pairs" if same_person and joined else
                "missed_return_pairs" if same_person else
                "wrong_person_joins" if joined else "correct_separations"
            )
            outcomes[outcome] += 1
    profiles_per_person: dict[str, set[str]] = defaultdict(set)
    people_per_profile: dict[str, set[str]] = defaultdict(set)
    for encounter_id, (person_id, _visit_id) in truth.items():
        profiles_per_person[person_id].add(profile_of[encounter_id])
        people_per_profile[profile_of[encounter_id]].add(person_id)
    reviewed = truth.keys() | mixed
    reviewed_profiles = {profile_of[member] for member in reviewed}
    complete_profiles = [profile for profile in profiles
                         if profile["profile_id"] in reviewed_profiles and set(profile["encounter_ids"]) <= reviewed]
    joined_pairs = outcomes["correct_return_pairs"] + outcomes["wrong_person_joins"]
    return_pairs = outcomes["correct_return_pairs"] + outcomes["missed_return_pairs"]
    result = {
        "captures": len(captures),
        "source_coverage": {
            "latest_retained_save_at": (
                datetime.fromtimestamp(latest_saved, SITE_TIME_ZONE).isoformat()
                if latest_saved is not None else None
            ),
            "latest_scene_backed_save_at": (
                datetime.fromtimestamp(latest_scene_saved, SITE_TIME_ZONE).isoformat()
                if latest_scene_saved is not None else None
            ),
            "retained_saves_by_site_day": dict(sorted(saved_by_site_day.items())),
            "scene_backed_captures": len(scene_captures),
            "scene_frames": len(scene_keys),
            "orphan_scene_frames": len(scene_keys - capture_keys),
            "scope": "Retained rows and matching scene-frame keys only. The date is the gallery save "
                     "clock, not a camera timestamp or an observed attendance visit. Scene matches are "
                     "not an image-integrity review; older captures without scenes cannot regain native "
                     "context from resized crops. No identity accuracy is established.",
        },
        "quality_eligible_captures": sum(capture["eligible"] for capture in captures),
        "encounters": len(encounters),
        "distinct_eligible_sources_per_encounter": dict(sorted(Counter(
            len(hashes) for hashes in eligible_hashes.values()
        ).items())),
        "profiles": len(profiles),
        "grouping_basis": "automatic_anonymous_profiles_without_manual_inputs",
        "grouping_decisions": {
            "admission_counts": dict(Counter(item["reason"] for item in decisions if item["phase"] == "admission")),
            "recheck_counts": dict(Counter(item["reason"] for item in decisions if item["phase"] == "recheck")),
            "components": decisions,
            "scope": "First failed production check per component in retained capture order, then final-root rechecks. "
                     "Each component has one result per phase. A separate component is not proof of a different "
                     "person or a false split. Counts do not predict gains from relaxing a rule. No identity labels, "
                     "named references or manual corrections are used.",
        },
        "profiles_with_eligible_captures": sum(profile["usable_capture_count"] > 0 for profile in profiles),
        "profiles_ready_to_review": sum(profile["ready_to_review"] for profile in profiles if profile["current_crop_contract"]),
        "current_crop_encounters": len(current_members),
        "suggested_groups": sum(profile["suggested_group"] for profile in profiles),
        "view_sets_filled": sum(profile["coverage_complete"] for profile in profiles if profile["current_crop_contract"]),
        "capture_views": dict(Counter(capture["view"] for capture in captures)),
        "quality_defects": dict(Counter(defect for capture in captures for defect in capture["defects"])),
        "selection_score": _quantiles([float(capture["selection_score"]) for capture in captures]),
        "native_face_side_px": _quantiles([float(capture["native_face_side_px"]) for capture in captures]),
        "labelled_encounters": len(truth),
        "labelled_visits": len(set(truth.values())),
        "labelled_people": len(profiles_per_person),
        "labels_without_current_sources": labels_without_current_sources,
        "independently_mixed_encounters": len(mixed),
        "fully_reviewed_automatic_profiles": len(complete_profiles),
        "partly_reviewed_automatic_profiles": len(reviewed_profiles) - len(complete_profiles),
        "fully_reviewed_pure_ready_profiles": sum(
            profile["ready_to_review"] and not (set(profile["encounter_ids"]) & mixed)
            and len(people_per_profile[profile["profile_id"]]) == 1 for profile in complete_profiles
        ),
        "profiles_with_conflicting_reviewed_people": sum(len(people) > 1 for people in people_per_profile.values()),
        "reviewed_people_split_across_profiles": sum(len(groups) > 1 for groups in profiles_per_person.values()),
        "independent_cross_visit_pairs": dict(outcomes),
        "reviewed_pair_join_precision": outcomes["correct_return_pairs"] / joined_pairs if joined_pairs else None,
        "reviewed_cross_visit_pair_recall": outcomes["correct_return_pairs"] / return_pairs if return_pairs else None,
        "chronological_retained_source_replay": _chronological_candidate_diagnostics(rows, truth, mixed),
        "identity_accuracy_established": False,
        "caution": (
            "Manual corrections are excluded. Visit IDs are scoped to each person; same-person, same-visit "
            "pairs are excluded. Labels without retained current-contract sources cannot be evaluated. "
            "Selection scores and view coverage are capture diagnostics. Suggested groups "
            "require operator confirmation. Pair counts describe only the independently "
            "labelled sample; repeated pairs are correlated and do not establish a population error rate. "
            "Partial profile review cannot establish purity. Pair metrics describe the final snapshot; "
            "the separate chronological replay uses retained source prefixes, not an independent live holdout "
            "or capture success across all actual visits."
        ),
    }
    if quality_reviews is not None:
        result["image_quality_review"] = _quality_review_summary(rows, quality_reviews)
    if crop_labels is not None:
        crop_audit = audit_labels(crop_labels, assignments=[
            {"item_id": str(row["capture_id"]), "source_sha256": str(row["face_sha256"]),
             "group_id": profile_of[str(row["encounter_id"])]}
            for row in rows
        ])
        # Encounters are tracker nominations, not verified identity units.
        # A mixed encounter cannot be repaired by changing which encounters join.
        encounter_audit = audit_labels(crop_labels, assignments=[
            {"item_id": str(row["capture_id"]), "source_sha256": str(row["face_sha256"]),
             "group_id": str(row["encounter_id"])} for row in rows
        ])
        crop_audit["mixed_encounters"] = [
            {"encounter_id": item["group_id"], "labels": item["labels"],
             "unresolved_items": item["unresolved_items"]}
            for item in encounter_audit["mixed_groups"]
        ]
        result["supplied_crop_label_audit"] = crop_audit
    return result


def compare_collected_profiles(
    path: Path,
    registry_path: Path,
    *,
    day: str | None = None,
    attendance_path: Path | None = None,
    confirmations_path: Path | None = None,
) -> dict[str, Any]:
    """Compare the blind passive collection with existing named enrollments.

    Uses retained native vectors and the production matcher. Similarity and
    attendance remain inspection references. Exact reviewed-promotion hashes
    can confirm those sources only; none of these names affect grouping.
    """
    campus_zone = SITE_TIME_ZONE
    selected_day = None if day is None else date.fromisoformat(day)
    reference_bytes = registry_path.read_bytes()
    registry = json.loads(reference_bytes)
    stores = [EnrollmentStore.from_payload(item) for item in registry.get("stores", [registry])]
    snapshots = {store.embedding_backend: store.snapshot() for store in stores}
    source_hashes = {
        sample.source_sha256 for store in stores for record in store.records
        if record.enabled for sample in record.samples or [] if sample.source_sha256
    }
    confirmed_sources: dict[tuple[str, str], set[str]] = defaultdict(set)
    published_sessions: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for store in stores:
        for record in store.records:
            for sample in record.samples or []:
                if not sample.is_template and sample.source_session_id and sample.source_media_manifest_hash:
                    published_sessions[(str(store.embedding_backend), sample.source_session_id,
                                        sample.source_media_manifest_hash)].add(record.label)
                if (not sample.is_template and str(sample.bucket or "").startswith("candidate_")
                        and sample.source_sha256 and sample.source_session_id and sample.source_media_manifest_hash):
                    confirmed_sources[(str(store.embedding_backend), sample.source_sha256)].add(record.label)
    reference_faces = load_production_config().app.face
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=2.0)) as database:
        database.row_factory = sqlite3.Row
        database.execute("BEGIN")
        all_rows = _capture_rows(database)
        receipts = read_source_confirmations(database) if confirmations_path is None or confirmations_path.resolve() == path.resolve() else []
    if confirmations_path is not None and confirmations_path.resolve() != path.resolve():
        with closing(sqlite3.connect(f"{confirmations_path.resolve().as_uri()}?mode=ro", uri=True, timeout=2.0)) as database:
            receipts = read_source_confirmations(database)
    unbound_receipts = 0
    for receipt in receipts:
        labels = published_sessions.get((receipt["backend_id"], receipt["source_session_id"],
                                        receipt["source_media_manifest_hash"]))
        if labels:
            confirmed_sources[(receipt["backend_id"], receipt["source_face_sha256"])].update(labels)
        else:
            unbound_receipts += 1
    selected_rows = [row for row in all_rows if selected_day is None or datetime.fromtimestamp(float(row["created_at"]), campus_zone).date() == selected_day]
    current_rows = [row for row in selected_rows if json.loads(str(row["quality_json"] or "{}")).get("capture_contract") == CAPTURE_CONTRACT]
    # Reproduce automatic collection without allowing manual corrections or
    # existing names to hide a raw grouping mistake in this comparison.
    topology = replay_review_topology({str(row["encounter_id"]) for row in current_rows}, [])
    profiles = build_candidate_profiles(current_rows, topology)
    by_encounter: dict[str, list[Any]] = defaultdict(list)
    for row in current_rows:
        by_encounter[str(row["encounter_id"])].append(row)

    if selected_day is not None:
        first_day = last_day = selected_day
    elif selected_rows:
        days = [datetime.fromtimestamp(float(row["created_at"]), campus_zone).date() for row in selected_rows]
        first_day, last_day = min(days), max(days)
    else:
        first_day = last_day = None
    attendance = {"available": False, "complete": False, "events": []}
    if first_day is not None:
        attendance = read_attendance_events(
            path=attendance_path,
            start_epoch=datetime.combine(first_day, time(), campus_zone).timestamp(),
            end_epoch=datetime.combine(last_day + timedelta(days=1), time(), campus_zone).timestamp(),
            limit=20_000,
        )
    results = []
    matched_profiles: dict[str, list[str]] = defaultdict(list)
    confirmed_profiles: dict[str, list[str]] = defaultdict(list)
    for profile in profiles:
        rows = [row for member in profile["encounter_ids"] for row in by_encounter[member]]
        captures = []
        eligible_rows = []
        clear_votes: Counter[str] = Counter()
        for row in rows:
            snapshot = snapshots.get(str(row["backend_id"]))
            source_names = confirmed_sources.get((str(row["backend_id"]), str(row["face_sha256"])), set())
            reason = None
            if str(row["face_sha256"]) in source_hashes:
                reason = "already_an_enrollment_source"
            elif snapshot is None or not len(snapshot.template_matrix):
                reason = "no_compatible_enrollment"
            elif snapshot.template_matrix.shape[1] != int(row["embedding_dim"]):
                reason = "incompatible_embedding_dimension"
            match = None
            if reason is None:
                vector = _unit(np.frombuffer(row["embedding"], dtype="<f4"), dimension=int(row["embedding_dim"]))
                match = snapshot.match(vector, reference_faces.match_threshold, str(row["backend_id"]))
            separated = bool(match is not None and match.is_known and (match.score_margin is None or match.score_margin >= reference_faces.match_margin))
            metrics = json.loads(str(row["quality_json"] or "{}"))
            quality = sample_quality(metrics, json.loads(str(row["face_bbox_json"] or "null")), float(metrics.get("face_confidence", 1.0)))
            if reason is not None:
                outcome = reason
            elif separated:
                outcome = "clear_reference_match"
            elif match is not None and match.is_known:
                outcome = "ambiguous_reference"
            else:
                outcome = "below_match_threshold"
            if quality["eligible"]:
                eligible_rows.append(row)
                if separated:
                    clear_votes[str(match.best_label)] += 1
            captures.append({
                "capture_id": str(row["capture_id"]),
                "encounter_id": str(row["encounter_id"]),
                "captured_at": datetime.fromtimestamp(float(row["created_at"]), campus_zone).isoformat(),
                "camera": str(row["slot_id"]), "track_id": int(row["track_id"]),
                "source_frame": int(row["frame_index"]),
                **quality,
                "closest_enrolled_label": None if match is None else match.best_label,
                "similarity": None if match is None else match.best_score,
                "competing_enrolled_label": None if match is None else match.second_label,
                "competing_similarity": None if match is None else match.second_score,
                "margin": None if match is None else match.score_margin,
                "clearly_separated": separated,
                "excluded_reason": reason,
                "reference_outcome": outcome,
                "operator_confirmed_label": next(iter(source_names)) if len(source_names) == 1 else None,
                "operator_confirmation_conflict": len(source_names) > 1,
            })
        verdict = "uncertain" if eligible_rows else "no_eligible_captures"
        if len(clear_votes) > 1:
            verdict = "possible_mixed_people"
        elif len(clear_votes) == 1 and sum(clear_votes.values()) == len(eligible_rows) and len({str(row["face_sha256"]) for row in eligible_rows}) >= 2:
            verdict = "consistent_reference_match"
        for label in clear_votes:
            matched_profiles[label].append(profile["profile_id"])
        confirmed_names = {capture["operator_confirmed_label"] for capture in captures
                           if capture["operator_confirmed_label"] is not None}
        confirmed_count = sum(capture["operator_confirmed_label"] is not None for capture in captures)
        for label in confirmed_names:
            confirmed_profiles[label].append(profile["profile_id"])
        context = sorted({str(event["identity_label"]) for event in attendance.get("events", [])
                          if any(event.get("camera_role") == row["camera_role"]
                                 and event.get("track_id") == row["track_id"]
                                 and abs(float(event.get("monotonic_ms") or 0) - float(row["timestamp_ms"])) <= 1000
                                 and abs(float(event["occurred_at"]) - float(row["created_at"])) <= 30
                                 for row in rows)})
        results.append({
            "profile_id": profile["profile_id"], "encounter_ids": profile["encounter_ids"],
            "verdict": verdict, "clear_reference_votes": dict(clear_votes),
            "eligible_capture_count": len(eligible_rows),
            "ready_to_review": profile["ready_to_review"],
            "view_set_filled": profile["coverage_complete"],
            "attendance_context_labels": context,
            "attendance_reference_disagreement": bool(context and clear_votes and set(context).isdisjoint(clear_votes)),
            "operator_confirmed_labels": sorted(confirmed_names),
            "unconfirmed_capture_count": len(captures) - confirmed_count,
            "fully_confirmed_single_person": confirmed_count == len(captures) and len(confirmed_names) == 1,
            "captures": captures,
        })
    eligible_captures = [capture for profile in results for capture in profile["captures"] if capture["eligible"]]
    return {
        "capture_day": day, "timezone": str(campus_zone),
        "grouping_basis": "automatic_anonymous_profiles_without_named_or_manual_inputs",
        "comparison_basis": "current_saved_enrollment_reference_agreement",
        "reference_registry_sha256": hashlib.sha256(reference_bytes).hexdigest(),
        "operating_point": {"match_threshold": reference_faces.match_threshold, "match_margin": reference_faces.match_margin},
        "reference_profiles": sum(len(snapshot.identities) for snapshot in snapshots.values()),
        "selected_captures": len(selected_rows), "current_contract_captures": len(current_rows),
        "excluded_old_crops": len(selected_rows) - len(current_rows),
        "quality_eligible_captures": len(eligible_captures),
        "profiles_with_eligible_captures": sum(bool(item["eligible_capture_count"]) for item in results),
        "profiles_ready_to_review": sum(item["ready_to_review"] for item in results),
        "eligible_reference_outcomes": dict(Counter(capture["reference_outcome"] for capture in eligible_captures)),
        "verdict_counts": dict(Counter(item["verdict"] for item in results)),
        "possible_duplicate_profiles": [{"reference_label": label, "profile_ids": identifiers} for label, identifiers in matched_profiles.items() if len(identifiers) > 1],
        "operator_source_confirmations": {
            "retained_review_receipts": len(receipts),
            "receipts_without_canonical_session": unbound_receipts,
            "receipt_rows_sha256": hashlib.sha256(json.dumps(receipts, sort_keys=True).encode()).hexdigest(),
            "confirmed_captures": sum(capture["operator_confirmed_label"] is not None
                                      for profile in results for capture in profile["captures"]),
            "sources_with_conflicting_names": sum(capture["operator_confirmation_conflict"]
                                                  for profile in results for capture in profile["captures"]),
            "fully_confirmed_single_person_profiles": sum(profile["fully_confirmed_single_person"] for profile in results),
            "profiles_with_different_confirmed_people": sum(len(profile["operator_confirmed_labels"]) > 1 for profile in results),
            "confirmed_duplicate_profiles": [{"person_label": label, "profile_ids": identifiers}
                                             for label, identifiers in confirmed_profiles.items() if len(identifiers) > 1],
            "scope": "Exact source hashes from reviewed candidate promotion provenance and retained naming receipts, "
                     "bound to canonical enrollment backend/session/media-manifest provenance without similarity inference. "
                     "Renames resolve through that canonical session; absent or conflicting identity bindings stay unknown. "
                     "Guided enrollment and templates do not label passive captures. Partial sources stay unknown; "
                     "conflicting names do not become truth. Assumes the operator's naming check was correct. "
                     "No independent visit labels, missed-visitor coverage or population accuracy claim.",
        },
        "attendance_context_complete": bool(attendance.get("complete")),
        "attendance_context_basis": "journal_same_track_and_source_time_only",
        "attendance_context_labels": sorted({str(event["identity_label"]) for event in attendance.get("events", [])}),
        "profiles": results,
        "identity_accuracy_established": False,
        "caution": "Private named diagnostic. Profile verdicts use quality-eligible captures only; excluded images retain scores for inspection. Possible duplicates include partial profiles with a clear eligible reference vote. Similarity and attendance agreement are not independent identity truth or a percentage of enrollment quality. Reused enrollment source images are excluded. Samples are selected by the live PAD, tracking, consistency and quality policies; missing captures and near-identical frames limit what this retained set can establish.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    for name in ("inventory", "review", "registry"):
        subcommands.add_parser(name).add_argument("path", type=Path)
    candidates = subcommands.add_parser("candidates")
    candidates.add_argument("path", type=Path, help="native candidate SQLite store")
    candidates.add_argument("--labels", type=Path, help="private independently reviewed encounter/person/visit JSONL")
    candidates.add_argument("--quality-reviews", type=Path, help="exact-source crop-quality JSONL; never identity labels")
    candidates.add_argument("--crop-labels", type=Path, nargs="+", help="source-bound packets with shared person codes; scores encounters and groups without inventing visits")
    comparison = subcommands.add_parser("compare", help="Privately compare anonymous collected faces with existing enrollments")
    comparison.add_argument("path", type=Path, help="native face collection SQLite store")
    comparison.add_argument("--registry", type=Path, required=True, help="saved enrollment registry; never modified")
    comparison.add_argument("--day", help="optional campus date, YYYY-MM-DD")
    comparison.add_argument("--attendance", type=Path, help="attendance journal; defaults to the existing owner path")
    comparison.add_argument("--confirmations", type=Path, help="current gallery naming receipts for evaluating an older snapshot; defaults to the input gallery")
    comparison.add_argument("--output", type=Path, help="save the private named comparison for review")
    crossday = subcommands.add_parser("crossday")
    crossday.add_argument("path", type=Path, help="recording archive root")
    crossday.add_argument(
        "--reviews",
        type=Path,
        required=True,
        help="canonical Passage review root",
    )
    known_visits = subcommands.add_parser("known-visits")
    known_visits.add_argument("path", type=Path, help="recording archive root")
    runtime = subcommands.add_parser("runtime")
    runtime.add_argument("path", type=Path, help="recording archive root")
    runtime.add_argument(
        "--dates",
        default="",
        help=(
            "optional comma-separated session/date prefixes, "
            "for example 20261013,20261014"
        ),
    )
    args = parser.parse_args()
    if args.command == "inventory":
        result = recording_inventory(args.path)
    elif args.command == "candidates":
        result = candidate_diagnostics(args.path, args.labels, quality_reviews=args.quality_reviews, crop_labels=args.crop_labels)
    elif args.command == "compare":
        result = compare_collected_profiles(args.path, args.registry, day=args.day, attendance_path=args.attendance,
                                           confirmations_path=args.confirmations)
        if args.output is not None:
            protected_inputs = {args.path.resolve(), args.registry.resolve()}
            if args.attendance is not None:
                protected_inputs.add(args.attendance.resolve())
            if args.confirmations is not None:
                protected_inputs.add(args.confirmations.resolve())
            if args.output.resolve() in protected_inputs:
                raise ValueError("comparison output must not overwrite its source data")
            args.output.parent.mkdir(parents=True, exist_ok=True)
            descriptor = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(descriptor, "w", encoding="utf-8") as output:
                if os.name != "nt":
                    os.fchmod(output.fileno(), 0o600)
                output.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
            summary = {key: result[key] for key in (
                "current_contract_captures", "quality_eligible_captures",
                "profiles_with_eligible_captures", "profiles_ready_to_review",
                "eligible_reference_outcomes", "verdict_counts",
            )}
            print(json.dumps({"output": str(args.output), **summary}, sort_keys=True))
            return
    elif args.command == "review":
        result = review_candidates(args.path)
    elif args.command == "crossday":
        result = reviewed_identity_candidates(args.path, args.reviews)
    elif args.command == "known-visits":
        result = known_visit_candidates(args.path)
    elif args.command == "runtime":
        prefixes = tuple(
            value.strip()
            for value in str(args.dates).split(",")
            if value.strip()
        )
        result = runtime_risk_diagnostics(args.path, date_prefixes=prefixes)
    else:
        result = registry_diagnostics(args.path)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
