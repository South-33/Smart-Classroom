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
import gzip
import json
from pathlib import Path
from typing import Any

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
    for name in ("inventory", "review", "registry", "visits"):
        subcommands.add_parser(name).add_argument("path", type=Path)
    args = parser.parse_args()
    if args.command == "inventory":
        result = recording_inventory(args.path)
    elif args.command == "review":
        result = review_candidates(args.path)
    elif args.command == "registry":
        result = registry_diagnostics(args.path)
    else:
        result = reviewed_visit_diagnostics(args.path)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
