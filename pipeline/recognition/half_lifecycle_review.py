"""Prepare source-bound visual review evidence for the staged half lifecycle.

The packet is deliberately downstream of routing. It never writes labels and
never feeds review decisions back into the lifecycle. Full-history review keeps
profile and cross-profile detail. Incremental windows add a chronological
decision index, advisory visit nominations and compact overview pages, while
retaining exact case sheets for drill-down when the coarse view is not enough.
"""

from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from contextlib import closing
import datetime as dt
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sqlite3
from typing import Any, Mapping
from urllib.parse import urlencode

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pipeline.recognition.candidate_gallery import _capture_rows
from pipeline.recognition.candidate_profiles import capture_quality, source_box
from pipeline.recognition.half_lifecycle import (
    DEFAULT_CANDIDATE_PATH,
    gallery_embedding_namespace,
    load_full_registry_references,
    route_half_lifecycle,
    row_vector,
    rules_from_candidate,
)
from pipeline.recording.library import SITE_TIME_ZONE
from pipeline.recording.policy import default_automatic_recordings_dir
from pipeline.recording.timing import load_timing_rows


RECORDING_CONTEXT_MAX_TIME_DELTA_MS = 3_000.0
VISIT_NOMINATION_GAP_SECONDS = 30.0 * 60.0


def _half_candidate_profile(event: Mapping[str, Any]) -> str | None:
    target = event.get("target")
    if isinstance(target, str) and target.startswith("half:"):
        return target
    nearest = event.get("top_half_profile_id")
    if isinstance(nearest, str) and nearest.startswith("half:"):
        return nearest
    return None


def _visit_nominations(
    window: Mapping[str, Any],
    *,
    gap_seconds: float = VISIT_NOMINATION_GAP_SECONDS,
) -> tuple[list[dict[str, Any]], list[str], dict[str, str]]:
    """Nominate nearby half-related encounters for visual visit review only.

    The grouping key is the already-visible automatic target or nearest half
    profile. Time only splits that inspection key after a long gap. Neither the
    profile key nor the nomination is evaluation truth; explicit reviewed visit
    labels remain required by ``score_physical_return_visits``.
    """

    if gap_seconds <= 0:
        raise ValueError("visit nomination gap must be positive")
    reviewable = [
        event
        for event in window.get("events") or []
        if event.get("action") != "match_full"
    ]
    reviewable.sort(
        key=lambda row: (float(row["created_at"]), str(row["encounter_id"]))
    )
    active_by_profile: dict[str, dict[str, Any]] = {}
    groups: list[dict[str, Any]] = []
    unassigned: list[str] = []

    for event in reviewable:
        profile_id = _half_candidate_profile(event)
        encounter_id = str(event["encounter_id"])
        if profile_id is None:
            unassigned.append(encounter_id)
            continue
        created_at = float(event["created_at"])
        group = active_by_profile.get(profile_id)
        if (
            group is None
            or created_at - float(group["last_created_at"]) > gap_seconds
        ):
            group = {
                "candidate_profile_id": profile_id,
                "encounter_ids": [],
                "actions": [],
                "first_created_at": created_at,
                "last_created_at": created_at,
                "span_seconds": 0.0,
                "review_only": True,
                "asserts_same_person": False,
            }
            groups.append(group)
            active_by_profile[profile_id] = group
        group["encounter_ids"].append(encounter_id)
        group["actions"].append(str(event.get("action") or ""))
        group["last_created_at"] = created_at
        group["span_seconds"] = max(
            0.0,
            created_at - float(group["first_created_at"]),
        )

    groups.sort(
        key=lambda row: (
            float(row["first_created_at"]),
            str(row["candidate_profile_id"]),
        )
    )
    encounter_to_nomination: dict[str, str] = {}
    for index, group in enumerate(groups, 1):
        nomination_id = f"V{index:02d}"
        group["nomination_id"] = nomination_id
        for encounter_id in group["encounter_ids"]:
            encounter_to_nomination[str(encounter_id)] = nomination_id

    return groups, unassigned, encounter_to_nomination


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rows(path: Path) -> list[sqlite3.Row]:
    with closing(sqlite3.connect(path)) as database:
        database.row_factory = sqlite3.Row
        database.execute("BEGIN")
        return list(_capture_rows(database))


def _recording_context_by_capture(
    rows: list[Mapping[str, Any]],
    events: list[Mapping[str, Any]],
    recordings_root: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Find exact saved recording samples for representative review captures."""

    root = recordings_root.expanduser().resolve()
    if not root.is_dir() or not events:
        return {}, {
            "available": root.is_dir(),
            "requested": len(events),
            "found": 0,
            "exact": 0,
            "nearest": 0,
            "missing": len(events),
        }

    by_capture = {str(row["capture_id"]): row for row in rows}
    # One camera frame may contain many tracked faces. Index requests by
    # capture, not frame, so neither an exact nor a nearby match hides one.
    wanted: dict[str, Mapping[str, Any]] = {}
    for event in events:
        capture_id = str(event["representative_capture_id"])
        if capture_id in by_capture:
            wanted[capture_id] = by_capture[capture_id]
    if not wanted:
        return {}, {
            "available": True,
            "requested": len(events),
            "found": 0,
            "exact": 0,
            "nearest": 0,
            "missing": len(events),
        }

    request_times = sorted(float(row["created_at"]) for row in wanted.values())
    run_ids = {str(row["run_id"]) for row in wanted.values()}
    candidates: list[Path] = []
    try:
        with os.scandir(root) as sessions:
            for session in sessions:
                if not session.is_dir():
                    continue
                name = session.name
                if len(name) < 15:
                    continue
                try:
                    started = dt.datetime.strptime(name[:15], "%Y%m%d_%H%M%S").replace(
                        tzinfo=SITE_TIME_ZONE
                    ).timestamp()
                except ValueError:
                    continue
                position = bisect_left(request_times, started - 10.0)
                if (
                    position < len(request_times)
                    and request_times[position] <= started + 120.0
                ):
                    candidates.append(Path(session.path))
    except OSError:
        candidates = []

    found: dict[str, dict[str, Any]] = {}
    nearest: dict[str, dict[str, Any]] = {}
    requested_by_source: dict[
        tuple[str, str], list[tuple[str, int, float]]
    ] = defaultdict(list)
    for capture_id, row in wanted.items():
        source = str(row["run_id"]), str(row["slot_id"]).upper()
        requested_by_source[source].append(
            (capture_id, int(row["frame_index"]), float(row["timestamp_ms"]))
        )
    for session_dir in sorted(candidates):
        manifest_path = session_dir / "manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError):
            continue
        if not isinstance(manifest, Mapping):
            continue
        metadata = manifest.get("metadata")
        metadata = metadata if isinstance(metadata, Mapping) else {}
        session_run = str(metadata.get("engine_run_id") or "")
        if session_run and session_run not in run_ids:
            continue
        videos = manifest.get("videos")
        videos = videos if isinstance(videos, Mapping) else {}
        raw_sampling_reasons = metadata.get("sampling_reasons")
        sampling_reasons = (
            [str(reason) for reason in raw_sampling_reasons]
            if isinstance(raw_sampling_reasons, list)
            else []
        )
        timing_metadata = manifest.get("timing")
        timing_metadata = (
            timing_metadata if isinstance(timing_metadata, Mapping) else {}
        )
        anchor = timing_metadata.get("anchor")
        anchor = anchor if isinstance(anchor, Mapping) else {}
        try:
            anchor_monotonic_ms = int(str(anchor["monotonic_ns"])) / 1_000_000.0
        except (KeyError, TypeError, ValueError):
            anchor_monotonic_ms = None
        try:
            anchor_wall_ms = int(str(anchor["wall_unix_ns"])) / 1_000_000.0
        except (KeyError, TypeError, ValueError):
            anchor_wall_ms = None
        for timing in load_timing_rows(session_dir, manifest):
            cameras = timing.get("cameras")
            cameras = cameras if isinstance(cameras, Mapping) else {}
            for slot, camera in cameras.items():
                camera = camera if isinstance(camera, Mapping) else {}
                frame_key = str(camera.get("frame_key") or "")
                if not frame_key:
                    continue
                try:
                    frame_run, frame_slot, raw_frame_index = frame_key.rsplit(":", 2)
                    frame_index = int(raw_frame_index)
                except (ValueError, TypeError):
                    continue
                source_requests = requested_by_source.get((frame_run, frame_slot))
                if not source_requests or frame_slot != str(slot).upper():
                    continue
                base_location = {
                    "session_id": session_dir.name,
                    "slot_id": str(slot),
                    "frame_key": frame_key,
                    "sample_index": int(timing.get("sample_index") or 0),
                    "video_index": int(timing.get("video_index") or 0),
                    "encoded_at_seconds": float(timing.get("encoded_at_seconds") or 0.0),
                    "video_file": str(videos.get(str(slot)) or ""),
                    "target_fps": float(manifest.get("target_fps") or 0.0),
                    "retention_class": str(metadata.get("retention_class") or ""),
                    "sampling_reasons": sampling_reasons,
                    "pairing_quality": timing.get("pairing_quality"),
                }
                source_offset_ms = camera.get("source_offset_ms")
                try:
                    saved_source_timestamp_ms = (
                        None
                        if anchor_monotonic_ms is None
                        else anchor_monotonic_ms + float(source_offset_ms)
                    )
                except (TypeError, ValueError):
                    saved_source_timestamp_ms = None
                try:
                    saved_source_wall_ms = (
                        None
                        if anchor_wall_ms is None
                        else anchor_wall_ms + float(source_offset_ms)
                    )
                except (TypeError, ValueError):
                    saved_source_wall_ms = None
                if saved_source_wall_ms is not None:
                    base_location["source_wall_unix_ms"] = round(saved_source_wall_ms, 3)
                    base_location["dashboard_path"] = "/?" + urlencode(
                        {
                            "page": "recordings",
                            "session": session_dir.name,
                            "at": f"{base_location['encoded_at_seconds']:.6f}",
                            "wall": f"{saved_source_wall_ms:.3f}",
                        }
                    )
                for capture_id, requested_frame, requested_timestamp_ms in source_requests:
                    if frame_index == requested_frame:
                        current = found.get(capture_id)
                        if current is None or base_location["target_fps"] > current["target_fps"]:
                            found[capture_id] = {
                                **base_location,
                                "match_kind": "exact",
                                "frame_delta": 0,
                                "source_time_delta_ms": 0.0,
                            }
                        nearest.pop(capture_id, None)
                        continue
                    if capture_id in found or saved_source_timestamp_ms is None:
                        continue
                    frame_delta = abs(frame_index - requested_frame)
                    time_delta_ms = abs(
                        saved_source_timestamp_ms - requested_timestamp_ms
                    )
                    if time_delta_ms > RECORDING_CONTEXT_MAX_TIME_DELTA_MS:
                        continue
                    location = {
                        **base_location,
                        "match_kind": "nearest",
                        "frame_delta": frame_delta,
                        "source_time_delta_ms": round(time_delta_ms, 3),
                    }
                    current = nearest.get(capture_id)
                    if (
                        current is None
                        or time_delta_ms < float(current["source_time_delta_ms"])
                        or (
                            time_delta_ms == float(current["source_time_delta_ms"])
                            and location["target_fps"] > current["target_fps"]
                        )
                    ):
                        nearest[capture_id] = location

    contexts = {**nearest, **found}

    return contexts, {
        "available": True,
        "requested": len(wanted),
        "found": len(contexts),
        "exact": len(found),
        "nearest": len(nearest),
        "missing": len(wanted) - len(contexts),
        "candidate_sessions_scanned": len(candidates),
    }


def _quality_score(row: Mapping[str, Any]) -> float:
    quality = capture_quality(row)
    return float(quality.get("selection_score") or 0.0)


def _representative(rows: list[Mapping[str, Any]]) -> Mapping[str, Any]:
    return max(
        rows,
        key=lambda row: (
            bool(capture_quality(row)["eligible"]),
            _quality_score(row),
            float(row["embedding_norm"] or 0.0),
            -float(row["created_at"]),
        ),
    )


def review_plan(
    rows: list[Mapping[str, Any]],
    lifecycle: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a deterministic profile and cross-profile audit plan."""
    by_encounter: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_encounter[str(row["encounter_id"])].append(row)
    for encounter_rows in by_encounter.values():
        encounter_rows.sort(
            key=lambda row: (float(row["created_at"]), int(row["capture_sequence"]))
        )

    encounter_windows: dict[str, tuple[str, str, float, float]] = {}
    for encounter_id, encounter_rows in by_encounter.items():
        first = encounter_rows[0]
        encounter_windows[encounter_id] = (
            str(first["run_id"]),
            str(first["slot_id"]),
            min(float(row["timestamp_ms"]) for row in encounter_rows),
            max(float(row["timestamp_ms"]) for row in encounter_rows),
        )

    trace_by_target: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for decision in lifecycle.get("trace") or []:
        target = decision.get("target")
        if isinstance(target, str) and target.startswith("half:"):
            trace_by_target[target].append(decision)

    profiles: list[dict[str, Any]] = []
    profile_vectors: dict[str, list[np.ndarray]] = {}
    for state in lifecycle.get("half_profile_states") or []:
        profile_id = str(state["profile_id"])
        encounter_ids = [str(value) for value in state.get("encounter_ids") or []]
        references = [str(value) for value in state.get("reference_capture_ids") or []]
        representative_ids: list[str] = []
        vectors: list[np.ndarray] = []
        for encounter_id in encounter_ids:
            encounter_rows = by_encounter.get(encounter_id, [])
            if not encounter_rows:
                continue
            rep = _representative(encounter_rows)
            representative_ids.append(str(rep["capture_id"]))
            for row in encounter_rows:
                if capture_quality(row)["eligible"]:
                    vectors.append(row_vector(row))
        profile_vectors[profile_id] = vectors

        admissions = []
        for decision in trace_by_target.get(profile_id, []):
            ranked = [
                (str(candidate), float(score))
                for candidate, score in decision.get("half_best") or []
            ]
            target_score = next(
                (score for candidate, score in ranked if candidate == profile_id),
                None,
            )
            admissions.append(
                {
                    "encounter_id": str(decision["encounter_id"]),
                    "action": str(decision["action"]),
                    "reason": str(decision["reason"]),
                    "created_here": bool(decision["created_here"]),
                    "strong": int(decision["strong"]),
                    "target_score": target_score,
                    "half_best": ranked,
                    "full_best": [
                        (str(candidate), float(score))
                        for candidate, score in decision.get("full_best") or []
                    ],
                }
            )
        non_creation_scores = [
            float(row["target_score"])
            for row in admissions
            if not row["created_here"] and row["target_score"] is not None
        ]
        profiles.append(
            {
                "profile_id": profile_id,
                "state": str(state["state"]),
                "encounter_ids": encounter_ids,
                "reference_capture_ids": references,
                "representative_capture_ids": representative_ids,
                "admissions": admissions,
                "minimum_return_score": (
                    min(non_creation_scores) if non_creation_scores else None
                ),
            }
        )

    profile_encounters = {
        str(row["profile_id"]): list(row["encounter_ids"])
        for row in profiles
    }
    pair_risks: list[dict[str, Any]] = []
    profile_ids = sorted(profile_vectors)
    for left_index, left_id in enumerate(profile_ids):
        left = profile_vectors[left_id]
        if not left:
            continue
        left_matrix = np.stack(left)
        for right_id in profile_ids[left_index + 1 :]:
            right = profile_vectors[right_id]
            if not right:
                continue
            scores = left_matrix @ np.stack(right).T
            physical_overlap = False
            overlap_examples: list[dict[str, Any]] = []
            left_encounters = profile_encounters[left_id]
            right_encounters = profile_encounters[right_id]
            for left_encounter in left_encounters:
                left_window = encounter_windows[left_encounter]
                for right_encounter in right_encounters:
                    right_window = encounter_windows[right_encounter]
                    if left_window[:2] != right_window[:2]:
                        continue
                    if (
                        left_window[2] <= right_window[3]
                        and right_window[2] <= left_window[3]
                    ):
                        physical_overlap = True
                        if len(overlap_examples) < 3:
                            overlap_examples.append(
                                {
                                    "left_encounter_id": left_encounter,
                                    "right_encounter_id": right_encounter,
                                    "run_id": left_window[0],
                                    "slot_id": left_window[1],
                                }
                            )
            pair_risks.append(
                {
                    "left_profile_id": left_id,
                    "right_profile_id": right_id,
                    "maximum_similarity": float(scores.max()),
                    "mean_of_top_three": float(
                        np.sort(scores.reshape(-1))[-min(3, scores.size) :].mean()
                    ),
                    "physical_overlap": physical_overlap,
                    "overlap_examples": overlap_examples,
                }
            )
    pair_risks.sort(
        key=lambda row: (
            bool(row["physical_overlap"]),
            -float(row["maximum_similarity"]),
            -float(row["mean_of_top_three"]),
            str(row["left_profile_id"]),
            str(row["right_profile_id"]),
        )
    )
    nearest_by_profile: dict[str, dict[str, Any]] = {}
    for risk in pair_risks:
        for profile_id in (
            str(risk["left_profile_id"]),
            str(risk["right_profile_id"]),
        ):
            nearest_by_profile.setdefault(profile_id, risk)
    nearest_pair_risks: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for profile_id in sorted(nearest_by_profile):
        risk = nearest_by_profile[profile_id]
        key = tuple(sorted((
            str(risk["left_profile_id"]),
            str(risk["right_profile_id"]),
        )))
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        nearest_pair_risks.append(risk)
    nearest_pair_risks.sort(
        key=lambda row: (
            -float(row["maximum_similarity"]),
            str(row["left_profile_id"]),
            str(row["right_profile_id"]),
        )
    )
    profiles.sort(
        key=lambda row: (
            row["state"] != "locked",
            float(row["minimum_return_score"] or 99.0),
            -len(row["encounter_ids"]),
            str(row["profile_id"]),
        )
    )
    unresolved_risks: list[dict[str, Any]] = []
    profile_ids_set = {str(row["profile_id"]) for row in profiles}
    for decision in lifecycle.get("trace") or []:
        if decision.get("target") is not None:
            continue
        encounter_id = str(decision["encounter_id"])
        encounter_rows = by_encounter.get(encounter_id, [])
        if not encounter_rows:
            continue
        half_ranked = [
            (str(candidate), float(score))
            for candidate, score in decision.get("half_best") or []
        ]
        full_ranked = [
            (str(candidate), float(score))
            for candidate, score in decision.get("full_best") or []
        ]
        top_half = next(
            (
                (candidate, score)
                for candidate, score in half_ranked
                if candidate in profile_ids_set
            ),
            None,
        )
        representative = _representative(encounter_rows)
        unresolved_risks.append(
            {
                "encounter_id": encounter_id,
                "reason": str(decision["reason"]),
                "strong": int(decision["strong"]),
                "representative_capture_id": str(representative["capture_id"]),
                "top_half_profile_id": None if top_half is None else top_half[0],
                "top_half_score": None if top_half is None else top_half[1],
                "half_best": half_ranked,
                "full_best": full_ranked,
            }
        )
    unresolved_risks.sort(
        key=lambda row: (
            row["top_half_score"] is None,
            -float(row["top_half_score"] or -1.0),
            -int(row["strong"]),
            str(row["encounter_id"]),
        )
    )
    return {
        "profiles": profiles,
        "pair_risks": pair_risks,
        "nearest_pair_risks": nearest_pair_risks,
        "unresolved_risks": unresolved_risks,
    }


def _load_face(database: sqlite3.Connection, capture_id: str) -> Image.Image:
    row = database.execute(
        "SELECT face_png FROM captures WHERE capture_id = ?",
        (capture_id,),
    ).fetchone()
    if row is None:
        raise ValueError(f"capture {capture_id} is missing from gallery")
    return Image.open(io.BytesIO(bytes(row[0]))).convert("RGB")


def _load_person_context(
    database: sqlite3.Connection,
    capture_id: str,
) -> Image.Image | None:
    row = database.execute(
        """
        SELECT c.track_bbox_json,s.source_width,s.source_height,s.jpeg,s.sha256
        FROM captures AS c
        JOIN capture_scenes AS s
          ON s.run_id=c.run_id AND s.slot_id=c.slot_id AND s.frame_index=c.frame_index
        WHERE c.capture_id = ?
        """,
        (capture_id,),
    ).fetchone()
    if row is None:
        return None
    track_bbox_json, source_width, source_height, jpeg, expected_hash = row
    pixels = bytes(jpeg)
    if hashlib.sha256(pixels).hexdigest() != str(expected_hash):
        raise ValueError("saved capture scene hash changed")
    box = source_box(track_bbox_json)
    if box is None or source_width <= 0 or source_height <= 0:
        return None
    x1, y1, x2, y2 = box
    scene = Image.open(io.BytesIO(pixels)).convert("RGB")
    native_width = float(source_width)
    native_height = float(source_height)
    normalized = (
        max(0.0, min(1.0, x1 / native_width)),
        max(0.0, min(1.0, y1 / native_height)),
        max(0.0, min(1.0, x2 / native_width)),
        max(0.0, min(1.0, y2 / native_height)),
    )
    left = max(0, math.floor((normalized[0] - 0.05) * scene.width))
    right = min(scene.width, math.ceil((normalized[2] + 0.05) * scene.width))
    top = max(0, math.floor((normalized[1] - 0.05) * scene.height))
    bottom = min(scene.height, math.ceil((normalized[3] + 0.05) * scene.height))
    if right <= left or bottom <= top:
        return None
    return scene.crop((left, top, right, bottom))


def _sheet(
    database: sqlite3.Connection,
    profile: Mapping[str, Any],
    output: Path,
    *,
    subtitle: str | None = None,
) -> None:
    refs = {str(value) for value in profile["reference_capture_ids"]}
    items: list[tuple[str, str]] = []
    for capture_id in profile["reference_capture_ids"]:
        items.append((f"REF {str(capture_id)[:8]}", str(capture_id)))
    for encounter_id, capture_id in zip(
        profile["encounter_ids"],
        profile["representative_capture_ids"],
        strict=False,
    ):
        if str(capture_id) in refs:
            continue
        items.append((f"E {str(encounter_id)[:6]} {str(capture_id)[:8]}", str(capture_id)))

    contexts = []
    for capture_id in profile["representative_capture_ids"]:
        context = _load_person_context(database, str(capture_id))
        if context is not None:
            contexts.append((f"CTX {str(capture_id)[:8]}", context))
        if len(contexts) >= 5:
            break

    width, height = 152, 172
    columns = 5
    total_items = len(items) + len(contexts)
    rows = max(1, (total_items + columns - 1) // columns)
    header_height = 56 if subtitle else 42
    image = Image.new("RGB", (columns * width, header_height + rows * height), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    score = profile.get("minimum_return_score")
    score_text = "-" if score is None else f"{float(score):.3f}"
    draw.text(
        (8, 8),
        f"{profile['profile_id']}  {profile['state']}  encounters={len(profile['encounter_ids'])}  min-return={score_text}",
        fill="black",
        font=font,
    )
    if subtitle:
        draw.text((8, 24), subtitle, fill="black", font=font)
    for index, (label, capture_id) in enumerate(items):
        face = _load_face(database, capture_id)
        face.thumbnail((128, 128))
        x = (index % columns) * width + 8
        y = header_height + (index // columns) * height
        image.paste(face, (x, y))
        draw.text((x, y + 132), label, fill="black", font=font)
    for context_index, (label, context) in enumerate(contexts, start=len(items)):
        context.thumbnail((128, 128))
        x = (context_index % columns) * width + 8
        y = header_height + (context_index // columns) * height
        image.paste(context, (x, y))
        draw.text((x, y + 132), label, fill="black", font=font)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, quality=92)


def _profile_images(
    database: sqlite3.Connection,
    profile: Mapping[str, Any],
    *,
    maximum: int = 6,
) -> list[tuple[str, Image.Image]]:
    ids: list[tuple[str, str]] = []
    for capture_id in profile["reference_capture_ids"]:
        ids.append(("REF", str(capture_id)))
    for capture_id in profile["representative_capture_ids"]:
        value = str(capture_id)
        if value not in {capture for _kind, capture in ids}:
            ids.append(("REP", value))
    # Reserve up to two slots for exact same-exposure person context. Pair
    # review is less reliable when six near-identical 112px faces crowd out the
    # stronger source view that can distinguish lookalikes.
    contexts: list[tuple[str, Image.Image]] = []
    for _kind, capture_id in ids:
        context = _load_person_context(database, capture_id)
        if context is not None:
            contexts.append(("CTX", context))
        if len(contexts) >= min(2, maximum - 1):
            break
    face_budget = maximum - len(contexts)
    result = [
        (kind, _load_face(database, capture_id))
        for kind, capture_id in ids[:face_budget]
    ]
    return result + contexts


def _pair_sheet(
    database: sqlite3.Connection,
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    risk: Mapping[str, Any],
    output: Path,
) -> None:
    width, height = 150, 168
    columns = 6
    rows = 2
    image = Image.new("RGB", (columns * width, 56 + rows * height), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    draw.text(
        (8, 8),
        (
            f"{left['profile_id']} vs {right['profile_id']}  "
            f"max={float(risk['maximum_similarity']):.3f}  "
            f"top3={float(risk['mean_of_top_three']):.3f}"
        ),
        fill="black",
        font=font,
    )
    for row_index, profile in enumerate((left, right)):
        draw.text(
            (8, 30 + row_index * height),
            f"{profile['profile_id']} {profile['state']} encounters={len(profile['encounter_ids'])}",
            fill="black",
            font=font,
        )
        for column, (kind, face) in enumerate(
            _profile_images(database, profile, maximum=columns)
        ):
            face.thumbnail((124, 124))
            x = column * width + 8
            y = 52 + row_index * height
            image.paste(face, (x, y))
            draw.text((x, y + 128), kind, fill="black", font=font)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, quality=92)


def _recording_context_caption(row: Mapping[str, Any]) -> str | None:
    context = row.get("recording_context")
    if not isinstance(context, Mapping):
        return None
    session_id = str(context.get("session_id") or "")
    if not session_id:
        return None
    slot = str(context.get("slot_id") or "?")
    at_seconds = float(context.get("encoded_at_seconds") or 0.0)
    fps = float(context.get("target_fps") or 0.0)
    match_kind = str(context.get("match_kind") or "")
    delta = int(context.get("frame_delta") or 0)
    time_delta_ms = float(context.get("source_time_delta_ms") or 0.0)
    match_text = (
        "exact"
        if match_kind == "exact"
        else f"nearest {time_delta_ms / 1000.0:.1f}s/{delta}f"
    )
    return f"video={session_id} {slot} @{at_seconds:.1f}s {fps:g}fps {match_text}"


def _case_context_caption(row: Mapping[str, Any]) -> str | None:
    parts: list[str] = []
    nomination_id = str(row.get("visit_nomination_id") or "").strip()
    if nomination_id:
        parts.append(f"visit={nomination_id}")
    recording = _recording_context_caption(row)
    if recording:
        parts.append(recording)
    return "  ".join(parts) if parts else None


def _unresolved_sheet(
    database: sqlite3.Connection,
    risk: Mapping[str, Any],
    candidate: Mapping[str, Any] | None,
    output: Path,
) -> None:
    width, height = 150, 168
    columns = 6
    image = Image.new("RGB", (columns * width, 56 + 2 * height), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    score = risk.get("top_half_score")
    score_text = "-" if score is None else f"{float(score):.3f}"
    created_at = risk.get("created_at")
    created_text = (
        "-"
        if created_at is None
        else dt.datetime.fromtimestamp(float(created_at), SITE_TIME_ZONE).strftime(
            "%m-%d %H:%M:%S"
        )
    )
    age_seconds = risk.get("top_half_age_seconds")
    age_text = (
        "-"
        if age_seconds is None
        else f"{float(age_seconds) / 3600.0:.1f}h"
    )
    draw.text(
        (8, 8),
        (
            f"unresolved {str(risk['encounter_id'])[:8]}  "
            f"time={created_text}  reason={risk['reason']}  "
            f"half={score_text} age={age_text}"
        ),
        fill="black",
        font=font,
    )
    context_caption = _case_context_caption(risk)
    if context_caption is not None:
        draw.text((8, 24), context_caption, fill="black", font=font)
    capture_id = str(risk["representative_capture_id"])
    query_items: list[tuple[str, Image.Image]] = [
        ("QUERY", _load_face(database, capture_id))
    ]
    context = _load_person_context(database, capture_id)
    if context is not None:
        query_items.append(("CTX", context))
    for column, (kind, face) in enumerate(query_items):
        face.thumbnail((124, 124))
        x = column * width + 8
        y = 52
        image.paste(face, (x, y))
        draw.text((x, y + 128), kind, fill="black", font=font)
    if candidate is None:
        draw.text(
            (8, 30 + height),
            "no comparable half profile",
            fill="black",
            font=font,
        )
    else:
        draw.text(
            (8, 30 + height),
            f"nearest {candidate['profile_id']} {candidate['state']}",
            fill="black",
            font=font,
        )
        for column, (kind, face) in enumerate(
            _profile_images(database, candidate, maximum=columns)
        ):
            face.thumbnail((124, 124))
            x = column * width + 8
            y = 52 + height
            image.paste(face, (x, y))
            draw.text((x, y + 128), kind, fill="black", font=font)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, quality=92)


def _return_sheet(
    database: sqlite3.Connection,
    event: Mapping[str, Any],
    profile: Mapping[str, Any],
    output: Path,
) -> None:
    """Render one automatic half return against its routed target profile."""
    width, height = 150, 168
    columns = 6
    image = Image.new("RGB", (columns * width, 56 + 2 * height), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    score = event.get("target_score")
    score_text = "-" if score is None else f"{float(score):.3f}"
    created_text = dt.datetime.fromtimestamp(
        float(event["created_at"]), SITE_TIME_ZONE
    ).strftime("%m-%d %H:%M:%S")
    age_seconds = event.get("target_age_seconds")
    age_text = (
        "-"
        if age_seconds is None
        else f"{float(age_seconds) / 3600.0:.1f}h"
    )
    draw.text(
        (8, 8),
        (
            f"return {str(event['encounter_id'])[:8]}  "
            f"time={created_text}  action={event['action']}  "
            f"half={score_text} age={age_text}"
        ),
        fill="black",
        font=font,
    )
    context_caption = _case_context_caption(event)
    if context_caption is not None:
        draw.text((8, 24), context_caption, fill="black", font=font)
    capture_id = str(event["representative_capture_id"])
    query_items: list[tuple[str, Image.Image]] = [
        ("QUERY", _load_face(database, capture_id))
    ]
    context = _load_person_context(database, capture_id)
    if context is not None:
        query_items.append(("CTX", context))
    for column, (kind, face) in enumerate(query_items):
        face.thumbnail((124, 124))
        x = column * width + 8
        y = 52
        image.paste(face, (x, y))
        draw.text((x, y + 128), kind, fill="black", font=font)
    draw.text(
        (8, 30 + height),
        f"target {profile['profile_id']} {profile['state']}",
        fill="black",
        font=font,
    )
    for column, (kind, face) in enumerate(
        _profile_images(database, profile, maximum=columns)
    ):
        face.thumbnail((124, 124))
        x = column * width + 8
        y = 52 + height
        image.paste(face, (x, y))
        draw.text((x, y + 128), kind, fill="black", font=font)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, quality=92)


def review_window(
    rows: list[Mapping[str, Any]],
    lifecycle: Mapping[str, Any],
    plan: Mapping[str, Any],
    *,
    start: float | None,
    end: float | None,
) -> dict[str, Any]:
    """Summarize one post-routing review window from full-history routing."""
    if start is not None and end is not None and end <= start:
        raise ValueError("review window end must be after start")

    by_encounter: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_encounter[str(row["encounter_id"])].append(row)
    encounter_start = {
        encounter_id: min(float(row["created_at"]) for row in encounter_rows)
        for encounter_id, encounter_rows in by_encounter.items()
    }
    profile_first_seen: dict[str, float] = {}
    profile_state: dict[str, str] = {}
    profile_roots: dict[str, str] = {}
    for profile in plan.get("profiles") or []:
        profile_id = str(profile["profile_id"])
        members = profile.get("encounter_ids") or []
        starts = [
            encounter_start[str(encounter_id)]
            for encounter_id in members
            if str(encounter_id) in encounter_start
        ]
        if starts:
            profile_first_seen[profile_id] = min(starts)
            profile_roots[profile_id] = str(members[0])
        profile_state[profile_id] = str(profile.get("state") or "")
    unresolved_by_encounter = {
        str(risk["encounter_id"]): risk
        for risk in plan.get("unresolved_risks") or []
    }

    events: list[dict[str, Any]] = []
    half_returns: list[dict[str, Any]] = []
    creations: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    full_matches: list[dict[str, Any]] = []
    action_counts: Counter[str] = Counter()

    for decision in lifecycle.get("trace") or []:
        encounter_id = str(decision["encounter_id"])
        created_at = encounter_start.get(encounter_id)
        if created_at is None:
            continue
        if start is not None and created_at < start:
            continue
        if end is not None and created_at >= end:
            continue
        encounter_rows = by_encounter[encounter_id]
        representative = _representative(encounter_rows)
        target = decision.get("target")
        ranked = [
            (str(candidate), float(score))
            for candidate, score in decision.get("half_best") or []
        ]
        target_score = None
        if isinstance(target, str) and target.startswith("half:"):
            target_score = next(
                (score for candidate, score in ranked if candidate == target),
                None,
            )
        event = {
            "encounter_id": encounter_id,
            "created_at": created_at,
            "action": str(decision["action"]),
            "reason": str(decision["reason"]),
            "target": target,
            "created_here": bool(decision["created_here"]),
            "strong": int(decision["strong"]),
            "representative_capture_id": str(representative["capture_id"]),
            "target_score": target_score,
        }
        if isinstance(target, str) and target.startswith("half:"):
            first_seen = profile_first_seen.get(target)
            event["target_root_encounter_id"] = profile_roots.get(target)
            event["target_state"] = profile_state.get(target)
            event["target_first_seen_at"] = first_seen
            event["target_age_seconds"] = (
                None if first_seen is None else max(0.0, created_at - first_seen)
            )
        elif target is None:
            risk = unresolved_by_encounter.get(encounter_id)
            if risk is not None:
                event.update(risk)
            candidate_id = event.get("top_half_profile_id")
            if candidate_id is not None:
                candidate_id = str(candidate_id)
                first_seen = profile_first_seen.get(candidate_id)
                event["top_half_state"] = profile_state.get(candidate_id)
                event["top_half_first_seen_at"] = first_seen
                event["top_half_age_seconds"] = (
                    None if first_seen is None else max(0.0, created_at - first_seen)
                )
        events.append(event)
        action_counts[event["action"]] += 1
        if isinstance(target, str) and target.startswith("half:"):
            if event["created_here"]:
                creations.append(event)
            else:
                half_returns.append(event)
        elif isinstance(target, str) and target.startswith("full:"):
            full_matches.append(event)
        elif target is None:
            unresolved.append(event)

    events.sort(key=lambda row: (float(row["created_at"]), str(row["encounter_id"])))
    half_returns.sort(key=lambda row: (float(row["created_at"]), str(row["encounter_id"])))
    creations.sort(key=lambda row: (float(row["created_at"]), str(row["encounter_id"])))
    full_matches.sort(key=lambda row: (float(row["created_at"]), str(row["encounter_id"])))
    return {
        "start": start,
        "end": end,
        "encounters": len(events),
        "events": events,
        "action_counts": dict(sorted(action_counts.items())),
        "half_returns": half_returns,
        "half_return_count": len(half_returns),
        "creations": creations,
        "creation_count": len(creations),
        "full_matches": full_matches,
        "full_match_count": len(full_matches),
        "unresolved": unresolved,
        "unresolved_count": len(unresolved),
    }


def _overview_sheets(
    database: sqlite3.Connection,
    profiles: list[Mapping[str, Any]],
    output: Path,
    *,
    per_sheet: int = 24,
) -> int:
    font = ImageFont.load_default()
    columns = 6
    width, height = 145, 166
    count = 0
    for offset in range(0, len(profiles), per_sheet):
        batch = profiles[offset : offset + per_sheet]
        rows = max(1, (len(batch) + columns - 1) // columns)
        sheet = Image.new("RGB", (columns * width, rows * height), "white")
        draw = ImageDraw.Draw(sheet)
        for index, profile in enumerate(batch):
            capture_ids = profile.get("representative_capture_ids") or profile.get(
                "reference_capture_ids"
            )
            if not capture_ids:
                continue
            face = _load_face(database, str(capture_ids[0]))
            face.thumbnail((120, 120))
            x = (index % columns) * width + 7
            y = (index // columns) * height + 5
            sheet.paste(face, (x, y))
            draw.text(
                (x, y + 124),
                f"{profile['profile_id']} {profile['state'][0].upper()} e={len(profile['encounter_ids'])}",
                fill="black",
                font=font,
            )
        count += 1
        path = output / "overview" / f"profiles-{count:02d}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(path, quality=92)
    return count


def _contact_sheets(
    sources: list[Path],
    output: Path,
    *,
    stem: str,
    per_sheet: int = 6,
) -> int:
    """Combine existing case sheets into compact review pages."""
    if not sources:
        return 0
    batches = [
        sources[offset : offset + per_sheet]
        for offset in range(0, len(sources), per_sheet)
    ]
    return _write_contact_sheet_batches(batches, output, stem=stem)


def _grouped_contact_sheets(
    source_groups: list[list[Path]],
    output: Path,
    *,
    stem: str,
    per_sheet: int = 10,
) -> int:
    """Render compact pages without splitting a review nomination when possible."""

    batches: list[list[Path]] = []
    current: list[Path] = []
    for group in source_groups:
        if not group:
            continue
        if current and len(current) + len(group) > per_sheet:
            batches.append(current)
            current = []
        if len(group) > per_sheet:
            if current:
                batches.append(current)
                current = []
            batches.extend(
                group[offset : offset + per_sheet]
                for offset in range(0, len(group), per_sheet)
            )
            continue
        current.extend(group)
    if current:
        batches.append(current)
    return _write_contact_sheet_batches(batches, output, stem=stem)


def _write_contact_sheet_batches(
    batches: list[list[Path]],
    output: Path,
    *,
    stem: str,
) -> int:
    if not batches:
        return 0
    columns = 2
    cell_width, cell_height = 920, 470
    count = 0
    for batch in batches:
        rows = max(1, (len(batch) + columns - 1) // columns)
        sheet = Image.new(
            "RGB",
            (columns * cell_width, rows * cell_height),
            "white",
        )
        for index, source in enumerate(batch):
            with Image.open(source) as opened:
                image = opened.convert("RGB")
            image.thumbnail((cell_width - 20, cell_height - 20))
            x = (index % columns) * cell_width + 10
            y = (index // columns) * cell_height + 10
            sheet.paste(image, (x, y))
        count += 1
        path = output / f"{stem}-{count:02d}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(path, quality=92)
    return count


def _review_window_summary(window: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Return bounded CLI metadata while manifest.json keeps full evidence."""
    if window is None:
        return None
    return {
        "start": window["start"],
        "end": window["end"],
        "encounters": window["encounters"],
        "action_counts": window["action_counts"],
        "half_return_count": window["half_return_count"],
        "creation_count": window["creation_count"],
        "full_match_count": window["full_match_count"],
        "unresolved_count": window["unresolved_count"],
        "visit_nomination_count": int(window.get("visit_nomination_count") or 0),
        "nominated_encounter_count": sum(
            len(row.get("encounter_ids") or [])
            for row in window.get("visit_nominations") or []
        ),
        "unassigned_visit_encounter_count": len(
            window.get("unassigned_visit_encounter_ids") or []
        ),
    }


def prepare_packet(
    gallery: Path,
    registry: Path,
    output: Path,
    *,
    candidate: Path = DEFAULT_CANDIDATE_PATH,
    review_start: float | None = None,
    review_end: float | None = None,
    recordings_root: Path | None = None,
) -> dict[str, Any]:
    gallery = gallery.resolve()
    registry = registry.resolve()
    candidate = candidate.resolve()
    output = output.resolve()
    if (output / "acceptance.json").exists():
        raise FileExistsError("review packet is already scored; use a new output directory")
    rows = _rows(gallery)
    backend_id, embedding_dim = gallery_embedding_namespace([rows])
    candidate_id, rules = rules_from_candidate(candidate)
    full = load_full_registry_references(
        registry,
        backend_id=backend_id,
        embedding_dim=embedding_dim,
        allow_missing=True,
    )
    lifecycle = route_half_lifecycle(
        [rows],
        full,
        rules=rules,
        candidate_id=candidate_id,
    )
    plan = review_plan(rows, lifecycle)
    window = None
    recording_context_summary = {
        "available": False,
        "requested": 0,
        "found": 0,
        "exact": 0,
        "nearest": 0,
        "missing": 0,
    }
    if review_start is not None or review_end is not None:
        window = review_window(
            rows,
            lifecycle,
            plan,
            start=review_start,
            end=review_end,
        )
        resolved_recordings = (
            default_automatic_recordings_dir()
            if recordings_root is None
            else recordings_root
        )
        locations, recording_context_summary = _recording_context_by_capture(
            rows,
            window["events"],
            resolved_recordings,
        )
        for event in window["events"]:
            context = locations.get(str(event["representative_capture_id"]))
            if context is not None:
                event["recording_context"] = context
        nominations, unassigned_encounters, encounter_to_nomination = (
            _visit_nominations(window)
        )
        window["visit_nominations"] = nominations
        window["visit_nomination_count"] = len(nominations)
        window["visit_nomination_gap_seconds"] = VISIT_NOMINATION_GAP_SECONDS
        window["unassigned_visit_encounter_ids"] = unassigned_encounters
        for collection in (
            window["events"],
            window["half_returns"],
            window["creations"],
            window["unresolved"],
        ):
            for event in collection:
                nomination_id = encounter_to_nomination.get(str(event["encounter_id"]))
                if nomination_id is not None:
                    event["visit_nomination_id"] = nomination_id

    output.mkdir(parents=True, exist_ok=True)
    overview_sheets = 0
    pair_sheets = 0
    nearest_pair_sheets = 0
    unresolved_sheets = 0
    profile_sheets = 0
    window_return_sheets = 0
    window_creation_sheets = 0
    window_overview_sheets = {
        "returns": 0,
        "visits": 0,
        "unresolved": 0,
        "created": 0,
    }
    window_return_paths: list[Path] = []
    window_event_paths: dict[str, Path] = {}
    profiles_by_id = {row["profile_id"]: row for row in plan["profiles"]}
    with closing(sqlite3.connect(gallery)) as database:
        if window is None:
            for profile in plan["profiles"]:
                _sheet(
                    database,
                    profile,
                    output / "profiles" / f"{profile['profile_id'].replace(':', '_')}.jpg",
                )
                profile_sheets += 1
            overview_sheets = _overview_sheets(database, plan["profiles"], output)
            for index, risk in enumerate(plan["pair_risks"][:50], 1):
                left = profiles_by_id[str(risk["left_profile_id"])]
                right = profiles_by_id[str(risk["right_profile_id"])]
                _pair_sheet(
                    database,
                    left,
                    right,
                    risk,
                    output / "pairs" / f"risk-{index:03d}.jpg",
                )
                pair_sheets += 1
            for index, risk in enumerate(plan["nearest_pair_risks"], 1):
                left = profiles_by_id[str(risk["left_profile_id"])]
                right = profiles_by_id[str(risk["right_profile_id"])]
                _pair_sheet(
                    database,
                    left,
                    right,
                    risk,
                    output / "nearest" / f"pair-{index:03d}.jpg",
                )
                nearest_pair_sheets += 1
            for risk in plan["unresolved_risks"]:
                profile_id = risk.get("top_half_profile_id")
                unresolved_sheets += 1
                _unresolved_sheet(
                    database,
                    risk,
                    (
                        profiles_by_id[str(profile_id)]
                        if profile_id in profiles_by_id
                        else None
                    ),
                    output / "unresolved" / f"case-{unresolved_sheets:03d}.jpg",
                )
                if unresolved_sheets >= 50:
                    break
        else:
            for event in window["half_returns"]:
                profile_id = str(event["target"])
                profile = profiles_by_id.get(profile_id)
                if profile is None:
                    continue
                path = output / "window" / "returns" / f"{event['encounter_id']}.jpg"
                _return_sheet(
                    database,
                    event,
                    profile,
                    path,
                )
                window_return_paths.append(path)
                window_event_paths[str(event["encounter_id"])] = path
                window_return_sheets += 1
            for risk in window["unresolved"]:
                profile_id = risk.get("top_half_profile_id")
                path = output / "window" / "unresolved" / f"{risk['encounter_id']}.jpg"
                _unresolved_sheet(
                    database,
                    risk,
                    (
                        profiles_by_id[str(profile_id)]
                        if profile_id in profiles_by_id
                        else None
                    ),
                    path,
                )
                window_event_paths[str(risk["encounter_id"])] = path
                unresolved_sheets += 1
            for event in window["creations"]:
                profile_id = str(event["target"])
                profile = profiles_by_id.get(profile_id)
                if profile is None:
                    continue
                path = output / "window" / "created" / f"{profile_id.replace(':', '_')}.jpg"
                created_text = dt.datetime.fromtimestamp(
                    float(event["created_at"]), SITE_TIME_ZONE
                ).strftime("%m-%d %H:%M:%S")
                case_caption = _case_context_caption(event)
                subtitle = f"created {created_text}"
                if case_caption is not None:
                    subtitle = f"{subtitle}  {case_caption}"
                _sheet(
                    database,
                    profile,
                    path,
                    subtitle=subtitle,
                )
                window_event_paths[str(event["encounter_id"])] = path
                window_creation_sheets += 1
            overview = output / "window" / "overview"
            event_by_id = {
                str(event["encounter_id"]): event
                for event in window.get("events") or []
            }
            visit_path_groups: list[tuple[float, list[Path]]] = []
            for nomination in window.get("visit_nominations") or []:
                group_paths: list[Path] = []
                for encounter_id in nomination.get("encounter_ids") or []:
                    path = window_event_paths.get(str(encounter_id))
                    if path is not None:
                        group_paths.append(path)
                if group_paths:
                    visit_path_groups.append(
                        (float(nomination["first_created_at"]), group_paths)
                    )
            for encounter_id in window.get("unassigned_visit_encounter_ids") or []:
                path = window_event_paths.get(str(encounter_id))
                event = event_by_id.get(str(encounter_id))
                if path is not None and event is not None:
                    visit_path_groups.append((float(event["created_at"]), [path]))
            visit_path_groups.sort(key=lambda item: item[0])
            window_overview_sheets = {
                "returns": _contact_sheets(
                    window_return_paths,
                    overview,
                    stem="returns",
                    per_sheet=8,
                ),
                "visits": _grouped_contact_sheets(
                    [paths for _created_at, paths in visit_path_groups],
                    overview,
                    stem="visits",
                    per_sheet=10,
                ),
                # Kept as explicit zero-valued compatibility keys. The visit
                # overview supersedes these category-only coarse pages; exact
                # unresolved/creation detail sheets remain available.
                "unresolved": 0,
                "created": 0,
            }

    manifest = {
        "candidate_id": candidate_id,
        "routing_input_captures": lifecycle["routing_input_captures"],
        "full_profiles_loaded": lifecycle["full_profiles_loaded"],
        "half_profiles": lifecycle["half_profiles"],
        "locked_half_profiles": lifecycle["locked_half_profiles"],
        "profile_review_order": [row["profile_id"] for row in plan["profiles"]],
        "profiles": plan["profiles"],
        "pair_risks": plan["pair_risks"],
        "nearest_pair_risks": plan["nearest_pair_risks"],
        "unresolved_risks": plan["unresolved_risks"],
        "overview_sheets": overview_sheets,
        "pair_sheets": pair_sheets,
        "nearest_pair_sheets": nearest_pair_sheets,
        "unresolved_sheets": unresolved_sheets,
        "profile_sheets": profile_sheets,
        "window_return_sheets": window_return_sheets,
        "window_creation_sheets": window_creation_sheets,
        "window_overview_sheets": window_overview_sheets,
        "recording_context_summary": recording_context_summary,
        "review_window": window,
        "source": {
            "gallery": str(gallery),
            "gallery_sha256": _sha256(gallery),
            "registry": str(registry),
            "registry_sha256": _sha256(registry),
            "candidate": str(candidate),
            "candidate_sha256": _sha256(candidate),
            "recordings_root": str(
                (
                    default_automatic_recordings_dir()
                    if recordings_root is None
                    else recordings_root
                ).expanduser().resolve()
            ),
        },
        "scope": (
            "Post-routing visual-review packet. Profile sheets contain exact frozen "
            "references plus one deterministic representative crop per admitted "
            "encounter. Cross-profile similarities rank possible splits/duplicates. "
            "Unresolved encounters are ranked against their nearest half profile. "
            "When a review window is supplied, routing still uses full history but "
            "only window-specific half returns, unresolved cases and creations are "
            "rendered. Exact retained recording context is attached by source frame "
            "key when available. Review never routes identity decisions."
        ),
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def _review_ids(values: Any, field: str) -> list[str]:
    """Never treat mapping keys or characters of a string as reviewed IDs."""
    if not isinstance(values, list) or any(
        not isinstance(value, str) or not value.strip() for value in values
    ):
        raise ValueError(f"{field} requires a list of nonempty string IDs")
    return values


def score_third_visit_convergence(
    rows: list[Mapping[str, Any]],
    profiles: list[Mapping[str, Any]],
    *,
    confirmed_same_groups: list[list[str]],
    unresolved_groups: list[list[str]],
    minimum_visits: int = 3,
) -> dict[str, Any]:
    """Score reviewed person-level convergence without affecting routing.

    Confirmed groups are downstream review truth saying several automatic
    profiles belong to one person. Unresolved groups are excluded from the
    denominator rather than forced to same/different. Every unmentioned profile
    is treated as its own reviewed person. A person succeeds when the first
    ``minimum_visits`` retained identity-evidence encounters all route to one
    automatic profile.
    """
    if type(minimum_visits) is not int or minimum_visits < 1:
        raise ValueError("minimum_visits must be a positive integer")
    profile_by_id = {str(profile["profile_id"]): profile for profile in profiles}
    if len(profile_by_id) != len(profiles):
        raise ValueError("profile ids must be unique")

    encounter_time: dict[str, float] = {}
    for row in rows:
        encounter_id = str(row["encounter_id"])
        created_at = float(row["created_at"])
        encounter_time[encounter_id] = min(
            encounter_time.get(encounter_id, created_at),
            created_at,
        )

    claimed: set[str] = set()

    def normalize_groups(raw_groups: list[list[str]], label: str) -> list[list[str]]:
        if not isinstance(raw_groups, list):
            raise ValueError(f"{label} requires a list of review groups")
        normalized: list[list[str]] = []
        for raw_group in raw_groups:
            group = _review_ids(raw_group, label)
            if not group:
                raise ValueError(f"{label} groups must not be empty")
            if len(set(group)) != len(group):
                raise ValueError(f"{label} group contains duplicate profile ids")
            unknown = [profile_id for profile_id in group if profile_id not in profile_by_id]
            if unknown:
                raise ValueError(f"{label} group contains unknown profiles: {unknown}")
            overlap = [profile_id for profile_id in group if profile_id in claimed]
            if overlap:
                raise ValueError(f"review groups overlap: {overlap}")
            claimed.update(group)
            normalized.append(group)
        return normalized

    confirmed = normalize_groups(confirmed_same_groups, "confirmed_same")
    unresolved = normalize_groups(unresolved_groups, "unresolved")

    scored_groups = confirmed + [
        [profile_id]
        for profile_id in sorted(profile_by_id)
        if profile_id not in claimed
    ]

    def group_events(group: list[str]) -> list[tuple[float, str, str]]:
        events: list[tuple[float, str, str]] = []
        for profile_id in group:
            for encounter_id in profile_by_id[profile_id].get("encounter_ids") or []:
                encounter = str(encounter_id)
                if encounter not in encounter_time:
                    raise ValueError(
                        f"profile {profile_id} references missing encounter {encounter}"
                    )
                events.append((encounter_time[encounter], profile_id, encounter))
        events.sort(key=lambda item: (item[0], item[2], item[1]))
        return events

    eligible: list[dict[str, Any]] = []
    for group in scored_groups:
        events = group_events(group)
        if len(events) < minimum_visits:
            continue
        first = events[:minimum_visits]
        profiles_seen = [profile_id for _time, profile_id, _encounter in first]
        success = len(set(profiles_seen)) == 1
        eligible.append(
            {
                "profiles": group,
                "visits": len(events),
                "first_visit_profiles": profiles_seen,
                "success": success,
            }
        )

    unresolved_eligible = []
    for group in unresolved:
        events = group_events(group)
        if len(events) >= minimum_visits:
            unresolved_eligible.append(
                {
                    "profiles": group,
                    "visits": len(events),
                }
            )

    successes = sum(bool(person["success"]) for person in eligible)
    failures = [person for person in eligible if not person["success"]]
    return {
        "minimum_visits": minimum_visits,
        "scope": "Retained tracker encounters, not independently witnessed physical visits. "
                 "Unmentioned profiles count as separate people.",
        "unmentioned_profiles": len(profile_by_id) - len(claimed),
        "scored_people": len(eligible),
        "successful_people": successes,
        "failed_people": len(failures),
        "convergence_rate": successes / len(eligible) if eligible else None,
        "unresolved_people_excluded": len(unresolved_eligible),
        "failures": failures,
        "unresolved": unresolved_eligible,
    }


def score_reviewed_return_purity(
    profiles: list[Mapping[str, Any]],
    *,
    audited_profile_ids: list[str] | None = None,
    audited_return_encounter_ids: list[str] | None = None,
    wrong_return_admissions: int | None = None,
    wrong_return_encounter_ids: list[str] | None = None,
    confidence: float = 0.95,
    target_wrong_rate: float = 0.001,
) -> dict[str, Any]:
    """Count reviewed automatic returns and bound a zero-error wrong-join rate.

    Frozen historical audits may identify complete reviewed profiles. Growing
    histories should identify exact reviewed return encounter IDs so later
    admissions to an already-reviewed profile cannot be counted silently.
    An audit scope is not a verdict: supply an explicit count or list of wrong
    returns, even for zero. The zero-error bound assumes independent trials.
    The scorer cannot establish independence from routing or review labels.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between zero and one")
    if not 0.0 < target_wrong_rate < 1.0:
        raise ValueError("target_wrong_rate must be between zero and one")

    profile_by_id = {str(profile["profile_id"]): profile for profile in profiles}
    if len(profile_by_id) != len(profiles):
        raise ValueError("profile ids must be unique")

    has_profile_scope = audited_profile_ids is not None
    has_return_scope = audited_return_encounter_ids is not None
    if has_profile_scope == has_return_scope:
        raise ValueError(
            "supply exactly one of audited_profile_ids or "
            "audited_return_encounter_ids"
        )

    selected_returns: list[tuple[str, str, Mapping[str, Any]]] = []
    audited_profile_count = 0
    audit_scope = "profiles"
    if audited_profile_ids is not None:
        normalized_profiles = _review_ids(audited_profile_ids, "audited_profile_ids")
        if len(set(normalized_profiles)) != len(normalized_profiles):
            raise ValueError("audited profile ids must be unique")
        unknown = [
            profile_id
            for profile_id in normalized_profiles
            if profile_id not in profile_by_id
        ]
        if unknown:
            raise ValueError(f"audited profile ids contain unknown profiles: {unknown}")
        audited_profile_count = len(normalized_profiles)
        for profile_id in normalized_profiles:
            for index, admission in enumerate(
                profile_by_id[profile_id].get("admissions") or []
            ):
                if bool(admission.get("created_here")):
                    continue
                encounter_id = str(
                    admission.get("encounter_id") or f"legacy:{profile_id}:{index}"
                )
                selected_returns.append((encounter_id, profile_id, admission))
    else:
        audit_scope = "return_encounters"
        return_by_encounter: dict[str, tuple[str, Mapping[str, Any]]] = {}
        for profile_id, profile in profile_by_id.items():
            for admission in profile.get("admissions") or []:
                if bool(admission.get("created_here")):
                    continue
                encounter_id = str(admission.get("encounter_id") or "")
                if not encounter_id:
                    raise ValueError(
                        f"profile {profile_id} has return without encounter id"
                    )
                if encounter_id in return_by_encounter:
                    raise ValueError(
                        f"return encounter appears in multiple profiles: {encounter_id}"
                    )
                return_by_encounter[encounter_id] = (profile_id, admission)
        normalized_returns = _review_ids(audited_return_encounter_ids, "audited_return_encounter_ids")
        if len(set(normalized_returns)) != len(normalized_returns):
            raise ValueError("audited return encounter ids must be unique")
        unknown = [
            encounter_id
            for encounter_id in normalized_returns
            if encounter_id not in return_by_encounter
        ]
        if unknown:
            raise ValueError(
                f"audited return encounter ids contain unknown returns: {unknown}"
            )
        selected_returns = [
            (encounter_id, *return_by_encounter[encounter_id])
            for encounter_id in normalized_returns
        ]

    if wrong_return_encounter_ids is not None:
        if audited_return_encounter_ids is None:
            raise ValueError(
                "wrong_return_encounter_ids require audited_return_encounter_ids"
            )
        normalized_wrong_ids = _review_ids(wrong_return_encounter_ids, "wrong_return_encounter_ids")
        if len(set(normalized_wrong_ids)) != len(normalized_wrong_ids):
            raise ValueError("wrong return encounter ids must be unique")
        audited_set = {encounter_id for encounter_id, _pid, _a in selected_returns}
        outside = [
            encounter_id
            for encounter_id in normalized_wrong_ids
            if encounter_id not in audited_set
        ]
        if outside:
            raise ValueError(
                f"wrong return encounter ids are not audited returns: {outside}"
            )
        if wrong_return_admissions is not None:
            raise ValueError(
                "do not combine wrong_return_admissions with exact wrong return ids"
            )
        wrong_return_admissions = len(normalized_wrong_ids)
    elif wrong_return_admissions is None:
        raise ValueError("supply wrong_return_admissions or wrong_return_encounter_ids")
    elif type(wrong_return_admissions) is not int or wrong_return_admissions < 0:
        raise ValueError("wrong_return_admissions must be a nonnegative integer")

    return_admissions = len(selected_returns)
    returning_profiles = len({pid for _eid, pid, _admission in selected_returns})
    if has_return_scope:
        audited_profile_count = returning_profiles
    action_counts: dict[str, int] = defaultdict(int)
    for _encounter_id, _profile_id, admission in selected_returns:
        action_counts[str(admission.get("action") or "unknown")] += 1
    if wrong_return_admissions > return_admissions:
        raise ValueError("wrong admissions cannot exceed reviewed return admissions")

    observed_wrong_rate = (
        wrong_return_admissions / return_admissions if return_admissions else None
    )
    alpha = 1.0 - confidence
    zero_error_upper = (
        1.0 - alpha ** (1.0 / return_admissions)
        if return_admissions and wrong_return_admissions == 0
        else None
    )
    independent_zero_error_admissions_needed = math.ceil(
        math.log(alpha) / math.log(1.0 - target_wrong_rate)
    )
    bound_meets_target = (
        None if zero_error_upper is None else zero_error_upper <= target_wrong_rate
    )
    return {
        "audit_scope": audit_scope,
        "audited_profiles": audited_profile_count,
        "reviewed_return_admissions": return_admissions,
        "additional_returns_to_same_profile": return_admissions - returning_profiles,
        "wrong_return_admissions": wrong_return_admissions,
        "observed_wrong_rate": observed_wrong_rate,
        "confidence": confidence,
        "zero_error_one_sided_upper_bound": zero_error_upper,
        "target_wrong_rate": target_wrong_rate,
        "independent_bound_meets_target": bound_meets_target,
        # Preserve negative decisions. A favorable bound alone is not a pass.
        "target_statistically_established": False if bound_meets_target is False else None,
        "independent_zero_error_admissions_needed": independent_zero_error_admissions_needed,
        "action_counts": dict(sorted(action_counts.items())),
        "independence_caution": (
            "The binomial bound assumes independent admissions. Repeated visits "
            "from the same people can be correlated, so this bound is optimistic "
            "unless independence is justified."
        ),
    }


def score_physical_return_visits(
    review_window: Mapping[str, Any],
    *,
    reviewed_visits: list[Mapping[str, Any]],
    unresolved_visits: list[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Score reviewed physical return visits after routing.

    Visit labels are evaluation truth only. A reviewed visit succeeds when at
    least one encounter reuses an accepted identity target and no encounter is
    automatically assigned to a different identity or creates a new profile.
    Clear visits independently observed with no retained crop count as misses.
    Unresolved visit labels are validated and excluded from the denominator.
    Use root:<founding encounter> for comparisons across candidates: half:NNNN
    is only a replay-local ordinal and can shift after a single deferral.
    """
    if unresolved_visits is None:
        unresolved_visits = []
    for visits in (reviewed_visits, unresolved_visits):
        if not isinstance(visits, list) or any(not isinstance(v, Mapping) for v in visits):
            raise ValueError("physical visits require a list of review objects")
    accepted = {
        target for visit in reviewed_visits
        for target in _review_ids(visit.get("accepted_targets", []), "accepted_targets")
    }
    root_bound = any(t.startswith("root:") for t in accepted)
    if root_bound and any(t.startswith("half:") for t in accepted):
        raise ValueError("do not mix founding roots and replay-local half targets")
    targets_by_encounter: dict[str, str | None] = {}
    creations: set[str] = set()
    for key in ("half_returns", "creations", "full_matches"):
        for event in review_window.get(key) or []:
            encounter_id = str(event["encounter_id"])
            if encounter_id in targets_by_encounter:
                raise ValueError(
                    f"review window contains duplicate encounter {encounter_id}"
                )
            target = event.get("target")
            if key == "creations" and not target:
                raise ValueError("a creation requires its new profile target")
            if root_bound and str(target).startswith("half:"):
                root = event.get("target_root_encounter_id")
                if not root:
                    raise ValueError("missing founding root for half target")
                target = f"root:{root}"
            targets_by_encounter[encounter_id] = (
                None if target is None else str(target)
            )
            if key == "creations":
                creations.add(encounter_id)
    for event in review_window.get("unresolved") or []:
        encounter_id = str(event["encounter_id"])
        if encounter_id in targets_by_encounter:
            raise ValueError(
                f"review window contains duplicate encounter {encounter_id}"
            )
        targets_by_encounter[encounter_id] = None

    claimed_encounters: set[str] = set()
    claimed_visit_ids: set[str] = set()

    def normalize_visit(
        raw: Mapping[str, Any],
        *,
        require_targets: bool,
    ) -> tuple[str, list[str], list[str]]:
        visit_id = raw.get("visit_id")
        if not isinstance(visit_id, str) or not visit_id.strip():
            raise ValueError("physical visit requires visit_id")
        if visit_id in claimed_visit_ids:
            raise ValueError(f"duplicate physical visit id: {visit_id}")
        claimed_visit_ids.add(visit_id)

        encounter_ids = _review_ids(raw.get("encounter_ids", []), "encounter_ids")
        if not isinstance(raw.get("no_retained_capture", False), bool):
            raise ValueError("no_retained_capture must be a boolean")
        if raw.get("no_retained_capture") is True:
            if encounter_ids:
                raise ValueError("no_retained_capture conflicts with supplied encounters")
            if not raw.get("observed_at"):
                raise ValueError("no_retained_capture requires an independent observed_at time")
            observed = dt.datetime.fromisoformat(str(raw["observed_at"]))
            if observed.utcoffset() is None:
                raise ValueError("observed_at requires a UTC offset")
            start, end = review_window.get("start"), review_window.get("end")
            if start is None or end is None or not start <= observed.timestamp() < end:
                raise ValueError("no-capture visit requires observed_at in a bounded review window")
        elif not encounter_ids:
            raise ValueError(f"physical visit {visit_id} requires encounter_ids")
        if len(set(encounter_ids)) != len(encounter_ids):
            raise ValueError(f"physical visit {visit_id} repeats an encounter")
        unknown = [
            encounter_id
            for encounter_id in encounter_ids
            if encounter_id not in targets_by_encounter
        ]
        if unknown:
            raise ValueError(
                f"physical visit {visit_id} contains encounters outside review window: {unknown}"
            )
        overlap = [
            encounter_id
            for encounter_id in encounter_ids
            if encounter_id in claimed_encounters
        ]
        if overlap:
            raise ValueError(
                f"physical visit encounter appears in multiple groups: {overlap}"
            )
        claimed_encounters.update(encounter_ids)

        accepted_targets = _review_ids(raw.get("accepted_targets", []), "accepted_targets")
        if require_targets and not accepted_targets:
            raise ValueError(
                f"reviewed physical visit {visit_id} requires accepted_targets"
            )
        if len(set(accepted_targets)) != len(accepted_targets):
            raise ValueError(
                f"physical visit {visit_id} repeats an accepted target"
            )
        return visit_id, encounter_ids, accepted_targets

    scored: list[dict[str, Any]] = []
    for raw in reviewed_visits:
        visit_id, encounter_ids, accepted_targets = normalize_visit(
            raw,
            require_targets=True,
        )
        automatic_targets = [
            targets_by_encounter[encounter_id]
            for encounter_id in encounter_ids
            if targets_by_encounter[encounter_id] is not None
        ]
        created_targets = {
            targets_by_encounter[eid] for eid in encounter_ids if eid in creations
        }
        reused = any(
            target in accepted_targets and target not in created_targets
            for target in automatic_targets
        )
        wrong_targets = sorted(
            {
                target
                for target in automatic_targets
                if target not in accepted_targets
            }
        )
        success = reused and not wrong_targets and not created_targets
        scored.append(
            {
                "visit_id": visit_id,
                "encounter_ids": encounter_ids,
                "accepted_targets": accepted_targets,
                "automatic_targets": automatic_targets,
                "created_targets": sorted(created_targets),
                "no_retained_capture": not encounter_ids,
                "reused_expected_identity": reused,
                "wrong_automatic_targets": wrong_targets,
                "success": success,
            }
        )

    excluded: list[dict[str, Any]] = []
    for raw in unresolved_visits:
        visit_id, encounter_ids, _accepted_targets = normalize_visit(
            raw,
            require_targets=False,
        )
        excluded.append(
            {
                "visit_id": visit_id,
                "encounter_ids": encounter_ids,
            }
        )

    successes = sum(bool(visit["success"]) for visit in scored)
    failures = [visit for visit in scored if not visit["success"]]
    return {
        "half_target_key": "founding_encounter" if root_bound else "replay_local",
        "scored_visits": len(scored),
        "successful_visits": successes,
        "failed_visits": len(failures),
        "reuse_rate": successes / len(scored) if scored else None,
        "visits_without_retained_capture": sum(v["no_retained_capture"] for v in scored),
        "visits_with_new_profiles": sum(bool(v["created_targets"]) for v in scored),
        "unassigned_window_encounters": len(targets_by_encounter) - len(claimed_encounters),
        "unresolved_visits_excluded": len(excluded),
        "failures": failures,
        "visits": scored,
        "unresolved": excluded,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gallery", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, default=DEFAULT_CANDIDATE_PATH)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--recordings-root",
        type=Path,
        help=(
            "Optional automatic-recording archive root for exact source-frame "
            "context. Defaults to the configured repository recording archive."
        ),
    )
    parser.add_argument(
        "--review-start",
        help="Optional inclusive ISO-8601 review-window start with UTC offset.",
    )
    parser.add_argument(
        "--review-end",
        help="Optional exclusive ISO-8601 review-window end with UTC offset.",
    )
    parser.add_argument(
        "--review-partition",
        type=Path,
        help=(
            "Optional downstream review JSON with person groups, exact return "
            "audits and/or physical return visits. Writes acceptance.json "
            "beside the packet."
        ),
    )
    args = parser.parse_args()
    def parse_review_time(value: str | None) -> float | None:
        if value is None:
            return None
        parsed = dt.datetime.fromisoformat(value)
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError("review window times must include a UTC offset")
        return parsed.timestamp()

    result = prepare_packet(
        args.gallery,
        args.registry,
        args.output,
        candidate=args.candidate,
        review_start=parse_review_time(args.review_start),
        review_end=parse_review_time(args.review_end),
        recordings_root=args.recordings_root,
    )
    acceptance = None
    if args.review_partition is not None:
        partition = json.loads(args.review_partition.read_text(encoding="utf-8-sig"))
        if not isinstance(partition, dict):
            raise ValueError("review partition must be a JSON object")
        person_partition_present = any(
            key in partition
            for key in ("confirmed_same_groups", "unresolved_groups", "minimum_visits")
        )
        acceptance = (
            score_third_visit_convergence(
                _rows(args.gallery),
                result["profiles"],
                confirmed_same_groups=partition.get("confirmed_same_groups", []),
                unresolved_groups=partition.get("unresolved_groups", []),
                minimum_visits=partition.get("minimum_visits", 3),
            )
            if person_partition_present
            else {}
        )
        audited_profile_ids = partition.get("audited_profile_ids")
        audited_return_ids = partition.get("audited_return_encounter_ids")
        if audited_profile_ids is not None or audited_return_ids is not None:
            acceptance["reviewed_return_purity"] = score_reviewed_return_purity(
                result["profiles"],
                audited_profile_ids=audited_profile_ids,
                audited_return_encounter_ids=audited_return_ids,
                wrong_return_admissions=partition.get("wrong_return_admissions"),
                wrong_return_encounter_ids=partition.get("wrong_return_encounter_ids"),
                confidence=float(partition.get("purity_confidence", 0.95)),
                target_wrong_rate=float(
                    partition.get("target_wrong_rate", 0.001)
                ),
            )
        physical_visits = partition.get("physical_return_visits")
        unresolved_physical_visits = partition.get("unresolved_physical_visits")
        if physical_visits is not None or unresolved_physical_visits is not None:
            if result.get("review_window") is None:
                raise ValueError(
                    "physical return visit scoring requires --review-start or --review-end"
                )
            acceptance["physical_return_reuse"] = score_physical_return_visits(
                result["review_window"],
                reviewed_visits=physical_visits if physical_visits is not None else [],
                unresolved_visits=unresolved_physical_visits,
            )
        (args.output / "acceptance.json").write_text(
            json.dumps(acceptance, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(json.dumps({
        "candidate_id": result["candidate_id"],
        "routing_input_captures": result["routing_input_captures"],
        "full_profiles_loaded": result["full_profiles_loaded"],
        "half_profiles": result["half_profiles"],
        "locked_half_profiles": result["locked_half_profiles"],
        "profile_sheets": result["profile_sheets"],
        "pair_risks": len(result["pair_risks"]),
        "overview_sheets": result["overview_sheets"],
        "pair_sheets": result["pair_sheets"],
        "nearest_pair_sheets": result["nearest_pair_sheets"],
        "unresolved_sheets": result["unresolved_sheets"],
        "window_return_sheets": result["window_return_sheets"],
        "window_creation_sheets": result["window_creation_sheets"],
        "window_overview_sheets": result["window_overview_sheets"],
        "recording_context_summary": result["recording_context_summary"],
        "review_window": _review_window_summary(result["review_window"]),
        "third_visit_convergence": acceptance,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
