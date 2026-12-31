"""Bounded sample selection and reversible anonymous profile suggestions.

These are capture/review policies, not calibrated identity probabilities. A
suggestion never changes enrollment, attendance, or the explicit review graph.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np


VIEWS = (("center", "Forward"), ("left", "Left-facing"), ("right", "Right-facing"))
PROFILE_MATCH_THRESHOLD = 0.5
PROFILE_MATCH_MARGIN = 0.06
SAMPLE_IMPROVEMENT = 0.05
CAPTURE_CONTRACT = "native-alignment-footprint-v2"
MIN_CAPTURE_FACE_SIDE_PX = 80
MIN_CAPTURE_EYE_SPAN_PX = 32
MIN_CAPTURE_LANDMARK_CONFIDENCE = 0.8
MAX_CAPTURE_CHROMA_NOISE_RATIO = 1.8


def source_box(value: str | Sequence[float] | None) -> Sequence[float] | None:
    """Validate native pixel bounds at capture and when reading archived JSON."""
    try:
        box = json.loads(value) if isinstance(value, str) else value
        if (
            isinstance(box, (tuple, list)) and len(box) == 4
            and all(not isinstance(v, bool) and math.isfinite(v) for v in box)
            and box[0] < box[2] and box[1] < box[3]
        ):
            return box
    except (ValueError, TypeError, OverflowError):
        pass
    return None


def stored_face_on_track(row: Mapping[str, Any]) -> bool:
    try:
        return face_on_track(row["face_bbox_json"], row["track_bbox_json"])
    except (KeyError, IndexError):  # dict and sqlite3.Row, respectively
        return False


def face_on_track(
    face: str | Sequence[float] | None, body: str | Sequence[float] | None,
) -> bool:
    """Allow clipped edges, but never seed a track from a bystander's face."""
    face, body = source_box(face), source_box(body)
    if face is None or body is None:
        return False
    left, top, right, bottom = face
    return (
        left < right and top < bottom
        and body[0] <= (left + right) / 2 < body[2]
        and body[1] <= (top + bottom) / 2 < body[3]
    )


def sample_quality(
    metrics: Mapping[str, Any],
    face_bbox: Sequence[float] | None,
    confidence: float = 1.0,
) -> dict[str, Any]:
    """Apply capture floors before ranking the remaining useful samples.

    The pilot floors use native geometry and standardized face-region pixels.
    A weighted rank cannot compensate for a failed floor.
    """
    def value(key: str, default: float = 0.0) -> float:
        raw = metrics.get(key, default)
        return float(raw) if isinstance(raw, (int, float)) and np.isfinite(raw) else default

    size = value("min_face_side_px")
    if size <= 0 and face_bbox is not None:
        size = min(face_bbox[2] - face_bbox[0], face_bbox[3] - face_bbox[1])
    eye_span = value("inter_eye_distance_px")
    if metrics.get("source_face_landmarks") is not None:
        try:
            points = np.asarray(metrics["source_face_landmarks"], dtype=np.float64)
            eye_span = (float(np.linalg.norm(points[1] - points[0]))
                        if points.ndim == 2 and points.shape[0] >= 2 and points.shape[1] == 2
                        and np.isfinite(points[:2]).all() else 0.0)
        except (TypeError, ValueError):
            eye_span = 0.0
    measured = all(
        isinstance(metrics.get(key), (int, float)) and np.isfinite(metrics[key])
        for key in ("aligned_laplacian_var", "aligned_mean_luma", "aligned_min_half_luma",
                    "aligned_max_half_luma", "aligned_black_clip_ratio", "aligned_white_clip_ratio",
                    "aligned_chroma_noise_ratio")
    )
    blur = max(0.0, value("aligned_laplacian_var", value("laplacian_var")))
    luma = value("aligned_mean_luma", value("mean_luma"))
    black = max(0.0, min(1.0, value("aligned_black_clip_ratio", value("black_clip_ratio"))))
    white = max(0.0, min(1.0, value("aligned_white_clip_ratio", value("white_clip_ratio"))))
    score = (
        0.30 * max(0.0, min(1.0, confidence))
        + 0.25 * blur / (blur + 45.0)
        + 0.25 * max(0.0, min(1.0, size / 112.0))
        + 0.20 * max(0.0, 1.0 - abs(luma - 135.0) / 135.0)
    ) * (1.0 - max(black, white))
    defects = []
    if not measured:
        defects.append("Quality not measured")
    if value("aligned_min_half_luma", luma) < 45:
        defects.append("Low light")
    if value("aligned_max_half_luma", luma) > 205:
        defects.append("Too bright")
    if blur < 40:
        defects.append("Low sharpness")
    if value("aligned_chroma_noise_ratio") > MAX_CAPTURE_CHROMA_NOISE_RATIO:
        defects.append("Color noise")
    if size < MIN_CAPTURE_FACE_SIDE_PX or eye_span < MIN_CAPTURE_EYE_SPAN_PX:
        defects.append("Small native face")
    if not np.isfinite(confidence) or confidence < MIN_CAPTURE_LANDMARK_CONFIDENCE:
        defects.append("Uncertain landmarks")
    if max(black, white) > 0.1:
        defects.append("Clipped lighting")
    if value("edge_touch_ratio") > 0:
        defects.append("Frame edge")
    return {
        "eligible": not defects,
        "selection_score": round(float(score), 4),
        "native_face_side_px": int(size),
        "sharpness": round(blur, 4),
        "mean_luma": round(luma, 4),
        "defects": defects,
        "view": str(metrics.get("capture_view") or "unknown"),
    }


def _eye_nose_metrics(landmarks: np.ndarray | None) -> tuple[str, float] | None:
    if landmarks is None:
        return None
    points = landmarks if isinstance(landmarks, np.ndarray) else np.asarray(landmarks, dtype=np.float32)
    if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] != 2:
        return None
    x0, y0 = float(points[0, 0]), float(points[0, 1])
    x1, y1 = float(points[1, 0]), float(points[1, 1])
    x2, y2 = float(points[2, 0]), float(points[2, 1])
    isfinite = math.isfinite
    if not (isfinite(x0) and isfinite(y0) and isfinite(x1) and isfinite(y1) and isfinite(x2) and isfinite(y2)):
        return None
    dx = x1 - x0
    dy = y1 - y0
    span_sq = dx * dx + dy * dy
    if span_sq <= 0.0:
        return None
    offset = ((x2 - 0.5 * (x0 + x1)) * dx + (y2 - 0.5 * (y0 + y1)) * dy) / span_sq
    view = "left" if offset < -0.15 else "right" if offset > 0.15 else "center"
    return view, span_sq


def capture_view(landmarks: np.ndarray | None) -> str:
    """Describe observed nose/eye asymmetry, without claiming a 3D head angle."""
    metrics = _eye_nose_metrics(landmarks)
    return "unknown" if metrics is None else metrics[0]


def capture_rank(
    source: Any,
    bbox: Sequence[int],
    score: float,
    *,
    needed_views: frozenset[str] | set[str] | None = None,
) -> tuple[int, float]:
    """Prefer a capture-sized needed view opportunity, before copying its pixels.

    When ``needed_views`` is omitted or still includes ``"center"``, frontal
    opportunities keep top priority. Once ``"center"`` is already covered for
    the encounter, still-missing side views (``"left"`` / ``"right"``) take
    priority over redundant frontal frames. While collecting, any view that
    clears the geometry floors outranks one guaranteed to fail them.

    This is queue preference, not quality admission. Pixel quality, PAD and
    identity checks still apply after materialization.
    """
    confidence = float(getattr(source, "confidence", 0.0))
    if (
        not math.isfinite(confidence)
        or confidence < MIN_CAPTURE_LANDMARK_CONFIDENCE
        or (bbox[2] - bbox[0]) < MIN_CAPTURE_FACE_SIDE_PX
        or (bbox[3] - bbox[1]) < MIN_CAPTURE_FACE_SIDE_PX
    ):
        return 0, score
    metrics = _eye_nose_metrics(getattr(source, "source_landmarks", None))
    if metrics is None or metrics[1] < MIN_CAPTURE_EYE_SPAN_PX ** 2:
        return 0, score
    view = metrics[0]
    if not needed_views or "center" in needed_views:
        preferred = view == "center"
    else:
        preferred = view in needed_views
    if preferred:
        return 2, score
    return (1 if needed_views else 0), score


def capture_quality(row: Mapping[str, Any]) -> dict[str, Any]:
    metrics = json.loads(str(row["quality_json"] or "{}"))
    bbox = source_box(row["face_bbox_json"])
    quality = sample_quality(metrics, bbox, float(metrics.get("face_confidence", 1.0)))
    if bbox is None:
        quality["defects"].append("Invalid face bounds")
        quality["eligible"] = False
    if metrics.get("capture_contract") != CAPTURE_CONTRACT:
        quality["defects"].append("Old crop contract")
        quality["eligible"] = False
    return quality


def select_capture_ids(
    rows: Sequence[Mapping[str, Any]],
    maximum: int = 5,
    *,
    qualities: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[str]:
    """Choose useful observed views, then the best distinct remaining pixels."""
    if qualities is None:
        qualities = {str(row["capture_id"]): capture_quality(row) for row in rows}
    else:
        qualities = {
            str(row["capture_id"]): qualities.get(str(row["capture_id"])) or capture_quality(row)
            for row in rows
        }
    ranked = sorted(
        (row for row in rows if qualities[str(row["capture_id"])]["eligible"]),
        key=lambda row: qualities[str(row["capture_id"])]["selection_score"], reverse=True,
    )
    selected: list[Mapping[str, Any]] = []
    used_ids: set[str] = set()
    used_pixels: set[str] = set()
    for view, _label in VIEWS:
        best = next((row for row in ranked if qualities[str(row["capture_id"])]["view"] == view and str(row["face_sha256"]) not in used_pixels), None)
        if best is not None:
            selected.append(best)
            used_ids.add(str(best["capture_id"]))
            used_pixels.add(str(best["face_sha256"]))
    for row in ranked:
        if len(selected) >= maximum:
            break
        if str(row["capture_id"]) not in used_ids and str(row["face_sha256"]) not in used_pixels:
            selected.append(row)
            used_ids.add(str(row["capture_id"]))
            used_pixels.add(str(row["face_sha256"]))
    return [str(row["capture_id"]) for row in selected[:maximum]]


def _prepared_sample(
    row: Mapping[str, Any],
    prepared: Mapping[str, Mapping[str, Any]] | None,
) -> Mapping[str, Any] | None:
    if not prepared:
        return None
    sample = prepared.get(str(row["capture_id"]))
    if (
        sample is not None
        and sample.get("source") == (row["embedding"], row["quality_json"], row["face_bbox_json"])
        and len(sample["embedding"]) == int(row["embedding_dim"])
    ):
        return sample
    return None


def _vectors(
    rows: Sequence[Mapping[str, Any]],
    prepared: Mapping[str, Mapping[str, Any]] | None = None,
) -> np.ndarray | None:
    values = []
    for row in rows:
        sample = _prepared_sample(row, prepared)
        if sample is not None:
            values.append(sample["embedding"])
            continue
        vector = np.frombuffer(row["embedding"], dtype="<f4")
        norm = float(np.linalg.norm(vector))
        if vector.size != int(row["embedding_dim"]) or not np.isfinite(vector).all() or norm <= 0:
            return None
        values.append(vector / norm)
    if not values or len({value.size for value in values}) != 1:
        return None
    return np.stack(values)


def _overlap(first: set[str], second: set[str], windows: Mapping[str, tuple[str, str, float, float]]) -> bool:
    for member in first:
        run, slot, start, end = windows[member]
        for other_member in second:
            other_run, other_slot, other_start, other_end = windows[other_member]
            if (run, slot) == (other_run, other_slot) and start <= other_end and other_start <= end:
                return True
    return False


@dataclass
class _Group:
    members: set[str]
    positions: list[int]
    seed: list[int]
    namespace: tuple[str, int, str] | None
    suggested: bool = False
    admissions: list[tuple[set[str], list[int]]] = field(default_factory=list)


def matching_root(source_scores: np.ndarray) -> int | None:
    """Require every source to independently prefer the same fixed root."""
    if not source_scores.size:
        return None
    best = int(np.argmax(source_scores[0]))
    chosen = source_scores[:, best]
    if np.any(chosen < PROFILE_MATCH_THRESHOLD):
        return None
    if source_scores.shape[1] == 1:
        return best
    rivals = np.max(source_scores, axis=1,
                    where=np.arange(source_scores.shape[1]) != best, initial=-np.inf)
    if np.any(chosen - rivals < PROFILE_MATCH_MARGIN):
        return None
    return best


def build_candidate_profiles(
    rows: Sequence[Mapping[str, Any]],
    topology: Mapping[str, Any],
    *,
    decisions: list[dict[str, Any]] | None = None,
    prepared: Mapping[str, Mapping[str, Any]] | None = None,
    qualities_by_id: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Suggest direct seed matches, never a transitive similarity chain.

    Each group keeps the first encounter's first two samples as its reference.
    Added encounters never expand that reference. Two source faces must agree;
    simultaneous same-camera tracks and explicit cannot-links stay separate.
    Optional private diagnostics record the first failed check per component,
    including later rechecks. They do not infer identity or change decisions.
    """
    by_encounter: dict[str, list[int]] = {}
    namespaces: dict[tuple[str, int, str], list[int]] = {}
    namespace_of: dict[int, tuple[str, int, str]] = {}
    qualities = []
    sequence = []
    windows: dict[str, tuple[str, str, float, float]] = {}
    for position, row in enumerate(rows):
        member = str(row["encounter_id"])
        by_encounter.setdefault(member, []).append(position)
        timestamp = float(row["timestamp_ms"])
        bounds = windows.get(member)
        windows[member] = (str(row["run_id"]), str(row["slot_id"]),
                           min(bounds[2], timestamp) if bounds else timestamp,
                           max(bounds[3], timestamp) if bounds else timestamp)
        sample = _prepared_sample(row, prepared)
        if sample is not None:
            quality = sample["quality"]
        elif qualities_by_id is not None and str(row["capture_id"]) in qualities_by_id:
            quality = qualities_by_id[str(row["capture_id"])]
        else:
            quality = capture_quality(row)
        qualities.append(quality)
        sequence.append(float(row["capture_sequence"]) if "capture_sequence" in row.keys() else float(row["created_at"]))
        contract = CAPTURE_CONTRACT if "Old crop contract" not in quality["defects"] else ""
        namespace = (str(row["backend_id"]), int(row["embedding_dim"]), contract)
        if quality["eligible"]:
            namespaces.setdefault(namespace, []).append(position)
        namespace_of[position] = namespace
    comparisons = {}
    local_position = {}
    for namespace, positions in namespaces.items():
        if namespace[2] != CAPTURE_CONTRACT:
            continue
        matrix = _vectors([rows[position] for position in positions], prepared=prepared)
        if matrix is not None:
            comparisons[namespace] = matrix @ matrix.T
            local_position.update({position: index for index, position in enumerate(positions)})
    components = [set(group) for group in topology["profiles"]]
    components.sort(key=lambda group: min(sequence[position] for member in group for position in by_encounter[member]))
    cannot_link = {frozenset(pair) for pair in topology["cannot_link_pairs"]}
    groups: list[_Group] = []
    eligible_seeds: dict[tuple[str, int, str], list[_Group]] = {}
    seed_local_positions: dict[tuple[str, int, str], list[int]] = {}

    def matching_group(component: set[str], positions: list[int], namespace: tuple[str, int, str] | None, *, original: _Group | None = None) -> _Group | None:
        matrix = comparisons.get(namespace)
        seeds = eligible_seeds.get(namespace, [])
        captures = [rows[position] for position in positions]
        distinct_sources = len({str(row["face_sha256"]) for row in captures})
        source_preferences: list[dict[str, Any]] = []

        def finish(reason: str, group: _Group | None = None) -> _Group | None:
            if decisions is not None:
                decisions.append({
                    "phase": "recheck" if original is not None else "admission",
                    "encounter_ids": sorted(component),
                    "capture_count": len(positions),
                    "distinct_sources": distinct_sources,
                    "compatible_roots": len(seeds),
                    "reason": "different_root" if group is not None and original is not None and group is not original else reason,
                    "target_profile_id": "candidate-" + str(rows[group.seed[0]]["encounter_id"]) if group else None,
                    "source_preferences": source_preferences,
                })
            return group

        if not all(qualities[position]["eligible"] for position in positions):
            return finish("ineligible_source")
        if distinct_sources < 2:
            return finish("insufficient_distinct_sources")
        if matrix is None:
            return finish("incompatible_or_invalid_embeddings")
        if not seeds:
            return finish("no_compatible_root")
        query_positions = [local_position[position] for position in positions]
        seed_positions = seed_local_positions[namespace]
        source_scores = matrix[query_positions][:, seed_positions].reshape(len(positions), len(seeds), 2).min(axis=2)
        if decisions is not None:
            for row, scores in zip(captures, source_scores, strict=True):
                best_index = int(np.argmax(scores))
                ranked = [best_index]
                if len(scores) > 1:
                    rivals = scores.copy()
                    rivals[best_index] = -np.inf
                    ranked.append(int(np.argmax(rivals)))
                source_preferences.append({
                    "capture_id": str(row["capture_id"]),
                    "roots": [{
                        "profile_id": "candidate-" + str(rows[seeds[index].seed[0]]["encounter_id"]),
                        "reference_capture_ids": [str(rows[position]["capture_id"]) for position in seeds[index].seed],
                        "similarity": float(scores[index]),
                    } for index in ranked],
                })
        best = matching_root(source_scores)
        if best is None:
            if decisions is None:
                return None
            reason = "similarity_floor" if np.any(source_scores.max(axis=1) < PROFILE_MATCH_THRESHOLD) else "competing_roots"
            return finish(reason)
        group = seeds[best]
        others = group.members - component
        if any(frozenset((first, second)) in cannot_link for first in component for second in others):
            return finish("explicit_separation")
        if _overlap(component, others, windows):
            return finish("same_camera_overlap")
        return finish("matched", group)

    for component in components:
        positions = sorted((position for member in component for position in by_encounter[member]), key=lambda position: sequence[position])
        keys = {namespace_of[position] for position in positions}
        namespace = next(iter(keys)) if len(keys) == 1 else None
        matrix = comparisons.get(namespace)
        captures = [rows[position] for position in positions]
        usable = all(qualities[position]["eligible"] for position in positions)
        best = matching_group(component, positions, namespace)
        if best is not None:
            best.members.update(component)
            best.positions.extend(positions)
            best.admissions.append((component, positions))
        else:
            first_encounter = str(captures[0]["encounter_id"])
            seed = by_encounter[first_encounter][:2]
            group = _Group(set(component), positions, seed, namespace)
            groups.append(group)
            if usable and matrix is not None and len(seed) == 2 and len({str(rows[position]["face_sha256"]) for position in seed}) == 2:
                indices = [local_position[position] for position in seed]
                if float(matrix[np.ix_(indices, indices)].min()) >= PROFILE_MATCH_THRESHOLD:
                    eligible_seeds.setdefault(namespace, []).append(group)
                    seed_local_positions.setdefault(namespace, []).extend(indices)

    rejected = [(group, component, positions) for group in groups for component, positions in group.admissions
                if matching_group(component, positions, group.namespace, original=group) is not group]
    for group, component, positions in rejected:
        group.members.difference_update(component)
        removed = set(positions)
        group.positions[:] = [position for position in group.positions if position not in removed]
        seed = by_encounter[str(rows[positions[0]]["encounter_id"])][:2]
        groups.append(_Group(set(component), positions, seed, group.namespace))
    for group in groups:
        group.suggested = any(component.issubset(group.members) for component, _positions in group.admissions)

    profiles = []
    for group in groups:
        captures = [rows[position] for position in group.positions]
        usable_positions = [position for position in group.positions if qualities[position]["eligible"]]
        selected = []
        slots = []
        for view, label in VIEWS:
            candidates = [(rows[position], qualities[position]) for position in group.positions if qualities[position]["eligible"] and qualities[position]["view"] == view]
            best = max(candidates, key=lambda item: item[1]["selection_score"]) if candidates else None
            slots.append({"view": view, "label": label, "capture_id": str(best[0]["capture_id"]) if best else None, "selection_score": best[1]["selection_score"] if best else None})
            if best:
                selected.append(str(best[0]["capture_id"]))
        if not selected:
            best_position = max(usable_positions or group.positions, key=lambda position: qualities[position]["selection_score"])
            selected = [str(rows[best_position]["capture_id"])]
        seed_id = str(rows[group.seed[0]]["encounter_id"])
        profiles.append({
            "profile_id": "candidate-" + seed_id,
            "display_name": "Unnamed " + seed_id[:6],
            "encounter_id": seed_id,
            "encounter_ids": sorted(group.members),
            "capture_count": len(captures),
            "usable_capture_count": len(usable_positions),
            "selected_capture_ids": selected,
            "created_at": min(float(row["created_at"]) for row in captures),
            "last_seen_at": max(float(row["created_at"]) for row in captures),
            "suggested_group": group.suggested,
            "current_crop_contract": all(namespace_of[position][2] == CAPTURE_CONTRACT for position in group.positions),
            "slots": slots,
            "coverage_complete": all(slot["selection_score"] is not None and slot["selection_score"] >= 0.7 for slot in slots),
            "ready_to_review": len({str(rows[position]["face_sha256"]) for position in usable_positions}) >= 2,
        })
    return sorted(profiles, key=lambda item: item["last_seen_at"], reverse=True)
