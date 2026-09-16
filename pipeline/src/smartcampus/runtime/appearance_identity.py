"""Cheap, same-camera body appearance cue for provisional identity recovery.

This is intentionally not a person ReID system. It only tries to bridge a
short identity break in a fixed camera after a face-verified track vanishes or
the tracker reports that its physical association became unsafe.
Matches are provisional and must never become a hard identity without face
verification.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from ..types import PersonTrack
from ..utils import clamp_box


# These windows are deliberately short. The useful case is a person hidden by
# another person for a moment, not long-range person search around the room.
RETIRED_APPEARANCE_TTL_MS = 1_800.0
NEW_TRACK_RECOVERY_WINDOW_MS = 1_000.0
SOFT_IDENTITY_TTL_MS = 2_500.0
RECOVERY_RETRY_MS = 140.0
SIGNATURE_REFRESH_MIN_MS = 250.0
RECOVERY_CANDIDATE_EVIDENCE_TTL_MS = 1_200.0

# Conservative gates. They are kept here rather than spread through runtime
# config because this is one small recovery policy with one production switch.
MAX_CENTER_DISTANCE_HEIGHTS = 0.85
MIN_AREA_RATIO = 0.55
MIN_PIXEL_SIMILARITY = 0.62
MIN_COLOR_SIMILARITY = 0.78
MIN_RECOVERY_SCORE = 0.86
MIN_LABEL_MARGIN = 0.07


@dataclass(frozen=True, slots=True)
class BodyAppearanceSignature:
    """Small normalized body thumbnail plus coarse spatial color histogram."""

    pixels: np.ndarray
    colors: np.ndarray


@dataclass(frozen=True, slots=True)
class RetiredAppearance:
    track_id: int
    label: str
    bbox: tuple[int, int, int, int]
    retired_at_ms: float
    signature: BodyAppearanceSignature


@dataclass(frozen=True, slots=True)
class AppearanceIdentityLink:
    label: str
    confidence: float
    source_track_id: int
    linked_at_ms: float
    expires_at_ms: float


@dataclass(frozen=True, slots=True)
class AppearanceRecoveryCandidate:
    """Short-lived evidence that the cheap continuity pre-gate fired.

    This does not carry an identity claim.  It only records that one or more
    recently face-verified retired tracks were geometrically plausible for the
    current physical track.  The recorder can use it to preserve the rare
    decision window so a later independent face result can establish truth.
    """

    source_track_ids: tuple[int, ...]
    observed_at_ms: float


def _body_crop(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
) -> np.ndarray | None:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = clamp_box(bbox, width, height)
    box_width = x2 - x1
    box_height = y2 - y1
    if box_width < 16 or box_height < 32:
        return None

    # Avoid box-edge background and the feet/floor. Keep the head because hair
    # and upper clothing are useful in a fixed camera, but most weight still
    # comes from the torso through the three vertical histogram bands below.
    inset_x = max(1, round(box_width * 0.12))
    inset_top = max(0, round(box_height * 0.05))
    inset_bottom = max(0, round(box_height * 0.06))
    crop = frame[
        y1 + inset_top : y2 - inset_bottom,
        x1 + inset_x : x2 - inset_x,
    ]
    return None if crop.size == 0 else crop


def extract_body_appearance(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
) -> BodyAppearanceSignature | None:
    """Build a tiny fixed-camera signature without running another model."""

    crop = _body_crop(frame, bbox)
    if crop is None:
        return None

    # Downsample once before doing any color work. Running HSV conversion and
    # histograms on the full person crop is needlessly expensive, especially
    # with many verified people in view. The recovery cue only needs coarse
    # clothing layout, so a 24x48 body thumbnail is enough and keeps the cost
    # effectively independent of the source camera resolution.
    body = cv2.resize(crop, (24, 48), interpolation=cv2.INTER_AREA)
    tiny = cv2.resize(body, (12, 24), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(tiny, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray -= float(gray.mean())
    gray_norm = float(np.linalg.norm(gray))
    if gray_norm <= 1e-6:
        pixels = np.zeros(gray.size, dtype=np.float32)
    else:
        pixels = np.ascontiguousarray((gray / gray_norm).reshape(-1), dtype=np.float32)

    # Coarse HSV histograms preserve clothing color while tolerating a few
    # pixels of box motion. Three body bands also stop two similarly colored
    # people from looking identical merely because their global color counts
    # are alike.
    hsv = cv2.cvtColor(body, cv2.COLOR_BGR2HSV)
    bands: list[np.ndarray] = []
    for band in np.array_split(hsv, 3, axis=0):
        if band.size == 0:
            continue
        hue_bin = np.minimum(7, band[..., 0].astype(np.int16) * 8 // 180)
        sat_bin = np.minimum(3, band[..., 1].astype(np.int16) // 64)
        histogram = np.bincount(
            (hue_bin * 4 + sat_bin).reshape(-1),
            minlength=32,
        ).astype(np.float32, copy=False)
        total = float(histogram.sum())
        if total > 0.0:
            histogram /= total
        bands.append(histogram)
    if not bands:
        return None
    colors = np.ascontiguousarray(np.concatenate(bands), dtype=np.float32)
    pixels.setflags(write=False)
    colors.setflags(write=False)
    return BodyAppearanceSignature(pixels=pixels, colors=colors)


def appearance_similarity(
    first: BodyAppearanceSignature,
    second: BodyAppearanceSignature,
) -> tuple[float, float]:
    """Return spatial-thumbnail and color-histogram similarities in [0, 1]."""

    if first.pixels.shape != second.pixels.shape or first.colors.shape != second.colors.shape:
        return 0.0, 0.0
    pixel_dot = float(np.clip(first.pixels @ second.pixels, -1.0, 1.0))
    pixel_similarity = 0.5 + 0.5 * pixel_dot

    band_size = 8 * 4
    band_count = max(1, len(first.colors) // band_size)
    intersections = [
        float(
            np.minimum(
                first.colors[index * band_size : (index + 1) * band_size],
                second.colors[index * band_size : (index + 1) * band_size],
            ).sum()
        )
        for index in range(band_count)
    ]
    return pixel_similarity, float(np.clip(np.mean(intersections), 0.0, 1.0))


def _geometry_score(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
) -> tuple[float, float] | None:
    first_width = max(1.0, float(first[2] - first[0]))
    first_height = max(1.0, float(first[3] - first[1]))
    second_width = max(1.0, float(second[2] - second[0]))
    second_height = max(1.0, float(second[3] - second[1]))
    first_area = first_width * first_height
    second_area = second_width * second_height
    area_ratio = min(first_area, second_area) / max(first_area, second_area)
    if area_ratio < MIN_AREA_RATIO:
        return None

    first_center = ((first[0] + first[2]) * 0.5, (first[1] + first[3]) * 0.5)
    second_center = ((second[0] + second[2]) * 0.5, (second[1] + second[3]) * 0.5)
    center_distance = math.hypot(
        first_center[0] - second_center[0],
        first_center[1] - second_center[1],
    )
    mean_height = 0.5 * (first_height + second_height)
    distance_heights = center_distance / max(1.0, mean_height)
    if distance_heights > MAX_CENTER_DISTANCE_HEIGHTS:
        return None
    position = 1.0 - distance_heights / MAX_CENTER_DISTANCE_HEIGHTS
    return float(np.clip(position, 0.0, 1.0)), float(area_ratio)


class AppearanceIdentityRecovery:
    """Short-lived same-camera appearance cache for soft identity recovery."""

    def __init__(self, *, enabled: bool) -> None:
        self.enabled = bool(enabled)
        self._active_signatures: dict[int, BodyAppearanceSignature] = {}
        self._retired: list[RetiredAppearance] = []
        self._links: dict[int, AppearanceIdentityLink] = {}
        self._first_seen_ms: dict[int, float] = {}
        self._last_attempt_ms: dict[int, float] = {}
        self._signature_updated_ms: dict[int, float] = {}
        self._recovery_candidates: dict[int, AppearanceRecoveryCandidate] = {}

    def note_active_tracks(self, track_ids: set[int], *, timestamp_ms: float) -> None:
        for track_id in track_ids:
            self._first_seen_ms.setdefault(track_id, timestamp_ms)
        for track_id in list(self._first_seen_ms):
            if track_id not in track_ids:
                self._first_seen_ms.pop(track_id, None)
                self._last_attempt_ms.pop(track_id, None)
                self._recovery_candidates.pop(track_id, None)
        for track_id in list(self._links):
            link = self._links[track_id]
            if track_id not in track_ids or timestamp_ms > link.expires_at_ms:
                self._links.pop(track_id, None)
        self._retired = [
            item
            for item in self._retired
            if timestamp_ms - item.retired_at_ms <= RETIRED_APPEARANCE_TTL_MS
        ][-32:]

    def remember_verified(
        self,
        track: PersonTrack,
        frame: np.ndarray,
        *,
        timestamp_ms: float,
    ) -> None:
        if not self.enabled:
            return
        updated_at = self._signature_updated_ms.get(track.track_id)
        if updated_at is not None and timestamp_ms - updated_at < SIGNATURE_REFRESH_MIN_MS:
            return
        signature = extract_body_appearance(frame, track.bbox)
        if signature is not None:
            self._active_signatures[track.track_id] = signature
            self._signature_updated_ms[track.track_id] = timestamp_ms
        self._links.pop(track.track_id, None)

    def retire_verified(
        self,
        *,
        track_id: int,
        label: str | None,
        bbox: tuple[int, int, int, int] | None,
        timestamp_ms: float,
    ) -> None:
        signature = self._active_signatures.pop(track_id, None)
        self._signature_updated_ms.pop(track_id, None)
        self._links.pop(track_id, None)
        if not self.enabled or not label or bbox is None or signature is None:
            return
        self._retired.append(
            RetiredAppearance(
                track_id=track_id,
                label=label,
                bbox=bbox,
                retired_at_ms=timestamp_ms,
                signature=signature,
            )
        )

    def clear_link(self, track_id: int) -> None:
        self._links.pop(track_id, None)

    def recover(
        self,
        track: PersonTrack,
        frame: np.ndarray,
        *,
        timestamp_ms: float,
        blocked_labels: set[str],
    ) -> AppearanceIdentityLink | None:
        if not self.enabled or track.track_id in self._links:
            return self._links.get(track.track_id)
        first_seen = self._first_seen_ms.get(track.track_id, timestamp_ms)
        same_track_retired = any(
            retired.track_id == track.track_id
            and -NEW_TRACK_RECOVERY_WINDOW_MS
            <= timestamp_ms - retired.retired_at_ms
            <= RETIRED_APPEARANCE_TTL_MS
            for retired in self._retired
        )
        if (
            timestamp_ms - first_seen > NEW_TRACK_RECOVERY_WINDOW_MS
            and not same_track_retired
        ):
            return None

        # Geometry and label availability are essentially free. Do those first
        # so ordinary unknown tracks do not pay for image processing when there
        # is no plausible recently retired verified identity nearby. A soft
        # lineage is one-to-one too: even though it is provisional, the same
        # face-backed label must not appear on two active bodies at once.
        reserved_labels: set[str] = set()
        for linked_track_id, link in list(self._links.items()):
            if timestamp_ms > link.expires_at_ms:
                self._links.pop(linked_track_id, None)
                continue
            if linked_track_id != track.track_id:
                reserved_labels.add(link.label)
        unavailable_labels = set(blocked_labels) | reserved_labels

        eligible: list[tuple[RetiredAppearance, tuple[float, float]]] = []
        for retired in self._retired:
            if retired.label in unavailable_labels:
                continue
            age_ms = timestamp_ms - retired.retired_at_ms
            if age_ms < -NEW_TRACK_RECOVERY_WINDOW_MS or age_ms > RETIRED_APPEARANCE_TTL_MS:
                continue
            geometry = _geometry_score(retired.bbox, track.bbox)
            if geometry is None:
                continue
            eligible.append((retired, geometry))
        if not eligible:
            return None

        # Preserve only physical lineage, never the enrolled label.  Face is
        # still the sole authority that can later prove whether this candidate
        # represented a real same-person tracker break or a hard negative.
        # Once observed, keep the marker for its short evidence TTL even if a
        # later frame is no longer geometry-eligible or the new-track search
        # window closes. Status is intentionally lower-rate than recognition;
        # clearing this marker on the next 30 FPS frame could make the recorder
        # miss the rare event entirely. Track disappearance and TTL expiry still
        # clear it, and the marker never affects identity decisions.
        self._recovery_candidates[track.track_id] = AppearanceRecoveryCandidate(
            source_track_ids=tuple(sorted({item.track_id for item, _geometry in eligible})),
            observed_at_ms=timestamp_ms,
        )

        last_attempt = self._last_attempt_ms.get(track.track_id)
        if last_attempt is not None and timestamp_ms - last_attempt < RECOVERY_RETRY_MS:
            return None
        self._last_attempt_ms[track.track_id] = timestamp_ms
        signature = extract_body_appearance(frame, track.bbox)
        if signature is None:
            return None

        best_by_label: dict[str, tuple[float, RetiredAppearance]] = {}
        for retired, geometry in eligible:
            pixel_similarity, color_similarity = appearance_similarity(
                retired.signature,
                signature,
            )
            if (
                pixel_similarity < MIN_PIXEL_SIMILARITY
                or color_similarity < MIN_COLOR_SIMILARITY
            ):
                continue
            position_score, scale_score = geometry
            appearance_score = 0.45 * pixel_similarity + 0.55 * color_similarity
            score = (
                0.82 * appearance_score
                + 0.12 * position_score
                + 0.06 * scale_score
            )
            if score < MIN_RECOVERY_SCORE:
                continue
            previous = best_by_label.get(retired.label)
            if previous is None or score > previous[0]:
                best_by_label[retired.label] = (score, retired)

        ranked = sorted(best_by_label.values(), key=lambda item: item[0], reverse=True)
        if not ranked:
            return None
        best_score, best = ranked[0]
        if len(ranked) > 1 and best_score - ranked[1][0] < MIN_LABEL_MARGIN:
            return None
        link = AppearanceIdentityLink(
            label=best.label,
            confidence=float(best_score),
            source_track_id=best.track_id,
            linked_at_ms=timestamp_ms,
            expires_at_ms=timestamp_ms + SOFT_IDENTITY_TTL_MS,
        )
        self._links[track.track_id] = link
        return link

    def recovery_candidate(
        self,
        track_id: int,
        *,
        timestamp_ms: float,
    ) -> AppearanceRecoveryCandidate | None:
        candidate = self._recovery_candidates.get(track_id)
        if candidate is None:
            return None
        if timestamp_ms - candidate.observed_at_ms > RECOVERY_CANDIDATE_EVIDENCE_TTL_MS:
            self._recovery_candidates.pop(track_id, None)
            return None
        return candidate

    def link(self, track_id: int, *, timestamp_ms: float) -> AppearanceIdentityLink | None:
        link = self._links.get(track_id)
        if link is not None and timestamp_ms > link.expires_at_ms:
            self._links.pop(track_id, None)
            return None
        return link

    def clear(self) -> None:
        self._active_signatures.clear()
        self._retired.clear()
        self._links.clear()
        self._first_seen_ms.clear()
        self._last_attempt_ms.clear()
        self._signature_updated_ms.clear()
        self._recovery_candidates.clear()
