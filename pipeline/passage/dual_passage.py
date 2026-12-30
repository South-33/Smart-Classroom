"""Dual-stream continuous-time Passage runtime fusing TrackPair + SceneCrossing(v60).

Combines two complementary 100%-synthetic-trained models:
1. TrackPairRuntime: object-level track-centric BiGRU + Hungarian bipartite matching
   (no MAX_PEOPLE cap, strong crowd & multi-person recall, low duplicates).
2. SceneCrossingRuntime (v60 physical-time): frame-level continuous-time TCN
   (does not require a clean new track birth on the destination camera).

All fusion thresholds are calibrated strictly on synthetic dev worlds.
"""

from __future__ import annotations

from collections import deque
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from pipeline.passage.checkpoint import PassageCheckpoint
from pipeline.passage.doorway_flow import DoorwayFlowRuntime
from pipeline.passage.scene_crossing import (
    PHYSICAL_TIME_CHECKPOINT_VERSION,
    PHYSICAL_TIME_TEMPORAL_INDEXING,
    SceneCrossingRuntime,
)
from pipeline.passage.track_pair import (
    TrackPairCrossingModel,
    TrackPairEnsembleModel,
    TrackPairRuntime,
)
from pipeline.passage.event_history import EVENT_HISTORY_LIMIT, events_since
from pipeline.runtime.tensorrt_manifest import file_sha256 as _sha256
from pipeline.runtime.types import PersonTrack


DUAL_PASSAGE_CHECKPOINT_VERSION = "dual-passage-v1"
DEFAULT_CORROBORATE_WINDOW_MS = 1_500.0
DEFAULT_SOLO_DEDUP_WINDOW_MS = 1_500.0
DEFAULT_SCENE_SOLO_WAIT_MS = 2_600.0


def upgrade_scene_payload_to_physical_time(
    payload: Mapping[str, Any],
    *,
    temporal_base_period_ms: float = 1_000.0 / 15.0,
) -> dict[str, Any]:
    """Return a copy of a v46/v60 SceneCrossing checkpoint payload upgraded to v60 physical-time."""
    out = dict(payload)
    arch = dict(out.get("architecture", {}))
    out["checkpoint_version"] = PHYSICAL_TIME_CHECKPOINT_VERSION
    arch["temporal_indexing"] = PHYSICAL_TIME_TEMPORAL_INDEXING
    arch["temporal_base_period_ms"] = float(temporal_base_period_ms)
    out["architecture"] = arch
    return out


def _build_track_pair_from_payload(
    payload: Mapping[str, Any],
    *,
    entry_threshold: float,
    exit_threshold: float,
    run_id: str,
    device: torch.device | str = "cpu",
    cache_key: str | None = None,
) -> TrackPairRuntime:
    arch = dict(payload["architecture"])
    ens_size = int(arch.get("ensemble_size", 1))
    rich_encoder = bool(arch.get("rich_encoder", False))
    factorized = bool(arch.get("factorized", False))
    h_dim = int(arch["hidden_dim"])
    e_dim = int(arch["embed_dim"])
    p_dim = int(arch["pair_hidden_dim"])
    if ens_size > 1:
        model: TrackPairCrossingModel | TrackPairEnsembleModel = TrackPairEnsembleModel(
            [
                TrackPairCrossingModel(
                    hidden_dim=h_dim,
                    embed_dim=e_dim,
                    pair_hidden_dim=p_dim,
                    dropout=0.0,
                    factorized=factorized,
                    rich_encoder=rich_encoder,
                )
                for _ in range(ens_size)
            ]
        )
    else:
        model = TrackPairCrossingModel(
            hidden_dim=h_dim,
            embed_dim=e_dim,
            pair_hidden_dim=p_dim,
            dropout=0.0,
            factorized=factorized,
            rich_encoder=rich_encoder,
        )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    rt = TrackPairRuntime(
        model=model,
        entry_threshold=entry_threshold,
        exit_threshold=exit_threshold,
        run_id=f"{run_id}:tp",
        device=device,
        cache_key=cache_key,
    )
    if "pair_min_gap_ms" in arch:
        rt.pair_min_gap_ms = float(arch["pair_min_gap_ms"])
        rt.exit_pair_min_gap_ms = float(arch.get("exit_pair_min_gap_ms", arch["pair_min_gap_ms"]))
    if "pair_max_gap_ms" in arch:
        rt.pair_max_gap_ms = float(arch["pair_max_gap_ms"])
        rt.exit_pair_max_gap_ms = float(arch.get("exit_pair_max_gap_ms", arch["pair_max_gap_ms"]))
    if "min_track_obs" in arch:
        rt.min_track_obs = int(arch["min_track_obs"])
    return rt


def save_dual_passage_checkpoint(
    path: Path,
    *,
    track_pair_payload: Mapping[str, Any],
    scene_payload: Mapping[str, Any],
    flow_payload: Mapping[str, Any] | None = None,
    fusion: Mapping[str, Any],
    training_summary: Mapping[str, Any] | None = None,
) -> str:
    payload = {
        "checkpoint_version": DUAL_PASSAGE_CHECKPOINT_VERSION,
        "track_pair_payload": dict(track_pair_payload),
        "scene_payload": dict(scene_payload),
        "flow_payload": dict(flow_payload) if flow_payload is not None else None,
        "fusion": dict(fusion),
        "training_summary": dict(training_summary or {}),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return _sha256(path)


class DualPassageRuntime:
    """Causal dual-stream runtime with exact SceneCrossingRuntime interface."""

    settle_ms = 2_400.0

    def __init__(
        self,
        *,
        checkpoint_path: str | Path | PassageCheckpoint,
        run_id: str = "dual-passage",
        candidate_id: str | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        checkpoint = PassageCheckpoint.read(checkpoint_path)
        self.checkpoint_path = checkpoint.path
        self.model_sha256 = checkpoint.sha256
        payload = checkpoint.payload
        if payload.get("checkpoint_version") != DUAL_PASSAGE_CHECKPOINT_VERSION:
            raise ValueError(f"Unsupported dual passage checkpoint: {self.checkpoint_path}")

        self.run_id = str(run_id)
        self.candidate_id = str(candidate_id or f"dual-passage-{self.model_sha256[:12]}")
        fusion = dict(payload["fusion"])
        self.fusion = fusion

        self.pair_corroborated_th = {
            "entry": float(fusion["entry"]["pair_corroborated_th"]),
            "exit": float(fusion["exit"]["pair_corroborated_th"]),
        }
        self.scene_corroborate_th = {
            "entry": float(fusion["entry"]["scene_corroborate_th"]),
            "exit": float(fusion["exit"]["scene_corroborate_th"]),
        }
        self.pair_solo_th = {
            "entry": float(fusion["entry"]["pair_solo_th"]),
            "exit": float(fusion["exit"]["pair_solo_th"]),
        }
        self.scene_solo_th = {
            "entry": float(fusion["entry"]["scene_solo_th"]),
            "exit": float(fusion["exit"]["scene_solo_th"]),
        }
        self.scene_weak_pair_sc_th = {
            "entry": float(fusion["entry"].get("scene_weak_pair_sc_th", 1.01)),
            "exit": float(fusion["exit"].get("scene_weak_pair_sc_th", 1.01)),
        }
        self.flow_corroborate_th = {
            "entry": float(fusion["entry"].get("flow_corroborate_th", 1.01)),
            "exit": float(fusion["exit"].get("flow_corroborate_th", 1.01)),
        }
        self.scene_flow_sc_th = {
            "entry": float(fusion["entry"].get("scene_flow_sc_th", 1.01)),
            "exit": float(fusion["exit"].get("scene_flow_sc_th", 1.01)),
        }
        self.scene_flow_df_th = {
            "entry": float(fusion["entry"].get("scene_flow_df_th", 1.01)),
            "exit": float(fusion["exit"].get("scene_flow_df_th", 1.01)),
        }
        self.weak_pair_th = float(fusion.get("weak_pair_th", 0.15))
        self.corroborate_window_ms = float(fusion.get("corroborate_window_ms", DEFAULT_CORROBORATE_WINDOW_MS))
        self.solo_dedup_window_ms = float(fusion.get("solo_dedup_window_ms", DEFAULT_SOLO_DEDUP_WINDOW_MS))
        self.scene_solo_wait_ms = float(fusion.get("scene_solo_wait_ms", DEFAULT_SCENE_SOLO_WAIT_MS))
        self.long_gap_threshold_ms = {
            d: float(
                fusion[d].get(
                    "long_gap_threshold_ms",
                    fusion.get("long_gap_threshold_ms", 2_400.0 if d == "entry" else 2_800.0),
                )
            )
            for d in ("entry", "exit")
        }
        self.long_gap_pair_corroborated_th = {
            d: float(fusion[d].get("long_gap_pair_corroborated_th", self.pair_corroborated_th[d]))
            for d in ("entry", "exit")
        }
        self.long_gap_pair_solo_th = {
            d: float(fusion[d].get("long_gap_pair_solo_th", self.pair_solo_th[d]))
            for d in ("entry", "exit")
        }
        self.long_gap_scene_corroborate_th = {
            d: float(fusion[d].get("long_gap_scene_corroborate_th", self.scene_corroborate_th[d]))
            for d in ("entry", "exit")
        }
        self.long_gap_flow_corroborate_th = {
            d: float(fusion[d].get("long_gap_flow_corroborate_th", self.flow_corroborate_th[d]))
            for d in ("entry", "exit")
        }
        self.anchor_long_gap_scene_th = float(fusion.get("anchor_long_gap_scene_th", 1.01))
        self.cold_start_ms = float(fusion.get("cold_start_ms", 0.0))
        self.cold_start_pair_th = {
            d: float(fusion[d].get("cold_start_pair_th", self.pair_solo_th[d]))
            for d in ("entry", "exit")
        }

        self.track_pair = _build_track_pair_from_payload(
            payload["track_pair_payload"],
            entry_threshold=min(self.weak_pair_th, self.pair_corroborated_th["entry"]),
            exit_threshold=min(self.weak_pair_th, self.pair_corroborated_th["exit"]),
            run_id=self.run_id,
            device=device,
            cache_key=self.model_sha256,
        )
        self.scene = SceneCrossingRuntime(
            checkpoint_path=checkpoint.component("scene_payload"),
            run_id=f"{self.run_id}:sc",
        )
        self.flow = (
            DoorwayFlowRuntime(
                checkpoint_path=checkpoint.component("flow_payload"),
                run_id=f"{self.run_id}:df:sc",
            )
            if payload.get("flow_payload") is not None else None
        )
        self.model = self.track_pair.model
        self.thresholds = (
            (self.pair_corroborated_th["entry"], self.pair_corroborated_th["exit"]),
            (self.pair_solo_th["entry"], self.pair_solo_th["exit"]),
        )
        self.peak_prominence = self.scene.peak_prominence

        self._sc_scores: deque[tuple[float, float, float, float, float]] = deque(maxlen=600)
        self._df_scores: deque[tuple[float, float, float]] = deque(maxlen=600)
        self._tp_recent: deque[tuple[str, float, float]] = deque(maxlen=120)
        self._tp_seen = 0
        self._sc_seen = 0
        self._pending_tp: list[dict[str, Any]] = []
        self._pending_sc: list[dict[str, Any]] = []
        self._df_cand: dict[str, tuple[float, float] | None] = {"entry": None, "exit": None}
        self._pending_df: list[tuple[str, float, float]] = []
        self._events: deque[dict[str, Any]] = deque(maxlen=EVENT_HISTORY_LIMIT)
        self._sc_dedup_consumed: set[str] = set()
        self._event_count = 0
        self._fusion_counts: dict[str, int] = {}
        self._recent_dropped: deque[dict[str, Any]] = deque(maxlen=8)
        self.sample_count = 0
        self._first_advance_ms: float | None = None
        self._last_advance_ms = 0.0

    def _update_df_peak_candidates(self, df_ts: float, e_prob: float, x_prob: float) -> None:
        min_df = 0.45
        for d, prob in (("entry", e_prob), ("exit", x_prob)):
            cand = self._df_cand[d]
            if cand is not None and df_ts - cand[0] >= 1_200.0:
                self._pending_df.append((d, cand[0], cand[1]))
                cand = None
            if prob >= min_df:
                if cand is None or prob > cand[1]:
                    cand = (df_ts, prob)
            self._df_cand[d] = cand

    def observe_stream(
        self,
        *,
        slot_id: str,
        camera_role: str,
        timestamp_ms: float,
        frame_index: int,
        frame_size: tuple[int, int],
        person_tracks: Sequence[PersonTrack],
        tracker_lifecycle: Mapping[str, Any],
    ) -> None:
        self.track_pair.observe_stream(
            slot_id=slot_id,
            camera_role=camera_role,
            timestamp_ms=timestamp_ms,
            frame_index=frame_index,
            frame_size=frame_size,
            person_tracks=person_tracks,
            tracker_lifecycle=tracker_lifecycle,
        )
        self.scene.observe_stream(
            slot_id=slot_id,
            camera_role=camera_role,
            timestamp_ms=timestamp_ms,
            frame_index=frame_index,
            frame_size=frame_size,
            person_tracks=person_tracks,
            tracker_lifecycle=tracker_lifecycle,
        )
        if self.flow is not None:
            self.flow.observe_stream(
                slot_id=slot_id,
                camera_role=camera_role,
                timestamp_ms=timestamp_ms,
                frame_index=frame_index,
                frame_size=frame_size,
                person_tracks=person_tracks,
                tracker_lifecycle=tracker_lifecycle,
            )

    def _scene_peak_near(self, direction: str, ts_ms: float, *, overflow_only: bool = False) -> float:
        return self._scene_peak_in_span(direction, ts_ms, ts_ms, overflow_only=overflow_only)

    def _scene_peak_in_span(
        self,
        direction: str,
        lo_ts_ms: float,
        hi_ts_ms: float,
        *,
        overflow_only: bool = False,
    ) -> float:
        if overflow_only:
            idx = 2 if direction == "entry" else 4
        else:
            idx = 1 if direction == "entry" else 3
        lo = min(lo_ts_ms, hi_ts_ms) - self.corroborate_window_ms
        hi = max(lo_ts_ms, hi_ts_ms) + self.corroborate_window_ms
        peak = 0.0
        for row in self._sc_scores:
            if lo <= row[0] <= hi and row[idx] > peak:
                peak = row[idx]
        return peak

    def _scene_peak_and_ts_near(self, direction: str, ts_ms: float) -> tuple[float, float]:
        return self._scene_peak_and_ts_in_span(
            direction,
            ts_ms - self.corroborate_window_ms,
            ts_ms + self.corroborate_window_ms,
            default_ts_ms=ts_ms,
        )

    def _scene_peak_and_ts_in_span(
        self,
        direction: str,
        lo_ts_ms: float,
        hi_ts_ms: float,
        *,
        default_ts_ms: float | None = None,
    ) -> tuple[float, float]:
        idx = 1 if direction == "entry" else 3
        lo = min(lo_ts_ms, hi_ts_ms)
        hi = max(lo_ts_ms, hi_ts_ms)
        from pipeline.passage.scene_crossing import DECISION_DELAY_MS

        delay_ms = float(DECISION_DELAY_MS)
        peak = 0.0
        peak_ts = float(default_ts_ms) if default_ts_ms is not None else 0.5 * (lo + hi)
        for row in self._sc_scores:
            ev_ts = row[0] - delay_ms
            if lo <= ev_ts <= hi and row[idx] > peak:
                peak = row[idx]
                peak_ts = ev_ts
        return peak, peak_ts

    def _flow_peak_near(self, direction: str, ts_ms: float) -> float:
        return self._flow_peak_in_span(direction, ts_ms, ts_ms)

    def _flow_peak_in_span(self, direction: str, lo_ts_ms: float, hi_ts_ms: float) -> float:
        idx = 1 if direction == "entry" else 2
        lo = min(lo_ts_ms, hi_ts_ms) - self.corroborate_window_ms
        hi = max(lo_ts_ms, hi_ts_ms) + self.corroborate_window_ms
        peak = 0.0
        for row in self._df_scores:
            if lo <= row[0] <= hi and row[idx] > peak:
                peak = row[idx]
        return peak

    def _has_emitted_near(self, direction: str, ts_ms: float, window_ms: float) -> bool:
        for ev in self._events:
            if ev["direction"] == direction and abs(float(ev["timestamp_ms"]) - ts_ms) <= window_ms:
                return True
        return False

    def _has_emitted_in_span(
        self, direction: str, lo_ts_ms: float, hi_ts_ms: float, window_ms: float
    ) -> bool:
        lo = min(lo_ts_ms, hi_ts_ms) - window_ms
        hi = max(lo_ts_ms, hi_ts_ms) + window_ms
        for ev in self._events:
            if ev["direction"] == direction and lo <= float(ev["timestamp_ms"]) <= hi:
                return True
        return False

    def _claim_emitted_for_sc(
        self,
        direction: str,
        ts_ms: float,
        window_ms: float,
        other_pending_sc_ts: Sequence[float],
    ) -> bool:
        """1-to-1 match an SC event against an unconsumed emitted event within window_ms."""
        best_id: str | None = None
        best_dist = window_ms + 1.0
        for ev in self._events:
            if ev["direction"] != direction:
                continue
            ev_id = str(ev["event_id"])
            if ev_id in self._sc_dedup_consumed:
                continue
            e_ts = float(ev["timestamp_ms"])
            e_lo = float(ev.get("span_lo_ms", e_ts))
            e_hi = float(ev.get("span_hi_ms", e_ts))
            if e_lo <= ts_ms <= e_hi:
                dist = 0.0
            else:
                dist = min(abs(e_lo - ts_ms), abs(e_hi - ts_ms))
            if dist > window_ms or dist >= best_dist:
                continue
            # Do not steal an emitted event that clearly belongs to a closer pending SC peak
            if any(abs(e_ts - ots) + 100.0 < dist for ots in other_pending_sc_ts):
                continue
            best_dist = dist
            best_id = ev_id
        if best_id is not None:
            self._sc_dedup_consumed.add(best_id)
            return True
        return False

    def _has_scene_emitted_near(self, direction: str, ts_ms: float, window_ms: float) -> bool:
        return self._has_scene_emitted_in_span(direction, ts_ms, ts_ms, window_ms)

    def _has_scene_emitted_in_span(
        self, direction: str, lo_ts_ms: float, hi_ts_ms: float, window_ms: float
    ) -> bool:
        lo = min(lo_ts_ms, hi_ts_ms) - window_ms
        hi = max(lo_ts_ms, hi_ts_ms) + window_ms
        for ev in self._events:
            if (
                ev["direction"] == direction
                and str(ev.get("settlement", "")).startswith(("dual_scene_", "tri_scene_", "tri_flow_"))
                and lo <= float(ev["timestamp_ms"]) <= hi
            ):
                return True
        return False

    def _emit(
        self,
        *,
        direction: str,
        timestamp_ms: float,
        emitted_at_ms: float,
        probability: float,
        settlement: str,
        support: Mapping[str, Any] | None = None,
        evidence_ids: Sequence[str] = (),
        span_lo_ms: float | None = None,
        span_hi_ms: float | None = None,
    ) -> None:
        self._event_count += 1
        if len(self._events) == EVENT_HISTORY_LIMIT:
            self._sc_dedup_consumed.discard(str(self._events[0]["event_id"]))
        rec = {
            "event_id": f"{self.run_id}:{self._event_count}",
            "direction": direction,
            "status": "confirmed",
            "timestamp_ms": round(float(timestamp_ms), 3),
            "emitted_at_ms": round(float(emitted_at_ms), 3),
            "probability": round(float(probability), 6),
            "confidence": round(float(probability), 6),
            "reason": settlement,
            "evidence_ids": list((support or {}).get("evidence_ids", evidence_ids)),
            "settlement": settlement,
        }
        if support is not None:
            for side in ("source", "arrival"):
                endpoint = support.get(side)
                if not isinstance(endpoint, Mapping) or endpoint.get("track_id") is None:
                    continue
                rec[side] = {
                    key: endpoint[key]
                    for key in ("slot_id", "camera_role", "track_id", "evidence_timestamp_ms")
                    if key in endpoint
                }
        if span_lo_ms is not None and span_hi_ms is not None:
            rec["span_lo_ms"] = round(float(min(span_lo_ms, span_hi_ms)), 3)
            rec["span_hi_ms"] = round(float(max(span_lo_ms, span_hi_ms)), 3)
        self._events.append(rec)
        counts = getattr(self, "_fusion_counts", None)
        if counts is None:
            counts = {}
            self._fusion_counts = counts
        counts[settlement] = counts.get(settlement, 0) + 1

    def _record_dropped(self, counter_key: str, entry: dict[str, Any]) -> None:
        counts = getattr(self, "_fusion_counts", None)
        if counts is None:
            counts = {}
            self._fusion_counts = counts
        counts[counter_key] = counts.get(counter_key, 0) + 1
        recent = getattr(self, "_recent_dropped", None)
        if recent is None:
            recent = deque(maxlen=8)
            self._recent_dropped = recent
        recent.append(entry)

    def _harvest_and_settle(self, now_ms: float, *, force_flush: bool = False) -> None:
        tp_events = self.track_pair._events
        tp_total = getattr(self.track_pair, "_event_count", len(tp_events))
        for event in events_since(tp_events, tp_total, self._tp_seen):
            ev_d = dict(event)
            d_ev = str(ev_d["direction"])
            p_ev = float(ev_d.get("probability", 0.0))
            min_p_th = min(
                self.pair_corroborated_th[d_ev],
                getattr(self, "long_gap_pair_corroborated_th", self.pair_corroborated_th)[d_ev],
                self.pair_solo_th[d_ev],
                getattr(self, "long_gap_pair_solo_th", self.pair_solo_th)[d_ev],
                *(
                    (self.cold_start_pair_th[d_ev],)
                    if getattr(self, "cold_start_ms", 0.0) > 0.0
                    else ()
                ),
            )
            weak_pair_th = getattr(self, "weak_pair_th", 0.15)
            if p_ev >= min_p_th:
                self._pending_tp.append(ev_d)
            elif p_ev >= weak_pair_th:
                self._tp_recent.append((d_ev, float(ev_d["timestamp_ms"]), p_ev))
        self._tp_seen = tp_total

        sc_events = getattr(self.scene, "_events", None)
        if sc_events is None:
            snapshot = self.scene.snapshot()
            sc_events = snapshot.get("events", [])
            sc_total = int(snapshot.get("event_history_total", len(sc_events)))
        else:
            sc_total = getattr(self.scene, "_event_count", len(sc_events))
        self._pending_sc.extend(dict(event) for event in events_since(sc_events, sc_total, self._sc_seen))
        self._sc_seen = sc_total

        if not self._pending_tp and not self._pending_sc:
            if not self._pending_df and not (force_flush and any(self._df_cand.values())):
                return

        still_tp: list[dict[str, Any]] = []
        for ev in sorted(self._pending_tp, key=lambda x: float(x.get("probability", 0.0)), reverse=True):
            d = str(ev["direction"])
            ts = float(ev["timestamp_ms"])
            src_ts = float(ev.get("src_anchor_ms", ts))
            dst_ts = float(ev.get("dst_anchor_ms", ts))
            gap_ms = float(ev.get("gap_ms", dst_ts - src_ts))
            lg_thr_map = getattr(self, "long_gap_threshold_ms", 2_400.0)
            lg_thr = float(lg_thr_map[d]) if isinstance(lg_thr_map, Mapping) else float(lg_thr_map)
            is_long_gap = gap_ms > lg_thr + 1e-6
            p_corr_th = (
                getattr(self, "long_gap_pair_corroborated_th", self.pair_corroborated_th)[d]
                if is_long_gap
                else self.pair_corroborated_th[d]
            )
            p_solo_th = (
                getattr(self, "long_gap_pair_solo_th", self.pair_solo_th)[d]
                if is_long_gap
                else self.pair_solo_th[d]
            )
            sc_corr_th = (
                getattr(self, "long_gap_scene_corroborate_th", self.scene_corroborate_th)[d]
                if is_long_gap
                else self.scene_corroborate_th[d]
            )
            df_corr_th = (
                getattr(self, "long_gap_flow_corroborate_th", self.flow_corroborate_th)[d]
                if is_long_gap
                else self.flow_corroborate_th[d]
            )
            p_tp = float(ev["probability"])
            has_prior_near = (
                self._has_emitted_in_span(d, src_ts, dst_ts, 1_200.0)
                if is_long_gap
                else self._has_emitted_near(d, ts, 1_200.0)
            )
            if is_long_gap:
                p_sc = self._scene_peak_in_span(d, src_ts, dst_ts)
                p_df = self._flow_peak_in_span(d, src_ts, dst_ts) if self.flow is not None else 0.0
                p_sc_ov = self._scene_peak_in_span(d, src_ts, dst_ts, overflow_only=True) if has_prior_near else 0.0
            else:
                p_sc = self._scene_peak_near(d, ts)
                p_df = self._flow_peak_near(d, ts) if self.flow is not None else 0.0
                p_sc_ov = self._scene_peak_near(d, ts, overflow_only=True) if has_prior_near else 0.0
            if has_prior_near:
                # Prevent a single primary SceneCrossing/DoorwayFlow peak from corroborating
                # multiple weak TrackPair background-flicker pairs within 1200 ms.
                # A 2nd crossing within 1200 ms must either clear pair_solo_th (0.92)
                # or be backed by SceneCrossing's 2nd-person overflow head.
                corroborated = p_sc_ov >= sc_corr_th
            else:
                corroborated = (
                    p_sc >= sc_corr_th or p_df >= df_corr_th
                )
            solo = p_tp >= p_solo_th
            cold_start_ms = getattr(self, "cold_start_ms", 0.0)
            first_ms = getattr(self, "_first_advance_ms", None)
            if (
                cold_start_ms > 0.0
                and first_ms is not None
                and (ts - first_ms) < cold_start_ms
                and not has_prior_near
                and not is_long_gap
                and p_tp >= self.cold_start_pair_th[d]
            ):
                solo = True
            if solo or (p_tp >= p_corr_th and corroborated):
                if is_long_gap and has_prior_near and not corroborated:
                    continue
                scene_dup = (
                    self._has_scene_emitted_in_span(d, src_ts, dst_ts, self.solo_dedup_window_ms)
                    if is_long_gap
                    else self._has_scene_emitted_near(d, ts, self.solo_dedup_window_ms)
                )
                if scene_dup:
                    continue
                emit_ts = ts
                anchor_th = getattr(self, "anchor_long_gap_scene_th", 1.01)
                if is_long_gap and anchor_th <= 1.0:
                    pk_val, pk_ts = self._scene_peak_and_ts_in_span(d, src_ts, dst_ts, default_ts_ms=ts)
                    if pk_val >= anchor_th:
                        emit_ts = pk_ts
                        if self._has_emitted_near(d, emit_ts, 1_200.0):
                            continue
                self._emit(
                    direction=d,
                    timestamp_ms=emit_ts,
                    emitted_at_ms=now_ms,
                    probability=p_tp if solo else max(p_tp, 0.5 * (p_tp + max(p_sc, p_df))),
                    support=ev,
                    settlement="dual_corroborated" if corroborated else "dual_track_solo",
                    span_lo_ms=(src_ts if is_long_gap else None),
                    span_hi_ms=(dst_ts if is_long_gap else None),
                )
            elif not force_flush and now_ms < (max(ts, dst_ts) if is_long_gap else ts) + self.corroborate_window_ms:
                still_tp.append(ev)
            else:
                if p_tp >= getattr(self, "weak_pair_th", 0.15):
                    self._tp_recent.append((d, ts, p_tp))
                self._record_dropped(
                    "tp_dropped",
                    {
                        "source_model": "track_pair",
                        "direction": d,
                        "timestamp_ms": round(ts, 1),
                        "probability": round(p_tp, 4),
                        "scene_peak": round(p_sc, 4),
                        "flow_peak": round(p_df, 4),
                        "reason": "uncorroborated",
                    },
                )
        self._pending_tp = still_tp

        still_sc: list[dict[str, Any]] = []
        for idx_sc, ev in enumerate(self._pending_sc):
            d = str(ev["direction"])
            ts = float(ev["timestamp_ms"])
            p_sc = float(ev.get("confidence", ev.get("probability", 0.0)))
            weak_tp_idx: int | None = None
            weak_tp_dist = 2_000.0 + 1.0
            for i_tp, (td, tp_ts, tp_p) in enumerate(self._tp_recent):
                if td == d and tp_p >= self.weak_pair_th:
                    dist_tp = abs(tp_ts - ts)
                    if dist_tp <= 2_000.0 and dist_tp < weak_tp_dist:
                        weak_tp_dist = dist_tp
                        weak_tp_idx = i_tp
            has_weak_tp = weak_tp_idx is not None
            p_df = self._flow_peak_near(d, ts) if self.flow is not None else 0.0
            qualifies_solo = p_sc >= self.scene_solo_th[d]
            qualifies_weak = p_sc >= self.scene_weak_pair_sc_th[d] and has_weak_tp
            qualifies_flow = (
                self.flow is not None
                and p_sc >= self.scene_flow_sc_th[d]
                and p_df >= self.scene_flow_df_th[d]
            )
            if not qualifies_solo and not qualifies_weak and not qualifies_flow:
                can_still_corroborate = (
                    p_sc >= self.scene_weak_pair_sc_th[d]
                    or (self.flow is not None and p_sc >= self.scene_flow_sc_th[d])
                )
                if not force_flush and can_still_corroborate and now_ms < ts + self.scene_solo_wait_ms:
                    still_sc.append(ev)
                else:
                    self._record_dropped(
                        "sc_dropped",
                        {
                            "source_model": "scene_crossing",
                            "direction": d,
                            "timestamp_ms": round(ts, 1),
                            "probability": round(p_sc, 4),
                            "flow_peak": round(p_df, 4),
                            "has_weak_tp": has_weak_tp,
                            "reason": "uncorroborated",
                        },
                    )
                continue
            if not force_flush and now_ms < ts + self.scene_solo_wait_ms:
                still_sc.append(ev)
                continue
            if self._has_scene_emitted_near(d, ts, self.solo_dedup_window_ms):
                continue
            other_ts = [
                float(o["timestamp_ms"])
                for j, o in enumerate(self._pending_sc)
                if j != idx_sc and str(o["direction"]) == d
            ]
            if self._claim_emitted_for_sc(d, ts, self.solo_dedup_window_ms, other_ts):
                continue
            if qualifies_solo:
                settlement = "dual_scene_solo"
            elif qualifies_weak:
                settlement = "dual_scene_corroborated"
                if weak_tp_idx is not None:
                    del self._tp_recent[weak_tp_idx]
            else:
                settlement = "tri_scene_flow_corroborated"
            self._emit(
                direction=d,
                timestamp_ms=ts,
                emitted_at_ms=now_ms,
                probability=p_sc,
                support=ev,
                settlement=settlement,
            )
        self._pending_sc = still_sc

        if self.flow is not None:
            if force_flush:
                for d in ("entry", "exit"):
                    cand = self._df_cand[d]
                    if cand is not None:
                        self._pending_df.append((d, cand[0], cand[1]))
                        self._df_cand[d] = None
            still_df: list[tuple[str, float, float]] = []
            for d, ts, p_df in self._pending_df:
                p_sc, sc_ts = self._scene_peak_and_ts_near(d, ts)
                if not force_flush and now_ms < max(ts, sc_ts) + max(self.scene_solo_wait_ms, 3_600.0):
                    still_df.append((d, ts, p_df))
                    continue
                dedup_win = max(self.solo_dedup_window_ms, 2_500.0)
                if self._has_emitted_near(d, ts, dedup_win) or self._has_emitted_near(d, sc_ts, dedup_win):
                    continue
                if p_df >= 0.45 and p_sc >= 0.45 and (p_df + p_sc) >= 1.25:
                    self._emit(
                        direction=d,
                        timestamp_ms=sc_ts,
                        emitted_at_ms=now_ms,
                        probability=0.5 * (p_df + p_sc),
                        evidence_ids=[f"{self.run_id}:df:{d}:{int(round(sc_ts))}"],
                        settlement="tri_flow_scene_joint",
                    )
                else:
                    self._record_dropped(
                        "df_dropped",
                        {
                            "source_model": "doorway_flow",
                            "direction": d,
                            "timestamp_ms": round(ts, 1),
                            "probability": round(p_df, 4),
                            "scene_peak": round(p_sc, 4),
                            "reason": "below_joint_threshold",
                        },
                    )
            self._pending_df = still_df

    def advance(self, timestamp_ms: float) -> None:
        now_ms = float(timestamp_ms)
        if not math.isfinite(now_ms):
            return
        if self._first_advance_ms is None:
            self._first_advance_ms = now_ms
        self._last_advance_ms = max(self._last_advance_ms, now_ms)
        self.sample_count += 1
        self.track_pair.advance(now_ms)
        self.scene.advance(now_ms)
        ls = self.scene._latest_scores
        if ls is not None:
            e_ov = float(ls.get("entry_overflow_probability", 0.0))
            x_ov = float(ls.get("exit_overflow_probability", 0.0))
            e_p = max(float(ls.get("entry_probability", 0.0)), e_ov)
            x_p = max(float(ls.get("exit_probability", 0.0)), x_ov)
            self._sc_scores.append((float(ls["timestamp_ms"]), e_p, e_ov, x_p, x_ov))
        if self.flow is not None:
            self.flow.advance(now_ms)
            fls = self.flow._latest_scores
            if fls is not None:
                df_ts = float(fls["timestamp_ms"]) - 533.333
                df_e = float(fls.get("entry_probability", 0.0))
                df_x = float(fls.get("exit_probability", 0.0))
                self._df_scores.append((df_ts, df_e, df_x))
                self._update_df_peak_candidates(df_ts, df_e, df_x)
        self._harvest_and_settle(now_ms, force_flush=False)

    def flush(self, timestamp_ms: float) -> None:
        now_ms = float(timestamp_ms)
        if not math.isfinite(now_ms):
            return
        now_ms = max(self._last_advance_ms, now_ms)
        self.track_pair.flush(now_ms)
        self.scene.flush(now_ms)
        ls = self.scene._latest_scores
        if ls is not None:
            e_ov = float(ls.get("entry_overflow_probability", 0.0))
            x_ov = float(ls.get("exit_overflow_probability", 0.0))
            e_p = max(float(ls.get("entry_probability", 0.0)), e_ov)
            x_p = max(float(ls.get("exit_probability", 0.0)), x_ov)
            self._sc_scores.append((float(ls["timestamp_ms"]), e_p, e_ov, x_p, x_ov))
        if self.flow is not None:
            self.flow.flush(now_ms)
            fls = self.flow._latest_scores
            if fls is not None:
                df_ts = float(fls["timestamp_ms"]) - 533.333
                df_e = float(fls.get("entry_probability", 0.0))
                df_x = float(fls.get("exit_probability", 0.0))
                self._df_scores.append((df_ts, df_e, df_x))
                self._update_df_peak_candidates(df_ts, df_e, df_x)
        self._harvest_and_settle(now_ms, force_flush=True)

    def snapshot(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "mode": "dual_passage",
            "candidate_id": self.candidate_id,
            "model_sha256": self.model_sha256,
            "run_id": self.run_id,
            "thresholds": [list(row) for row in self.thresholds],
            "peak_prominence": self.peak_prominence,
            "event_support_policy": "dual_passage_v1",
            "events": list(self._events),
            "event_history_total": self._event_count,
            "inference_total": (
                self.track_pair.inference_count
                + self.scene.inference_count
                + (self.flow.inference_count if self.flow is not None else 0)
            ),
            "inference_seconds": (
                self.track_pair.inference_seconds
                + self.scene.inference_seconds
                + (self.flow.inference_seconds if self.flow is not None else 0.0)
            ),
            "sample_total": self.sample_count,
            "active_track_buffers": len(self.track_pair._tracks),
            "pending_boundary_evidence": len(self._pending_tp) + len(self._pending_sc),
            "fusion_counts": dict(getattr(self, "_fusion_counts", {})),
            "recent_dropped": list(getattr(self, "_recent_dropped", ())),
            "latest_scores": self.scene._latest_scores,
        }
