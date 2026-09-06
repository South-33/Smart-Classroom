from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_dt(value: str) -> datetime:
    return datetime.fromisoformat(str(value).replace("Z", "+00:00"))


def _timing_map(path: Path) -> dict[int, float]:
    if not path.is_file():
        return {}
    result: dict[int, float] = {}
    with path.open("r", encoding="utf-8") as f:
        for order, raw in enumerate(f):
            raw = raw.strip()
            if not raw:
                continue
            row = json.loads(raw)
            index = int(row.get("video_index", row.get("sample_index", order)))
            if row.get("observed_wall_offset_ms") is not None:
                result[index] = float(row["observed_wall_offset_ms"]) / 1000.0
            elif row.get("encoded_at_seconds") is not None:
                result[index] = float(row["encoded_at_seconds"])
    return result


def _small_gray(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)


def _enhance_a(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if float(gray.mean()) >= 55.0:
        return frame
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l)
    frame = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    lut = np.array([min(255, round((i / 255.0) ** 0.38 * 255)) for i in range(256)], np.uint8)
    return cv2.LUT(frame, lut)


def _read_frame(media: Path, sid: str, video_index: int, slot: str, size: tuple[int, int]) -> np.ndarray:
    cap = cv2.VideoCapture(str(media / sid / f"camera_{slot}.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(video_index))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        return np.zeros((size[1], size[0], 3), np.uint8)
    if slot == "a":
        frame = _enhance_a(frame)
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def _timestamp(row: dict[str, Any]) -> float:
    return _parse_dt(str(row["wall_time"])).timestamp()


def _nearest(rows: list[dict[str, Any]], target: float) -> dict[str, Any]:
    return min(rows, key=lambda row: abs(_timestamp(row) - target))


def _separated_peaks(rows: list[dict[str, Any]], key: str, count: int, separation: float) -> list[dict[str, Any]]:
    chosen: list[dict[str, Any]] = []
    for row in sorted(rows, key=lambda item: float(item[key]), reverse=True):
        t = _timestamp(row)
        if all(abs(t - _timestamp(other)) >= separation for other in chosen):
            chosen.append(row)
        if len(chosen) >= count:
            break
    return chosen


def _review_centers(rows: list[dict[str, Any]], session_meta: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    picks: list[dict[str, Any]] = []
    picks += _separated_peaks(rows, "score_a", 5, 1.5)
    picks += _separated_peaks(rows, "score_b", 5, 1.5)

    low, high = _timestamp(rows[0]), _timestamp(rows[-1])
    if high > low:
        for t in np.linspace(low, high, 7)[1:-1]:
            picks.append(_nearest(rows, float(t)))

    for sid, meta in session_meta.items():
        if float(meta["fps"]) < 10.0:
            continue
        session_rows = [row for row in rows if row["session_id"] == sid]
        if session_rows:
            picks.append(session_rows[len(session_rows) // 2])

    picks = sorted(picks, key=_timestamp)
    deduped: list[dict[str, Any]] = []
    for row in picks:
        if not deduped or abs(_timestamp(row) - _timestamp(deduped[-1])) >= 0.45:
            deduped.append(row)
        elif float(row["score"]) > float(deduped[-1]["score"]):
            deduped[-1] = row
    return deduped


def build(selection_path: Path, media: Path, output_root: Path) -> None:
    selection = json.loads(selection_path.read_text(encoding="utf-8-sig"))
    groups = selection["selected_groups"]
    screen_rows: list[dict[str, Any]] = []
    session_meta_all: dict[str, dict[str, Any]] = {}

    for group_index, group in enumerate(groups, 1):
        gid = str(group["event_group_id"])
        for sid in group["session_ids"]:
            session_dir = media / sid
            manifest = json.loads((session_dir / "manifest.json").read_text(encoding="utf-8-sig"))
            start = _parse_dt(str(manifest["started_at"]))
            target_fps = float(manifest.get("target_fps") or 0.0)
            if target_fps <= 0.0:
                raise RuntimeError(f"invalid target_fps: {sid}")
            timing = _timing_map(session_dir / "timing.jsonl")
            cap_a = cv2.VideoCapture(str(session_dir / "camera_a.mp4"))
            cap_b = cv2.VideoCapture(str(session_dir / "camera_b.mp4"))
            n = min(int(cap_a.get(cv2.CAP_PROP_FRAME_COUNT)), int(cap_b.get(cv2.CAP_PROP_FRAME_COUNT)))
            video_fps = float(cap_a.get(cv2.CAP_PROP_FPS)) or target_fps
            step = max(1, int(round(video_fps * 0.25)))
            prev_a = prev_b = None
            session_meta_all[sid] = {"fps": target_fps, "started_at": start.isoformat(), "frame_count": n}
            for video_index in range(0, n, step):
                cap_a.set(cv2.CAP_PROP_POS_FRAMES, video_index)
                cap_b.set(cv2.CAP_PROP_POS_FRAMES, video_index)
                ok_a, frame_a = cap_a.read()
                ok_b, frame_b = cap_b.read()
                if not ok_a or not ok_b or frame_a is None or frame_b is None:
                    continue
                gray_a, gray_b = _small_gray(frame_a), _small_gray(frame_b)
                if prev_a is None:
                    score_a = score_b = 0.0
                else:
                    score_a = float(np.mean(cv2.absdiff(gray_a, prev_a)) / 255.0)
                    score_b = float(np.mean(cv2.absdiff(gray_b, prev_b)) / 255.0)
                offset = timing.get(video_index, float(video_index) / video_fps)
                wall = start + timedelta(seconds=offset)
                screen_rows.append(
                    {
                        "group_index": group_index,
                        "group_id": gid,
                        "session_id": sid,
                        "video_index": video_index,
                        "wall_time": wall.isoformat(),
                        "score_a": score_a,
                        "score_b": score_b,
                        "score": max(score_a, score_b),
                    }
                )
                prev_a, prev_b = gray_a, gray_b
            cap_a.release()
            cap_b.release()

    screen = {
        "schema_version": 1,
        "inputs": "camera_a.mp4 + camera_b.mp4 + timing.jsonl when present + manifest started_at/target_fps fallback + frozen selection; no passage/track/candidate output",
        "selection_sha256": _sha256(selection_path),
        "sample_interval_target_seconds": 0.25,
        "records": screen_rows,
    }
    screen_path = output_root / "sep05_untouched_1400_1600_v20_blind_motion_screen.json"
    screen_path.write_text(json.dumps(screen, separators=(",", ":")) + "\n", encoding="utf-8")

    sheet_dir = output_root / "sep05_untouched_1400_1600_v20_blind_review_sheets"
    sheet_dir.mkdir(parents=True, exist_ok=True)
    offsets = (-1.0, 0.0, 1.0)
    pair_w, pair_h, label_h = 480, 135, 25
    rows_per_sheet = 10
    index_payload: dict[str, Any] = {"selection_sha256": _sha256(selection_path), "groups": []}

    for group_index, group in enumerate(groups, 1):
        gid = str(group["event_group_id"])
        rows = sorted([row for row in screen_rows if row["group_id"] == gid], key=_timestamp)
        meta = {sid: session_meta_all[sid] for sid in group["session_ids"]}
        centers = _review_centers(rows, meta)
        pages: list[str] = []
        for page_no, start_row in enumerate(range(0, len(centers), rows_per_sheet), 1):
            subset = centers[start_row : start_row + rows_per_sheet]
            sheet = np.zeros((len(subset) * (pair_h + label_h), len(offsets) * pair_w, 3), np.uint8)
            for ri, center in enumerate(subset):
                y = ri * (pair_h + label_h)
                label = f"G{group_index:02d} {center['wall_time']} {center['session_id']}#{center['video_index']}"
                cv2.putText(sheet, label, (5, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
                for oi, off in enumerate(offsets):
                    row = _nearest(rows, _timestamp(center) + off)
                    a = _read_frame(media, str(row["session_id"]), int(row["video_index"]), "a", (pair_w // 2, pair_h))
                    b = _read_frame(media, str(row["session_id"]), int(row["video_index"]), "b", (pair_w // 2, pair_h))
                    pair = np.hstack((a, b))
                    cv2.putText(pair, "A IN (auto exposure stretch if dark)", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1, cv2.LINE_AA)
                    cv2.putText(pair, "B OUT raw", (pair_w // 2 + 4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
                    cv2.putText(pair, f"{off:+.0f}s", (pair_w - 34, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 255, 255), 1, cv2.LINE_AA)
                    sheet[y + label_h : y + label_h + pair_h, oi * pair_w : (oi + 1) * pair_w] = pair
            path = sheet_dir / f"G{group_index:02d}_part{page_no}.jpg"
            if not cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 91]):
                raise RuntimeError(f"could not write {path}")
            pages.append(str(path))
        index_payload["groups"].append(
            {
                "group_index": group_index,
                "event_group_id": gid,
                "center_count": len(centers),
                "pages": pages,
                "time_start": rows[0]["wall_time"],
                "time_end": rows[-1]["wall_time"],
            }
        )
        a = np.asarray([row["score_a"] for row in rows], dtype=np.float64)
        b = np.asarray([row["score_b"] for row in rows], dtype=np.float64)
        print(
            f"G{group_index:02d} rows={len(rows)} centers={len(centers)} "
            f"maxA={a.max():.4f} maxB={b.max():.4f} pages={len(pages)}"
        )

    index_path = output_root / "sep05_untouched_1400_1600_v20_blind_review_index.json"
    index_path.write_text(json.dumps(index_payload, indent=2), encoding="utf-8")
    print(json.dumps({"screen": str(screen_path), "index": str(index_path), "sheets": str(sheet_dir)}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--media", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    build(args.selection, args.media, args.output_root)


if __name__ == "__main__":
    main()
