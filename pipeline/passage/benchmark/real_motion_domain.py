"""Compare anonymous motion-input distributions across frozen real/synthetic RGB.

Only source-paired videos and the fixed optical-flow extractor are read. Never
load a person model, event decoder, identity, or prediction tape. Results are
domain diagnostics, not physical crossing labels or accuracy measurements.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.experiment.local_motion_transfer import motion_tape


ROOT = Path(__file__).resolve().parents[3]
RECORDINGS = ROOT / "pipeline/recording/data"
ROLES = (("outside", "camera_b.mp4"), ("inside", "camera_a.mp4"))


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def summarize(values: list[float] | np.ndarray) -> dict:
    data = np.asarray(values, dtype=np.float64)
    if len(data) == 0 or not np.all(np.isfinite(data)):
        raise ValueError("motion measurement missing or nonfinite")
    return dict(count=int(len(data)), mean=round(float(data.mean()), 6),
                p50=round(float(np.percentile(data, 50)), 6),
                p90=round(float(np.percentile(data, 90)), 6),
                p99=round(float(np.percentile(data, 99)), 6))


def _two_cameras(video_paths: list[Path], fps: float, expected_frames: int):
    captures = [cv2.VideoCapture(str(path)) for path in video_paths]
    try:
        if not all(c.isOpened() for c in captures):
            raise ValueError("missing or undecodable paired source video")
        for cap in captures:
            actual = cap.get(cv2.CAP_PROP_FPS)
            if abs(actual - fps) > .1:
                raise ValueError("camera video codec FPS differs from source selection")
        previous = []
        for cap in captures:
            good, frame = cap.read()
            if not good:
                raise ValueError("first paired source frame missing")
            previous.append(frame)
        stats = {role: dict(magnitude=[], moving_fraction=[])
                 for role, _ in ROLES}
        decoded = 1
        while True:
            batch = [cap.read() for cap in captures]
            if not batch[0][0] and not batch[1][0]:
                break
            if not all(good for good, _ in batch):
                raise ValueError("inside/outside decoded frames do not pair")
            for i, (role, _) in enumerate(ROLES):
                frame = batch[i][1]
                features = motion_tape.pair_flow_features(previous[i], frame)
                stats[role]["magnitude"].append(float(features[..., 4].mean()))
                stats[role]["moving_fraction"].append(float(features[..., 5].mean()))
                previous[i] = frame
            decoded += 1
        if decoded != expected_frames:
            raise ValueError(f"recorded paired source count differs: {decoded} != {expected_frames}")
        return decoded, stats
    finally:
        for cap in captures:
            cap.release()


def read_real_selection(selection_path: Path) -> tuple[list[dict], dict]:
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if (selection.get("kind") != "prediction_blind_local_historical_physical_video_selection_v1"
        or selection.get("model_predictions_opened") is not False
        or len(selection.get("sessions", [])) != 6):
        raise ValueError("real source must be preselected without predictions")
    rows = []
    by_role = {role: dict(magnitude=[], moving_fraction=[]) for role, _ in ROLES}
    for row in selection["sessions"]:
        folder = RECORDINGS / row["session_id"]
        manifest_path = folder / "manifest.json"
        videos = [folder / name for _, name in ROLES]
        if (digest(manifest_path) != row["manifest_sha256"] or
            digest(videos[0]) != row["camera_b_mp4_sha256"] or
            digest(videos[1]) != row["camera_a_mp4_sha256"]):
            raise AssertionError("real source changed after prediction-blind selection")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (manifest.get("state") != "complete" or
            manifest.get("dropped_pairs") != 0 or
            manifest.get("target_fps") != row["source_fps_declared"] or
            manifest.get("paired_samples") != row["paired_samples"]):
            raise ValueError("real paired recording metadata differs from selection")
        frames, stats = _two_cameras(videos, row["source_fps_declared"],
                                    row["paired_samples"])
        rows.append(dict(session_id=row["session_id"],
                         expected_written_frames=row["paired_samples"],
                         decoded_paired_frames=frames,
                         camera={role: {key: summarize(values)
                                        for key, values in stats[role].items()}
                                 for role, _ in ROLES}))
        for role, _ in ROLES:
            for key, values in stats[role].items():
                by_role[role][key].extend(values)
        print(f"decoded real {row['session_id']}: {frames} paired frames", flush=True)
    return rows, {role: {key: summarize(values) for key, values in axes.items()}
                  for role, axes in by_role.items()}


def read_synthetic_caches(cache_dirs: list[Path]) -> tuple[list[dict], dict]:
    by_role = {role: dict(magnitude=[], moving_fraction=[]) for role, _ in ROLES}
    hashes = []
    for folder in cache_dirs:
        meta_path = folder / "manifest.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (meta.get("kind") != "causal_camera_local_rgb_motion_tape_v1" or
            meta.get("feature_code_sha256") != digest(Path(motion_tape.__file__))):
            raise ValueError("synthetic tape is not bound to motion extractor")
        hashes.append(dict(source_sha256=meta["source_sha256"],
                           tape_manifest_sha256=digest(meta_path),
                           scenes=len(meta["records"])))
        for record in meta["records"]:
            path = folder / record["file"]
            if digest(path) != record["sha256"]:
                raise AssertionError("synthetic motion scene changed")
            with np.load(path, allow_pickle=False) as archive:
                flow = archive["flow"]
            if flow.ndim != 5 or flow.shape[1:] != (2, 8, 8, 6):
                raise ValueError("synthetic motion feature schema changed")
            for i, (role, _) in enumerate(ROLES):
                # Frame 0 is the defined zero flow, not a real camera pair.
                by_role[role]["magnitude"].extend(
                    flow[1:, i, ..., 4].mean(axis=(1, 2)).tolist())
                by_role[role]["moving_fraction"].extend(
                    flow[1:, i, ..., 5].mean(axis=(1, 2)).tolist())
    return hashes, {role: {key: summarize(values) for key, values in axes.items()}
                    for role, axes in by_role.items()}


def audit(selection: Path, caches: list[Path], output: Path) -> dict:
    if output.exists():
        raise FileExistsError("real motion domain audit is immutable")
    real_rows, real = read_real_selection(selection)
    synthetic_sources, synthetic = read_synthetic_caches(caches)
    report = dict(kind="source_bound_anonymous_rgb_motion_domain_audit_v1",
                  real_selection_sha256=digest(selection),
                  feature_code_sha256=digest(Path(motion_tape.__file__)),
                  audit_code_sha256=digest(Path(__file__)),
                  camera_roles={role: filename for role, filename in ROLES},
                  real_session_count=len(real_rows),
                  real_sessions=real_rows, real=real,
                  synthetic_sources=synthetic_sources, synthetic=synthetic,
                  measurement="per-paired-frame mean 8x8 Farneback magnitude and moving-pixel fraction on actual 15 FPS decoded source, no event model loaded",
                  limitations=["Real source selection is triggered, two days, not clock-uniform",
                               "Feature distributions cannot establish physical truth or accuracy",
                               "Recorder written codec FPS alone does not prove distinct original camera cadence",
                               "No real labels, appearance, IDs or cross-camera matching used"],
                  model_predictions_opened=False,
                  physical_truth_reviewed=False,
                  real_accuracy_claim_allowed=False,
                  production_action="none_keep_P065")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--synthetic-cache", required=True, type=Path, action="append")
    parser.add_argument("--result", required=True, type=Path)
    args = parser.parse_args()
    report = audit(args.selection, args.synthetic_cache, args.result)
    print(json.dumps({"real": report["real"],
                      "synthetic": report["synthetic"]}, sort_keys=True))


if __name__ == "__main__":
    main()
