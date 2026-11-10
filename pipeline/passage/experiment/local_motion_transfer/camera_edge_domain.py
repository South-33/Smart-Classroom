"""Source-only camera-motion localization diagnostic, never an accuracy gate.

Compare independently source-reviewed October entry brackets with consumed
synthetic physical entry windows. Only anonymous RGB flow and physical timing
are read; neither event model nor its predictions are opened by this tool.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pipeline.passage.experiment.local_motion_transfer import (
    motion_tape, real_entry_probe, spatial_tape,
)


ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
CACHE = ROOT / "pipeline/passage/experiment/local_motion_transfer/output"
SELECTION = RECEIPTS / "historical-october-local-paired-video-selection-20261110.json"
FREEZE = RECEIPTS / "historical-real-three-entry-source-freeze-20261110.json"
SYNTHETIC = (
    ("geometry-occlusion-independent-source-20261110.json", "geometry-occlusion-12x16-v1"),
    ("geometry-adaptive-successor-source-20261110.json", "geometry-adaptive-successor-12x16-v1"),
)


def summary(field: np.ndarray) -> dict:
    """Camera-local average magnitude centroid and normalized edge support."""
    if field.ndim != 5 or field.shape[1:] != (2, 12, 16, 6) or not np.isfinite(field).all():
        raise ValueError("source motion field is not a finite 12x16 paired clock")
    result = {}
    for i, role in enumerate(("outside", "inside")):
        magnitude = field[:, i, :, :, 4].mean(axis=0, dtype=np.float64)
        total = float(magnitude.sum())
        if total <= 1e-9:
            raise ValueError("no optical motion in physical observation interval")
        result[role] = dict(
            horizontal_centroid=round(float(
                (magnitude * np.arange(16, dtype=np.float64)[None, :]).sum()
                / (15 * total)), 6),
            left_quarter_motion_share=round(float(magnitude[:, :4].sum() / total), 6),
            right_quarter_motion_share=round(float(magnitude[:, -4:].sum() / total), 6),
            mean_magnitude=round(float(magnitude.mean()), 6),
            mean_motion_fraction=round(float(field[:, i, :, :, 5].mean()), 6),
        )
    return result


def median_by_role(rows: list[dict]) -> dict:
    return {
        role: {
            key: round(float(np.median([r["motion"][role][key] for r in rows])), 6)
            for key in ("horizontal_centroid", "left_quarter_motion_share",
                        "right_quarter_motion_share", "mean_magnitude", "mean_motion_fraction")
        }
        for role in ("outside", "inside")
    }


def audit(output: Path) -> dict:
    if output.exists():
        raise FileExistsError("domain diagnostic is immutable")
    freeze = json.loads(FREEZE.read_bytes())
    selection = json.loads(SELECTION.read_bytes())
    if (freeze.get("kind") != "source_only_historical_three_entry_visual_transfer_freeze_v1"
        or freeze.get("model_predictions_opened_before_freeze") is not False
        or freeze.get("source_selection_sha256") != motion_tape.digest(SELECTION)
        or len(freeze.get("probes", [])) != 3
        or selection.get("model_predictions_opened") is not False):
        raise ValueError("real source observations not originally frozen")
    selected = next(row for row in selection["sessions"]
                    if row["session_id"] == freeze["source_session_id"])
    folder = ROOT / "pipeline/recording/data" / freeze["source_session_id"]
    if (motion_tape.digest(folder / "camera_a.mp4") != freeze["rgb_sha256"]["inside"]
        or motion_tape.digest(folder / "camera_b.mp4") != freeze["rgb_sha256"]["outside"]
        or motion_tape.digest(folder / "manifest.json") != freeze["manifest_sha256"]
        or motion_tape.digest(folder / "timing.jsonl") != freeze["timing_sha256"]
        or selected["paired_samples"] != freeze["paired_source_frames"]):
        raise AssertionError("real source changed after prediction-blind freeze")
    fps = float(freeze["source_fps_declared"])
    flow = real_entry_probe.decode_fine_flow(folder, freeze["paired_source_frames"], fps)
    real_rows = []
    for probe in freeze["probes"]:
        lo, hi = probe["physical_transfer_interval_ms"]
        if probe["direction"] != "entry":
            raise ValueError("real comparison brackets must all be physical entries")
        first = max(1, round(lo * fps / 1000))
        last = min(len(flow) - 1, round(hi * fps / 1000))
        real_rows.append(dict(probe_id=probe["probe_id"],
                              bracket_ms=[lo, hi], motion=summary(flow[first:last+1])))
    synthetic_rows = []
    dependencies = []
    for name, cached in SYNTHETIC:
        source_path = RECEIPTS / name
        source = json.loads(source_path.read_bytes())
        directory = CACHE / cached
        meta_path = directory / "manifest.json"
        meta = json.loads(meta_path.read_bytes())
        if (source["kind"] != "synthetic_doorway_flow_source_freeze_v1"
            or meta.get("kind") != "camera_local_spatial_flow_tape_v1"
            or meta.get("source_sha256") != motion_tape.digest(source_path)
            or meta.get("new_extractor_sha256") != motion_tape.digest(Path(spatial_tape.__file__))):
            raise AssertionError("synthetic RGB/12x16 motion provenance mismatch")
        entries = 0
        for group in source["groups"]:
            for arm in ("positive", "control"):
                bound = group["arms"][arm]
                record = next(r for r in meta["records"]
                              if r["family"] == group["name"] and r["arm"] == arm)
                file = directory / record["file"]
                if (motion_tape.digest(file) != record["sha256"]
                    or record["rgb_sha256"] != bound["frames_sha256"]):
                    raise AssertionError("synthetic motion differs from sealed RGB")
                with np.load(file, allow_pickle=False) as archive:
                    field = archive["flow"]
                for event in bound["truth_events"]:
                    if event["direction"] != "entry":
                        continue
                    entries += 1
                    t = float(event["timestamp_ms"])
                    scene_fps = float(bound["fps"])
                    first = max(1, round((t-650) * scene_fps / 1000))
                    last = min(len(field) - 1, round((t+650) * scene_fps / 1000))
                    synthetic_rows.append(dict(source_name=name, family=group["name"],
                                               arm=arm, physical_entry_ms=t,
                                               motion=summary(field[first:last+1])))
        dependencies.append(dict(source=name, source_sha256=motion_tape.digest(source_path),
                                 cached_fine=meta_path.name,
                                 cache_manifest_sha256=motion_tape.digest(meta_path),
                                 physical_entries=entries))
    if len(real_rows) != 3 or len(synthetic_rows) != 11:
        raise ValueError("expected 3 frozen school and 11 consumed synthetic entries")
    report = dict(
        kind="source_bound_real_vs_synthetic_fine_spatial_flow_domain_v1",
        audit_code_sha256=motion_tape.digest(Path(__file__)),
        feature_extractor_sha256=motion_tape.digest(Path(spatial_tape.__file__)),
        real_freeze_sha256=motion_tape.digest(FREEZE),
        real_selection_sha256=motion_tape.digest(SELECTION),
        real_session_id=freeze["source_session_id"],
        paired_camera_roles=["outside", "inside"],
        real_reviewed_entry_brackets=real_rows,
        synthetic_physical_entries=synthetic_rows,
        synthetic_sources=dependencies,
        median_real=median_by_role(real_rows),
        median_synthetic=median_by_role(synthetic_rows),
        method="Mean 12x16 Farneback motion magnitude per camera over each real source-only entry bracket versus +/-650 ms of independently authored synthetic physical entry times; horizontal centroids normalized to 0..1. Synthetic source has 11 physical entries from 20 synthetic crossings.",
        caveats=[
            "Three camera-observed real events are not representative and have broader, differing temporal brackets than synthetic physical crossings.",
            "Synthetic paired sources were consumed on previous model gates; this audit does not create new independent event evidence.",
            "Farneback foreground motion can include other people; this is a camera-domain proxy, not a person silhouette or an entry location measurement.",
            "Camera brightness, texture, geometry, actors and activity differ; horizontal concentration cannot be asserted as the unique causal source of neural misses.",
            "No model predictions, identities, or cross-camera matching are used; no thresholds or trained weights are changed.",
        ],
        qualifies_real_precision_recall=False,
        qualifies_new_school_truth=False,
        production_action="none_keep_P065",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, sort_keys=True, indent=2)+"\n",
                      encoding="utf-8", newline="\n")
    return report


if __name__ == "__main__":
    out = RECEIPTS / "historical-real-vs-geometry-spatial-flow-domain-20261110.json"
    report = audit(out)
    print(json.dumps(dict(real=report["median_real"],
                          synthetic=report["median_synthetic"]), indent=2))
