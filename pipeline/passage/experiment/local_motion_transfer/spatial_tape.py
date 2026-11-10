"""Regrid frozen paired RGB motion without rerendering Blender sources.

One Farneback calculation per camera/source-frame pair supplies both the
original 8x8 control and a 12x16 spatial candidate. Compare the recomputed
8x8 fields to the original hash-bound tape before writing any new manifest.
Historical 8x8 extractor code and its frozen hashes are left untouched.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from pipeline.passage.experiment.local_motion_transfer import motion_tape
from pipeline.passage.training.rendered_observation import rendered_frame_set_sha256


COARSE_GRID = (8, 8)
FINE_GRID = (12, 16)
CHANNELS = ("right", "left", "down", "up", "magnitude", "motion_fraction")


def fields_on_grids(previous: np.ndarray, current: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Preserve the original signed-flow and moving-pixel support semantics."""
    earlier, now = motion_tape._gray(previous), motion_tape._gray(current)
    flow = cv2.calcOpticalFlowFarneback(
        earlier, now, None, pyr_scale=.5, levels=2, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
    )
    vx, vy = flow[..., 0], flow[..., 1]
    magnitude = cv2.magnitude(vx, vy)
    moving = magnitude > motion_tape.MIN_MOTION_PX
    fields = np.stack((np.maximum(vx, 0), np.maximum(-vx, 0),
                       np.maximum(vy, 0), np.maximum(-vy, 0),
                       magnitude, moving.astype(np.float32)), axis=-1)
    fields *= moving[..., None]
    return tuple(
        fields.reshape(rows, motion_tape.HEIGHT // rows,
                       cols, motion_tape.WIDTH // cols, len(CHANNELS)).mean(axis=(1, 3))
        for rows, cols in (COARSE_GRID, FINE_GRID)
    )


def _render_paths(folder: Path, manifest: dict) -> dict[tuple[str, int], Path]:
    n = int(manifest["source_frames"])
    paths = {}
    for row in manifest["images"]:
        key = row["role"], int(row["source_frame"])
        relative = Path(row["path"])
        if (key in paths or relative.is_absolute() or ".." in relative.parts or
            key[0] not in motion_tape.ROLES or key[1] < 0 or key[1] >= n):
            raise ValueError("unsafe, duplicated or out-of-bounds source RGB path")
        paths[key] = folder / relative
    if len(paths) != 2 * n:
        raise ValueError("incomplete paired RGB source clock")
    return paths


def extract_scene(folder: Path, render_manifest: dict, coarse: np.ndarray) -> tuple[np.ndarray, float]:
    """Produce the finer grid once, rejecting any change to original 8x8 flow."""
    n = int(render_manifest["source_frames"])
    if coarse.shape != (n, 2, 8, 8, len(CHANNELS)):
        raise ValueError("original signed-flow tape has wrong shape")
    paths = _render_paths(folder, render_manifest)
    fine = np.zeros((n, 2, *FINE_GRID, len(CHANNELS)), dtype=np.float32)
    largest_difference = 0.0
    for camera, role in enumerate(motion_tape.ROLES):
        previous = cv2.imread(str(paths[role, 0]), cv2.IMREAD_COLOR)
        if previous is None:
            raise ValueError("missing initial source RGB")
        for frame in range(1, n):
            current = cv2.imread(str(paths[role, frame]), cv2.IMREAD_COLOR)
            if current is None:
                raise ValueError("missing paired source RGB")
            pooled8, pooled12 = fields_on_grids(previous, current)
            difference = float(np.max(np.abs(pooled8 - coarse[frame, camera])))
            largest_difference = max(largest_difference, difference)
            if not np.allclose(pooled8, coarse[frame, camera], rtol=0., atol=1e-6):
                raise AssertionError(
                    f"8x8 source feature drift: {role} frame {frame} "
                    f"maximum difference {difference:.8f}"
                )
            fine[frame, camera] = pooled12
            previous = current
    return fine, largest_difference


def extract(source_path: Path, coarse_tape_dir: Path, output_dir: Path) -> dict:
    """Require complete source+coarse provenance before creating new output."""
    if output_dir.exists():
        raise FileExistsError("spatial candidate tape is immutable")
    raw_source = source_path.read_bytes()
    source = json.loads(raw_source)
    coarse_manifest_path = coarse_tape_dir / "manifest.json"
    original = json.loads(coarse_manifest_path.read_text(encoding="utf-8"))
    if (source.get("kind") != "synthetic_doorway_flow_source_freeze_v1" or
        original.get("kind") != "causal_camera_local_rgb_motion_tape_v1" or
        original.get("feature_code_sha256") != motion_tape.digest(Path(motion_tape.__file__)) or
        original.get("source_sha256") != sha256(raw_source).hexdigest() or
        original.get("grid") != list(COARSE_GRID) or
        original.get("channels") != list(CHANNELS)):
        raise ValueError("frozen source and original flow-cache bindings disagree")
    source_groups = {g["name"]: g for g in source["groups"]
                     if g["split"] == original["split"]}
    expected = {(name, arm) for name in source_groups for arm in ("positive", "control")}
    recorded = {(r["family"], r["arm"]): r for r in original["records"]}
    if len(recorded) != len(original["records"]) or set(recorded) != expected:
        raise ValueError("all original paired source arms must be present exactly once")
    checked = []
    for key in sorted(expected):
        r = recorded[key]
        if (r["file"] != f"{key[0]}-{key[1]}.npz" or
            Path(r["file"]).name != r["file"]):
            raise ValueError("original tape member does not match frozen scene")
        source_arm = source_groups[key[0]]["arms"][key[1]]
        folder = motion_tape.RENDERS / source_arm["scene"]
        manifest_file = folder / "render-manifest.json"
        if (motion_tape.digest(manifest_file) != source_arm["manifest_sha256"] or
            rendered_frame_set_sha256(folder, json.loads(manifest_file.read_text(encoding="utf-8")))
                != source_arm["frames_sha256"] or
            source_arm["frames_sha256"] != r["rgb_sha256"] or
            motion_tape.digest(coarse_tape_dir / r["file"]) != r["sha256"] or
            source_arm["source_frames"] != r["frames"]):
            raise AssertionError(f"source or frozen 8x8 cache changed for {key}")
        checked.append((key, folder, json.loads(manifest_file.read_text(encoding="utf-8")), r))

    output_dir.mkdir(parents=True)
    began = perf_counter()
    records = []
    for key, folder, render_manifest, record in checked:
        with np.load(coarse_tape_dir / record["file"], allow_pickle=False) as original_file:
            coarse = original_file["flow"]
        fine, difference = extract_scene(folder, render_manifest, coarse)
        output_file = output_dir / record["file"]
        np.savez_compressed(output_file, flow=fine)
        records.append(dict(family=key[0], arm=key[1], file=record["file"],
                            sha256=motion_tape.digest(output_file),
                            rgb_sha256=record["rgb_sha256"],
                            coarse_sha256=record["sha256"],
                            frames=len(fine), max_coarse_difference=difference))
        print(f"verified 8x8 and cached 12x16 {record['file']} "
              f"({len(fine)} frames, max drift {difference:.2g})", flush=True)
    elapsed = perf_counter()-began
    report = dict(kind="camera_local_spatial_flow_tape_v1",
                  split=original["split"], source_sha256=original["source_sha256"],
                  original_tape_manifest_sha256=motion_tape.digest(coarse_manifest_path),
                  original_extractor_sha256=motion_tape.digest(Path(motion_tape.__file__)),
                  new_extractor_sha256=motion_tape.digest(Path(__file__)),
                  opencv_version=cv2.__version__, numpy_version=np.__version__,
                  flow_resolution=[motion_tape.WIDTH, motion_tape.HEIGHT],
                  grid=list(FINE_GRID), control_grid=list(COARSE_GRID),
                  channels=list(CHANNELS), camera_roles=list(motion_tape.ROLES),
                  maximum_allowed_coarse_drift=1e-6,
                  actor_identifiers_used=False, camera_identity_matching=False,
                  wall_seconds=round(elapsed, 4), records=records)
    (output_dir / "manifest.json").write_text(
        json.dumps(report, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--coarse-tape", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = extract(args.source, args.coarse_tape, args.output)
    print(f"spatialized {len(result['records'])} paired camera source clips "
          f"in {result['wall_seconds']} seconds")


if __name__ == "__main__":
    main()
