# Validation datasets

Benchmark media is local data, not source code. Keep large images, videos, annotations, TensorRT engines, and benchmark outputs out of git. Tracked manifests and preparation code live here so the same evidence can be recreated on a laptop or Jetson.

## Public pose benchmark

`coco_pose_crowd` is the fixed 80-image COCO val2017 person-keypoint subset used for the August 29 pose input-path comparison. The tracked image list is frozen in `pipeline/validation/datasets/coco_pose_crowd.json`; changing the subset requires changing that manifest instead of silently picking a new crowd sample.

Canonical cache:

```text
data/benchmarks/coco_pose_crowd/
  annotations/person_keypoints_val2017.json
  images/*.jpg
  subset_manifest.json
```

Prepare it from the repo root:

```powershell
python pipeline/validation/datasets/prepare_coco_pose_crowd.py
```

Verify without downloading:

```powershell
python pipeline/validation/datasets/prepare_coco_pose_crowd.py --check
```

The preparation script downloads the official COCO 2017 keypoint annotations once, verifies the annotation SHA-256, then downloads only the 80 frozen validation images. The resulting cache is roughly tens of MB after the temporary annotation archive is removed.

## SmartCampus doorway recordings

Private/local recordings stay under `output/dataset_recordings/`. Their intended uses and limitations are documented in `docs/engineering.md`, and Session 4 crossing labels live in `pipeline/validation/ground_truth/doorway_session4.json`.

## Output convention

Put generated reports under `output/validation/<experiment>/`. Do not mix source datasets into `output/validation`; that directory is for results and disposable experiment artifacts.
