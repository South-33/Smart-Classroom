# Archived tools

These files are retained for reproducibility and historical experiments, not as normal SmartCampus entrypoints.

- `benchmark_yolo_detect_ablation.py` compares legacy/detect-only YOLO models. It does **not** represent production, which uses `yolo26n-pose` with the `pose` task.
- `benchmark_detector_tracker_only.py` measures only detector/ByteTrack behavior. Use `../benchmark_active_full_pipeline.py` for end-to-end detector + recognition replay.
- `raw_frame_recorder.html` is an old standalone capture utility. It is intentionally out of the active tools surface so it is not mistaken for a current pipeline preview.
- `benchmark_tracker_stability_legacy.py` is an experiment-era denoise/tracking script that depends on removed helpers and the old single-stream tracker backend.

Do not promote results from this directory as production evidence without explicitly documenting the non-canonical path being tested.
