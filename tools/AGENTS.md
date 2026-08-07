# Tooling rules

The canonical SmartCampus pipeline contract is defined by `src/smartcampus/pipeline_contract.py`.

- Normal tools must load the shared config/contract instead of hard-coding a detector model, task, detector size, or recognition face path.
- Canonical person detection/tracking is the `yolo26n-pose` model family with Ultralytics `pose` and detector max side `608`.
- Canonical face recognition remains SCRFD at `320x320` + AdaFace (`recognition.face_path_mode = scrfd`). Do not confuse the YOLO pose detector with the optional `pose_first_hybrid` face-crop experiment.
- `tools/benchmark_active_full_pipeline.py` is the canonical recorded replay benchmark. Narrower or historical utilities under `tools/archive/` are not production-equivalent.
- Intentional ablations may override the contract only with an explicit CLI/config choice and must label their output as non-canonical.
- HTML tools may record, label, inspect, or visualise data. Do not implement a separate YOLO/AdaFace inference pipeline in standalone HTML.
- Keep generated media, benchmark reports, temporary model assets, and ad-hoc harness code under ignored `data/`, `output/`, or `tmp/`, not beside tracked entrypoints.
