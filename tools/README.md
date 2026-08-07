# SmartCampus tools

This directory contains operational and evaluation entrypoints. The important rule is that **tools do not define the production pipeline**. The shared contract lives in `src/smartcampus/pipeline_contract.py`, and normal tools should read `config.json` or the generated Jetson production config rather than hard-coding a model/task.

## Canonical entrypoints

- `run_production_engine.py` — live Jetson engine. This is the only production camera/model owner.
- `benchmark_active_full_pipeline.py` — recorded-video replay of the detector + tracker + face-recognition path. Use this for end-to-end pipeline benchmarking.
- `profile_pipeline_workloads.py` — workload/profile wrapper around the full pipeline benchmark.
- `benchmark_enrollment_templates.py` — enrollment-template and matcher-strategy evaluation.
- `evaluate_raw_passage_recording.py` — labelled passage/crossing evaluation.
- `video_labeler.html` — manual labelling UI only; it does not define or run the edge inference stack.

Before a normal local replay, validate the config:

```powershell
python -m smartcampus.pipeline_contract --config config.json
```

The canonical detector contract is:

- YOLO model family: `yolo26n-pose`
- Ultralytics task: `pose`
- runtime detector max side: `608`
- SCRFD detector size: `320x320`
- recognition face path: `scrfd`

Locally the detector is normally the `.pt` file; Jetson runs the TensorRT `.engine` built from the same model family. `scrfd` here describes the face-recognition crop/detector path and is separate from the YOLO person/pose detector.

## Experiments

Ablations are allowed, but they must be explicit. If a tool overrides the detector model, task, detector size, or face path, its command/output should make that override obvious. Do not silently substitute `yolo26n.pt`, `yolo26s.pt`, `detect`, or `pose_first_hybrid` and call the result production-equivalent.

Standalone HTML utilities must stay passive: recording, labelling, or visualisation only. Do not build a second YOLO/AdaFace pipeline in HTML for convenience; reuse the shared Python pipeline or the hosted enrollment browser logic as appropriate.

## Archive

`tools/archive/` contains old or deliberately narrow utilities that are retained for historical experiments. They are not canonical entrypoints and should not be the starting point for new work.
