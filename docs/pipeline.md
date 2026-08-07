# SmartCampus pipeline contract

SmartCampus has one inference pipeline with two execution environments: the Jetson live runtime and local recorded-data replay. They share the same Python components and model family; hardware-specific files differ only where necessary.

## Canonical production stack

| Stage | Canonical choice |
| --- | --- |
| Person detection + pose | YOLO `yolo26n-pose` |
| Ultralytics task | `pose` |
| Runtime detector max side | `608` |
| Tracking | `configs/bytetrack_live.yaml` / shared `UltralyticsBatchedByteTracker` |
| Face candidate path | `scrfd` at `320x320` |
| Face embedding | AdaFace IR101 RGB-v1 |
| Jetson detector artifact | `yolo26n-pose.engine` |
| Local detector artifact | `models/person/yolo26n-pose.pt` |

The YOLO pose model is the **person detector/tracker input**. `recognition.face_path_mode = scrfd` is a separate choice for extracting face candidates before AdaFace. The optional `pose_first_hybrid` face path is an experiment and is not the production default.

The machine-readable constants live in `src/smartcampus/pipeline_contract.py`. The portable `config.json` mirrors the canonical model/task/detector sizes. Jetson deployment builds the TensorRT engine from the same model family and writes an ignored hardware-specific `.codex/jetson_production_config.json`.

Validate any config before treating a local result as production-equivalent:

```powershell
python -m smartcampus.pipeline_contract --config config.json
```

## Where code should run

### Jetson live runtime

`tools/run_production_engine.py` owns cameras and models. Operator and kiosk processes consume shared-memory/status outputs; they must not instantiate another detector or face embedder.

Normal deployment:

```powershell
.\dev.ps1 jetson deploy
```

Normal health check:

```powershell
.\dev.ps1 jetson health
```

### Laptop/local replay

Use the same `src/smartcampus` implementations on recorded clips. The canonical end-to-end replay entrypoint is `tools/benchmark_active_full_pipeline.py`; `tools/profile_pipeline_workloads.py` wraps that benchmark for workload profiling.

Do not create a second simplified inference implementation just to preview or benchmark something. If a test needs a different model/task/face path, make the override explicit and label the report as an ablation.

### Hosted enrollment web

The web app uses MediaPipe Face Landmarker for **browser guidance and capture selection only**. It does not replace the edge recognition pipeline. Authoritative enrollment embeddings are produced by the shared SCRFD/AdaFace backend path.

Standalone HTML utilities should be limited to recording, labelling, inspection, or visualisation. They should not choose their own YOLO/AdaFace stack.

## Active vs archived tools

See `tools/README.md` for the active entrypoints. Historical or deliberately narrow tools live under `tools/archive/` so they are available for reproducibility without looking like normal pipeline commands.

## Benchmark evidence rule

A result may be described as production-equivalent only when the report identifies the canonical detector model family, `pose` task, detector max side `608`, and production face path. If any of those differ, report the result as an experiment/ablation instead.
