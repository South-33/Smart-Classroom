# Architecture

SmartCampus2 has one production inference pipeline and several product domains around it. The repository layout mirrors those ownership boundaries so a new contributor can find the right code without first learning historical folder conventions.

## Domain boundaries

### `pipeline/`

`pipeline/` owns inference/runtime behavior shared by laptop replay and Jetson production.

- `pipeline/src/smartcampus/` — production Python package.
- `pipeline/models/person/` — active tracked YOLO person/pose weights.
- `pipeline/models/face/` — active local AdaFace checkpoints; large checkpoints are ignored.
- `pipeline/config/` — pipeline-owned model/tracker configuration.
- `pipeline/evaluation/` — replay, profiling, face-path, enrollment-template, and other pipeline evaluations that import the production implementation.
- `pipeline/archive/` — explicit historical/ablation tools. Nothing here is a normal production entrypoint.
- `pipeline/run.py` — live engine entrypoint.

The canonical contract is defined by `pipeline/src/smartcampus/pipeline_contract.py` and mirrored by tracked `config.json`:

| Component | Production contract |
|---|---|
| Person detector | `yolo26n-pose` family |
| Ultralytics task | `pose` |
| Detector max side | `608` |
| Tracker | `pipeline/config/bytetrack_live.yaml` |
| Face detector/crop | SCRFD `320x320` |
| Face embedder | AdaFace IR101 WebFace12M RGB-v1 |
| Jetson detector artifact | TensorRT `.engine` built from the same YOLO family |

Local experiments may override a setting explicitly, but they must still reuse production code and identify themselves as experiments.

### `entry/`

`entry/` owns work whose goal is doorway passage/entry behavior rather than general model runtime:

- synchronized dual-camera recording;
- passage evaluation;
- raw passage replay;
- doorway geometry calibration;
- passage-motion training;
- manual labelling and replay inspection.

The live passage state machine remains inside the production `smartcampus` runtime because the engine executes it in-process. Entry tooling imports that implementation instead of maintaining a second copy.

### `desktop/`

`desktop/` contains the operator and kiosk launchers. They are deliberately thin clients. They may read preview/status IPC and send control requests, but they must not import Torch, ONNX Runtime, Ultralytics, or create camera/model owners.

### `web/`

`web/` owns the hosted browser UI and Convex backend. Browser enrollment collects curated source media and metadata; canonical production embeddings are computed by the Jetson's existing SCRFD/AdaFace stack.

### `jetson/`

`jetson/` owns device concerns only:

- sync/deploy/SSH/VNC helpers;
- systemd user-service installation;
- hardware and acceleration checks;
- camera/exposure calibration;
- bounded health telemetry;
- Jetson-specific artifact generation and migration.

It does not contain a second inference implementation. Jetson service wrappers launch `pipeline/run.py` and desktop clients from their owning domains with `pipeline/src` on `PYTHONPATH`.

## Production engine ownership

The production engine is the sole owner of:

- both physical camera capture processes;
- YOLO/ByteTrack person processing;
- SCRFD face detection;
- AdaFace embedding;
- identity matcher/registry state;
- hosted enrollment processing;
- passage/entry state;
- preview/status IPC publication.

Operator and kiosk processes are read-mostly IPC clients. Hosted enrollment borrows the engine's existing face stack through its bounded low-priority GPU admission path. This keeps one CUDA/model owner and prevents enrollment or UI code from competing with live inference.

## Camera scheduling

Each camera has an isolated capture child feeding a bounded lease buffer. Capture never waits for inference or preview. While both readers are healthy, the latest-frame scheduler emits A+B work so the detector receives paired input. A single-camera batch is valid only after the other reader is explicitly considered down.

`ring_no_free_slots` is a backpressure alarm: inference/preview must release leases rather than making capture block.

## Identity and enrollment

Production embeddings are namespaced by backend/preprocessing contract. RGB-v1 AdaFace embeddings are incompatible with older BGR vectors even when dimensions match.

A verified full hosted enrollment is source-backed replacement for one label: uploaded JPEGs remain the durable source material, while the active registry contains raw samples plus derived templates. Checkpoint/color/preprocessing changes rebuild from verified source media rather than relabelling old vectors.

## Configuration

- `config.json` — tracked portable production configuration.
- `config.example.json` — tracked reference configuration.
- `.codex/jetson_production_config.json` — ignored generated Jetson config containing physical camera calibration and device-local TensorRT paths.
- `.codex/jetson.env` — ignored laptop-side SSH/device connection settings.

Do not copy machine-specific `.env`/`.codex` state into deployment archives.

## Archives and experiments

Archive by owner, not globally:

```text
pipeline/archive/
jetson/archive/
```

Add another domain archive only when that domain actually has historical material. An archived script may contain historical paths/assumptions and is not required to satisfy the current production contract.

Durable benchmark conclusions should become tests, configuration, or a short statement in current architecture/workflow docs. One-off investigation reports belong in generated/ignored output rather than accumulating as permanent Markdown files.
