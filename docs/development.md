# Development

## Local setup

Use Python 3.10 or newer and pnpm:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
.\.venv\Scripts\python.exe -m pip install -e ".[prototype,desktop,test]"
pnpm --dir web install
.\dev.ps1 doctor
```

JetPack needs NVIDIA-compatible PyTorch and ONNX Runtime builds; do not replace
the Jetson environment with the laptop install.

## Everyday commands

```powershell
.\dev.ps1 test
.\dev.ps1 test tests/test_edge_contracts.py -q
.\dev.ps1 desktop
.\dev.ps1 web-build
.\dev.ps1 jetson plan
.\dev.ps1 jetson deploy
.\dev.ps1 jetson check
.\dev.ps1 jetson desktop logs
```

`smartcampus.desktop` is now a compatibility entry point for the lightweight
operator client. It does not run an in-process camera/model pipeline.

## Production boundaries

- `src/smartcampus/edge/engine.py` owns orchestration and recovery.
- `edge/scheduler.py` owns latest-only paired cadence.
- `camera_reader_process.py` and `linux_camera_capture.py` own physical capture.
- `backends/ultralytics_batched.py` owns shared detector inference.
- `edge/recognition.py` owns per-stream identity state.
- `edge/motion.py` owns optional local pose-sequence features; `edge/passage.py`
  owns timestamped two-camera reconciliation and conservative occupancy state.
- `hosted_enrollment.py` owns the Convex/R2 protocol; `edge/enrollment.py`
  supplies its narrow production adapter.
- `preview_ipc.py` owns raw-frame and atomic-status IPC.
- `edge/operator.py` and `tools/run_kiosk_display.py` are clients only.
- `config.py` owns camera/model leaf validation; `edge/config.py` owns the
  versioned production envelope.

Keep GPU calls on the engine's persistent owner. Do not introduce a second
SCRFD/AdaFace stack for enrollment, a frame-history queue, JPEG preview
round-trips, per-frame logs, or GUI imports in the engine.

## Configuration

`config.json` is the portable, versioned production schema. The Jetson generator
creates ignored `.codex/jetson_production_config.json` with target-built
TensorRT paths and physical camera profiles. Deploys preserve device-local UVC
controls and explicit exposure calibration values.

The retired experiment schema is accepted only by
`tools/migrate_production_config.py` as a one-time source. Production engine
startup rejects unknown top-level sections and unsupported versions.

Machine-specific SSH information belongs only in ignored
`.codex/jetson.env`, templated by `jetson/env.example`.

## Test policy

Keep unit tests for boundaries whose failure is expensive or subtle:

- config validation;
- scheduler pairing/latest-only behavior;
- shared-memory atomicity;
- identity ranking and immutable registry swaps;
- exposure stale-frame rejection;
- enrollment state transitions;
- control-message validation.

Use fake boundaries only for contracts. Real cameras and CUDA need the separate
Jetson checks and soak monitor. Avoid getter tests, deleted-feature tests, large
UI snapshots, and tests coupled to private implementation structure.

## Web enrollment

`web/` is the authoritative enrollment frontend.

```powershell
pnpm --dir web dev
pnpm --dir web build
```

Browser code uploads curated source images and metadata. Canonical SCRFD/AdaFace
embeddings are computed on the Jetson with the same already-loaded stack used
for live recognition.

## Passage development

`tools/synthetic_passage.py` generates camera-perspective training
augmentation. It covers partial edge and near-camera people, queues,
occlusion, dropped/reborn tracks, false tracks, and independent camera
cadence. It is deliberately not a substitute for detector/tracker replay:
its paths and labels are scripted, boxes are projected from synthetic pose,
and its pose direction is cleaner than YOLO output.

`tools/train_passage_motion.py` splits whole episodes (never overlapping
temporal windows), fits confidence temperature only on validation episodes,
and writes a companion `*.report.json`. Keep the resulting ONNX file outside a
live config until a separate replay has measured real paired-camera,
event-level precision, recall, duplicate events, and false entries. A live
config needs `passage.model_path` plus normalized image-plane `doorway_lines`
for `inside` and `outside`; never use the LiDAR floor map as a runtime model
input. Start `passage.shadow_only: true` and promote only after that real-data
evaluation proves the thresholds.

The **Record dataset** tab saves paired review videos and only status tracks
whose engine frame index exactly matches the stored preview. This avoids
silently pairing a detector result with the wrong image. Run
`tools/evaluate_passage_recordings.py` with the candidate model and the
calibrated production config to report take-level misses, duplicate crossings,
and false events. Labels `Entry`, `Exit`, and the listed no-crossing labels are
scorable; multi-person takes require person-level annotations and are skipped.

`tools/calibrate_passage_geometry.py` writes one of those lines from two
operator clicks on a representative still; it never opens a physical camera or
interrupts the engine.

## Documentation ownership

- `README.md`: architecture, pipeline, performance, acceptance.
- `camera.md`: physical cameras and exposure.
- `jetson/README.md`: Jetson deployment, hardware, and operations.
- `docs/development.md`: local workflow and ownership.

Update one owner instead of duplicating instructions.

## Repository layout

Keep the tree navigable by separating source, active assets, generated state,
and history:

- `src/smartcampus/` is the production Python package; `src/smartcampus/edge/`
  contains orchestration and IPC clients.
- `tools/` contains generic diagnostics, calibration, evaluation, and soak
  entry points. Jetson deployment and hardware tooling lives under `jetson/`.
  Retired experiments stay in a clearly named domain archive rather than in
  the production package.
- `models/person/` and `models/face/` contain active detector/pose weights and
  active AdaFace checkpoints. `models/archive/` is for retired weights kept for
  reproducible comparisons.
- `data/models/` is reserved for generated/runtime model artifacts such as the
  passage ONNX file; it is not the home for active face or person checkpoints.
- `data/scenes/` and `data/evaluation/` are local fixtures; `data/runtime/` is
  mutable device state. None belongs in a normal source commit or deploy.
- `output/` contains generated reports and `output/archive/` contains old
  runs. Retired tool probes are under `tools/archive/`; do not create a global
  catch-all archive.
- `.codex/` is ignored machine-local state only (SSH facts, generated Jetson
  config, and environment snapshots). Reusable scripts and documentation must
  live in tracked `tools/` or `docs/` so any harness can use them.

The active web enrollment client is `web/`. The former experimental
`student-app/` is no longer in the working tree; Git history is the reference
for that retired prototype, and production code must not depend on it.
