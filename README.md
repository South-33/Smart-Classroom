# SmartCampus2

SmartCampus2 is the production codebase for the dual-camera SmartCampus entry system: person detection/tracking, face recognition, doorway entry/exit reasoning, hosted enrollment, the local operator/kiosk clients, and Jetson deployment.

The repository is intentionally organized by **what you are trying to work on**. Start at the root, choose the domain, then go deeper.

## Repository map

| Doorway | What belongs there |
|---|---|
| `pipeline/` | **The one production inference pipeline**: Python runtime package, active detector/face models, tracker config, replay/benchmark tools, and explicit pipeline experiments/archive. |
| `entry/` | Doorway/entry work: passage evaluation, recording, geometry calibration, motion training, labelling, and replay inspection. |
| `desktop/` | Operator and physical-kiosk launchers. These are clients of the production engine, not inference owners. |
| `web/` | Hosted enrollment/test console and Convex functions. |
| `jetson/` | Jetson deployment, services, health checks, camera/hardware calibration, remote access, and device-specific archive. |
| `data/` | Shared runtime/evaluation data. Most local recordings and runtime state are intentionally ignored by Git. |
| `tests/` | Cross-domain automated tests. |
| `docs/` | Small shared documentation set: architecture, development workflow, and cameras. |

Root contains only repository-wide control files such as `dev.ps1`, `config.json`, `pyproject.toml`, and deployment metadata. Do not add a new generic root `tools/`, `models/`, `configs/`, or `src/` drawer; put work in the owning domain.

## Canonical production pipeline

There is one production inference implementation under `pipeline/src/smartcampus/`. Local replay and Jetson production both import that same code.

Current contract:

- person detector/tracker input: `pipeline/models/person/yolo26n-pose.pt`
- Ultralytics task: `pose`
- detector max side: `608`
- tracker: `pipeline/config/bytetrack_live.yaml`
- face detection/crop path: SCRFD at `320x320`
- face embedding: AdaFace IR101 WebFace12M, RGB-v1
- Jetson detector artifact: TensorRT `yolo26n-pose.engine` built from the same model family

`pipeline/src/smartcampus/pipeline_contract.py` is the machine-checkable source of truth. Validate it through the root harness:

```powershell
.\dev.ps1 pipeline check
```

Normal tools should read `config.json` or the generated Jetson production config. An experiment that changes detector model/task/size or face path must make that override explicit and must not present itself as production-equivalent.

## Runtime ownership

The Jetson production engine is the **only** camera/model owner. It owns both cameras, YOLO/ByteTrack, SCRFD, AdaFace, identity state, hosted enrollment processing, passage state, and shared-memory/status publication.

The operator and kiosk applications consume shared-memory previews/status and send bounded control requests. They must not start their own YOLO/SCRFD/AdaFace/camera stacks.

Hosted enrollment uses the same already-loaded SCRFD/AdaFace owner at low priority between live batches. Source JPEGs remain the durable source of truth in R2; embeddings are derived, backend-versioned data.

## Supported commands

Use the root developer entry point rather than memorizing internal script paths:

```powershell
.\dev.ps1 doctor
.\dev.ps1 pipeline check
.\dev.ps1 pipeline replay ...
.\dev.ps1 entry record ...
.\dev.ps1 entry evaluate ...
.\dev.ps1 test
.\dev.ps1 web-build
.\dev.ps1 desktop
.\dev.ps1 clean

.\dev.ps1 jetson doctor
.\dev.ps1 jetson check
.\dev.ps1 jetson health
.\dev.ps1 jetson deploy
.\dev.ps1 jetson vnc
```

For direct domain work, the important entrypoints are intentionally obvious:

```text
pipeline/run.py                     live production engine entrypoint
pipeline/evaluation/replay.py       canonical recorded-video pipeline replay
pipeline/evaluation/profile.py      workload profiler around canonical replay
pipeline/evaluation/enrollment_templates.py

entry/record.py                     synchronized dual-camera recording
entry/evaluate.py                   saved passage evaluation
entry/evaluate_raw.py               raw detector/tracker/passage evaluation
entry/calibrate.py                  doorway geometry calibration
entry/labeler.html                  manual video labelling UI
entry/inspect.py                    synchronized replay inspection UI generator

desktop/operator.py                 operator application launcher
desktop/kiosk.py                    physical kiosk launcher
```

Jetson-only commands remain under `jetson/tools/` because they operate on device hardware/services rather than define another inference pipeline.

## Development setup

On Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
.\.venv\Scripts\python.exe -m pip install -e ".[prototype,desktop,test]"
pnpm --dir web install
.\dev.ps1 doctor
.\dev.ps1 test
.\dev.ps1 web-build
```

`dev.ps1` explicitly exposes `pipeline/src` to Python, so supported repo commands do not depend on a stale editable-install source path.

See [`docs/development.md`](docs/development.md) for normal development/replay/deployment workflow, [`docs/architecture.md`](docs/architecture.md) for runtime boundaries, [`docs/cameras.md`](docs/cameras.md) for camera-specific behavior, and [`jetson/README.md`](jetson/README.md) for device operations.

## Deployment

### Web

The normal Vercel production path is GitHub automation:

1. build/test locally;
2. commit a coherent change;
3. push `main`;
4. verify the resulting production deployment and public route.

Do not manually `vercel deploy` during the normal workflow.

Deploy Convex separately only when Convex production functions/schema changed.

### Jetson

Use:

```powershell
.\dev.ps1 jetson deploy
.\dev.ps1 jetson check
.\dev.ps1 jetson health
```

The generated, ignored `.codex/jetson_production_config.json` contains TensorRT artifact paths and physical camera calibration. `config.json` remains the portable tracked production schema.

## Data and archives

- Keep current code/assets in their owning domain.
- Keep historical experiments in the owning domain's `archive/` directory.
- Do not use archived utilities as normal entrypoints.
- Large local face checkpoints, generated TensorRT/ONNX artifacts, runtime state, recordings, benchmark output, and private environment files are intentionally ignored.
- Git history is the long-term history; do not keep dead duplicate application files merely because they might be useful someday.

## Production quality bar

A structural or pipeline change is not complete because imports compile. Before merging/pushing, verify the relevant combination of:

```powershell
.\dev.ps1 doctor
.\dev.ps1 test
pnpm --dir web exec tsc --noEmit
pnpm --dir web build
python -m compileall -q pipeline entry desktop jetson\tools
```

For Jetson-impacting changes, also verify the actual device with `jetson check` and `jetson health`. Performance claims require the relevant replay/physical benchmark rather than inference from unit tests.
