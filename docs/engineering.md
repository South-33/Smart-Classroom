# Engineering

This file contains SmartCampus-specific engineering rules that are easy to get wrong and costly to rediscover. It is not a general development guide.

## One production pipeline

Laptop replay and Jetson production must use the same runtime implementation under `pipeline/src/smartcampus/`. Do not build a second detector/face stack for previews, demos, or benchmarks.

The canonical production contract is:

- YOLO `yolo26n-pose`, Ultralytics task `pose`, detector max side `608`;
- ByteTrack config at `pipeline/config/bytetrack_live.yaml`;
- SCRFD face detection/cropping at `320x320`;
- AdaFace IR101 WebFace12M RGB-v1 embeddings;
- Checkpoint-bound TensorRT `.engine` artifacts accelerate YOLO and AdaFace on Jetson; portable `.pt` files remain the source of truth and the model, preprocessing, and identity namespace stay unchanged.

`pipeline/src/smartcampus/pipeline_contract.py` is the machine-checkable source of truth:

```powershell
.\dev.ps1 pipeline check
```

Experiments may override the contract only explicitly and must identify themselves as experiments. Archived tools are not production starting points.

## Runtime ownership

The production engine is the only owner of physical cameras and inference models. It owns camera capture, YOLO/ByteTrack, SCRFD, AdaFace, identity state, hosted enrollment processing, doorway state, and preview/status publication.

The kiosk and operator applications are IPC clients. They must not instantiate cameras, Torch, ONNX Runtime, Ultralytics, SCRFD, or AdaFace independently.

Hosted enrollment also uses the engine's existing SCRFD/AdaFace owner through bounded low-priority work rather than creating another GPU owner.

## Configuration boundaries

- `config.json` is the tracked portable production configuration.
- `.codex/jetson_production_config.json` is generated and ignored; it owns Jetson TensorRT paths and physical camera calibration.
- `.codex/jetson.env` is ignored laptop-side device/SSH configuration.

Do not copy machine-specific `.codex` or environment state into tracked files or deployment payloads.

## Recognition and enrollment invariants

AdaFace embeddings are tied to the checkpoint and preprocessing contract. The active production namespace is WebFace12M RGB-v1; old BGR or different-checkpoint vectors must not be mixed into it.

Enrollment source images and hashes are the durable source material. Embeddings/templates are derived data and should be rebuilt from verified source media when the checkpoint, color processing, alignment, or embedding contract changes.

A failed enrollment update must not destroy the previous usable identity. Research enrollment/evaluation may produce reports but must not silently mutate the active production identity registry.

## Replay and entry evaluation

Use the production implementation for recorded-video evaluation:

```powershell
.\dev.ps1 pipeline replay ...
.\dev.ps1 pipeline profile ...
.\dev.ps1 pipeline enrollment ...
```

For doorway work:

```powershell
.\dev.ps1 entry record ...
.\dev.ps1 entry evaluate ...
.\dev.ps1 entry raw ...
.\dev.ps1 entry calibrate ...
.\dev.ps1 entry inspect ...
```

Dual-camera recordings contain capture timing metadata. Use that mapping when aligning streams; do not assume equal media timestamps or frame indices across independent cameras.

Performance or recognition claims require the relevant replay/physical benchmark. Unit tests alone do not establish throughput or recognition quality.

## Validation and deployment

Use the root harness rather than depending on remembered internal paths:

```powershell
.\dev.ps1 doctor
.\dev.ps1 test
pnpm --dir web exec tsc --noEmit
pnpm --dir web test
pnpm --dir web build
```

For Jetson-impacting work, verify the real device:

```powershell
.\dev.ps1 jetson deploy
.\dev.ps1 jetson health
```

`jetson deploy` intentionally has one deterministic path: sync source, regenerate production config, refresh service launchers, run smoke/acceleration/camera checks, wait for the engine to become ready, and reload the desktop clients. Device-local model artifacts and credentials are not part of the normal source payload.

Vercel production deploys normally come from pushing tested `main` through the GitHub integration. Do not run a manual Vercel production deploy during the normal workflow. Deploy Convex separately only when Convex production functions or schema changed. Hosted pilot enrollment also requires `PILOT_ACCESS_CODE` in the Convex environment; it must never be a `VITE_*` client variable.

See [`../jetson/jetson.md`](../jetson/jetson.md) for device operations and recovery. See [`cameras.md`](cameras.md) for all physical camera, exposure, and calibration knowledge.

## Repository hygiene

The tracked tree is domain-first. Do not recreate generic root `src/`, `tools/`, `models/`, or `configs/` directories. Historical code belongs in the owning domain's `archive/` directory.

Generated outputs, local recordings, runtime state, private environment files, and large local face checkpoints stay ignored. Keep one tracked project `AGENTS.md` at the repository root.
