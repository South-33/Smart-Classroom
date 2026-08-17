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

Time-based passage state must advance on normal engine cycles even when no new motion evidence is emitted. Pending handoffs have a TTL; tying expiry only to future motion evidence can leave quiet-doorway state stale indefinitely and can hold downstream event recording open. Automatic event recording therefore also uses bounded 5-minute MP4 chunks inside one logical event group rather than one unbounded active file.

Automatic recording follows the same ownership rule: `smartcampus-recorder.service` consumes only preview/status IPC and must never become a camera, model, or GPU owner. Treat recording compute as reclaimable slack rather than reserved capacity: use scheduler/resource limits and pipeline-health load shedding, not CPU affinity. The Jetson-specific codec and service limits are qualified and documented in `jetson/jetson.md`.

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

## Evaluated alternatives

### PersonViT-assisted occlusion recovery

The August 14, 2026 SOMA-R investigation did not validate a production replacement for ByteTrack. No reproducible SOMA-R association implementation was public, so the controlled experiment used the released [PersonViT-S/16 S-ain-aug ONNX encoder](https://github.com/PINTO0309/PINTO_model_zoo/tree/main/502_PersonViT) inside BoT-SORT while keeping canonical YOLO detections and the SCRFD/AdaFace identity path unchanged. This is a reconstruction of the appearance-assisted idea, not SOMA-R.

On the Jetson, forced detector gaps recovered the original track after `0.5 s` but not after `1`, `2`, or `5 s`, exactly like ByteTrack and the standard BoT-SORT control. In the full production replay, ByteTrack delivered `39.13` pairs/s with `35.11 ms` cycle p95; the PersonViT sidecar delivered `28.64` pairs/s with `48.14 ms` cycle p95 and used about `131 MiB` more RSS. Keep ByteTrack as production.

The evidence is deliberately bounded: the recording had one visible person and forced empty detections are only an occlusion proxy. Do not rerun or propose this approach based on single-person continuity. Reconsider it only when either a reproducible SOMA-R tracker is published or a held-out, labeled multi-person doorway set can reject false merges, wrong-body AdaFace transfer, and duplicate/missed passage events. Any candidate must improve recovery beyond `0.5 s` while still satisfying the existing Jetson throughput and resource gates; one wrong-body identity transfer is a rejection.

The reusable harness is `pipeline/evaluation/appearance_recovery.py`; exact benchmark tracker configurations live under `pipeline/config/experiments/appearance_recovery/`. Generated reports, recorded detections, and the `86.65 MB` PersonViT model remain ignored under `output/`. The tested model SHA256 is `2349528f4c97d519a80f99ff4d8950993de7f2e37801d4c3bc8a445448b37d23`. The surrounding repositories use Apache-2.0, but the downloaded model archive contains no separate license notice; confirm redistribution terms before shipping the model.

### Jetson runtime baseline and improvement gates

The 2026-08-15 Jetson qualification is the current performance baseline; reuse it before repeating an optimization experiment. The five-minute live soak passed with median `58` combined camera FPS, median paired rate `28.684/s` against the `29.4/s` target, minimum available memory `1,408.6 MiB`, engine RSS growth below `3 MiB`, maximum temperature `59.8 °C`, and zero service/camera/ring-buffer failures. Two identical controlled production replays processed `1,095` timed pairs at `39.312–39.816` pipeline pairs/s with cycle p50 about `25 ms`, p95 `34.54–34.90 ms`, and p99 up to `48.79 ms`; both narrowly miss the strict p95 gate of `33.5 ms` and are not multi-person identity benchmarks.

The replay profile now exposes the slowest full-pair records and a separate `slowest_pipeline_pairs` list with read, detector, tracking, recognition, per-stream SCRFD/quality, and unattributed pipeline timings. Use the pipeline-sorted list for the p95 cycle gate; full-pair records also include file-decode/read time. In the repeated run, `56/1,095` pairs exceeded `33.5 ms`; the `15` face-candidate pairs reached about `50–57 ms`, while many of the remaining over-gate pairs spent `10–18 ms` in per-stream SCRFD/quality preparation and only about `0.1 ms` unattributed. Do not change model thresholds, tracker settings, model resolution, face cadence, or GPU clocks based on the p95 miss alone. The current nighttime readings (`13.8` inside luma versus target `95`; `40.8` outside versus target `225`, with exposure/low-light limits reached) require camera/lighting calibration before any ML change. The replay had only one visible person, peak face batch `1`, and no overlap; false merges, identity switches, and multi-person scaling remain unproven.

Keep the Jetson reports with the device run: `output/jetson_investigation_20260815/comparison.json` and `output/jetson_investigation_20260815_soak.json`. Requalify after changes to camera/exposure configuration, detector/tracker/recognition code or models, Jetson power/clock policy, or when refreshing the baseline after an extended operational interval.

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
