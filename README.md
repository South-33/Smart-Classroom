# SmartCampus Edge Identity

SmartCampus is a dual-camera face-recognition system for an NVIDIA Jetson Orin
Nano Super. The production path detects and tracks people, quality-gates face
crops, matches AdaFace embeddings, synchronizes browser enrollments, and
publishes lightweight previews. Guest memory, PAD experiments, video jobs, and
local enrollment are deliberately outside this production core. Passage logic
is an optional, disabled-by-default shadow subsystem until it has passed
camera-specific replay validation.

## Production shape

```text
ELP MJPEG capture child ─┐
                         ├─ latest-pair scheduler ─ one GPU owner ─ identity
Arducam YUYV child ──────┘                              │
                                                       ├─ enrollment queue
                                                       └─ shared-memory IPC
                                                              ├─ kiosk
                                                              └─ operator
```

- `smartcampus-engine` is the only process that owns cameras or models.
- Each camera has one spawned, restartable capture process and a
  reader-pinned three-slot shared-memory buffer.
- The parent keeps at most one unconsumed frame per camera.
- While both cameras are healthy, inference starts only with a two-frame batch.
  Startup waits for both first frames. A single-camera batch is allowed only
  after the other capture process is explicitly down.
- Pair dispatch is paced to 95% of the slower configured camera rate. Camera
  notifications replace pending frames; they do not wake inference early or
  create a queue. With 30 and 29.9 FPS cameras, the target is about 28.4 paired
  batches/s, subject to actual inference capacity.
- YOLO/ByteTrack, shared SCRFD, face quality, AdaFace, matching, and enrollment
  all use one persistent GPU execution owner.
- YOLO filters NMS and tracking to the only production class, `person`; removed
  entry experiments no longer spend CPU post-processing irrelevant classes.
- Kiosk and operator processes read downscaled raw frames and atomic JSON
  status. They do not import PyTorch, ONNX Runtime, Ultralytics, or camera code.

This makes the camera/UI lifetime independent from the GPU lifetime: either UI
can restart without touching inference, and either camera child can recover
without restarting its peer.

## Live pipeline

```text
latest A+B frames
  -> YOLO26n TensorRT batch 2
  -> ByteTrack state per camera
  -> SCRFD on scheduled face candidates
  -> deterministic face-quality gate
  -> AdaFace IR101 batch (maximum two faces per Jetson forward)
  -> immutable enrollment snapshot match
  -> raw shared-memory preview + structured health snapshot
```

Recognition uses accept, hold, and unknown states. It requires repeated strong
evidence and a distinct-label margin before locking an identity. A registry
mutation atomically saves the new store and swaps the immutable matcher
generation, so adding, renaming, or deleting an identity cannot shift an index
under a live match.

Browser enrollment lives in `web/`. Convex/R2 network work runs outside model
locks. The engine accepts one pending enrollment session and one image at a
time, uses the already-loaded SCRFD/AdaFace stack between live batches, and
defers only under critical memory pressure.

## Recording doorway examples

The operator's **Record dataset** tab captures both current preview streams as
one paired take without opening the cameras or importing the inference stack.
The intended workflow is:

1. Press **Record**.
2. Perform one entry, exit, turn-away, loiter, or multi-person action.
3. Press **Stop recording**.
4. Select or type the action label, optionally name the person and describe the
   motion in plain language, then press **Save label**.

Every take appears in the same tab and is stored under
`output/entry_recordings/<session>/` with camera A/B video, a `manifest.json`,
and paired frame/capture timestamps in `samples.jsonl`. Unlabeled takes remain
visible as `UNLABELED`; they are never silently discarded.

These are downscaled, annotated operator previews intended for doorway event
and trajectory evaluation. They are not substitutes for raw camera recordings
when benchmarking detector image accuracy.

## Optional pose-aware passage shadow

The entry/exit subsystem is split into two parts: a compact temporal motion
classifier labels local track behavior (`approach`, `emerge`, `pass-by`,
`retreat`, or `wait`) from each camera's own box and pose sequence; deterministic
code then reconciles compatible A/B evidence by capture time. It does not
consume bird's-eye coordinates or assume ByteTrack IDs survive between cameras.

The optional calibration is one normalized **image-plane** doorway line per
camera. The system projects each person box's bottom-center onto that line to
compare lateral position; it does not transform a live box into the LiDAR floor
plan. Keep `passage.enabled` false until a model, both image-plane lines, and
labeled replay results are available. Start with `shadow_only: true`; only then
allow it to update occupancy.

Use a representative still from each view to mark those two lines:

```powershell
python tools/calibrate_passage_geometry.py --image inside.png --role inside
python tools/calibrate_passage_geometry.py --image outside.png --role outside
```

```powershell
python tools/synthetic_passage.py --output output/passage/episodes.jsonl --episodes 800 --seed 7
python tools/train_passage_motion.py output/passage/episodes.jsonl --output data/models/passage_motion.onnx
```

The trainer holds out complete episodes, calibrates confidence on validation
episodes, and writes `passage_motion.report.json`. That report is local-motion
diagnostics only—not an authorization to update occupancy. The generator has
perspective, cadence jitter, partial edge/near-camera people, queues,
occlusion, track loss, and transient false tracks, but it still has scripted
routes and idealized detector inputs. Use it as augmentation. Record and label
real paired actions, replay them through the exact YOLO pose/ByteTrack stack,
and measure event-level false entries, misses, and duplicates before enabling
authority.

New takes also save frame-index-matched live tracker/pose observations beside
the review videos. After labelling a take as `Entry`, `Exit`, or a no-crossing
negative, score it with the candidate model and calibrated lines:

```powershell
python tools/evaluate_passage_recordings.py --recordings output/entry_recordings --model data/models/passage_motion.onnx --config .codex/jetson_production_config.json --output output/passage/real_event_report.json
```

`Two people crossing` is intentionally skipped until it has per-person event
labels; guessing a one-person ground truth would make the report dishonest.

## Measured Jetson baseline

The clean engine was physically measured with both the kiosk and operator
running on 2026-07-26:

| Metric | Result |
|---|---:|
| Paired batches | 26–27.5/s |
| Combined processed frames | 52–55 FPS |
| Paired ratio | 100% |
| YOLO batch p50 | 28–29 ms |
| ELP decode/read cadence | about 31.8 ms |
| ELP parent copy | about 0.85 ms |
| Engine RSS | about 3.65–3.82 GiB |
| GPU temperature | 57–59°C |
| GPU clock | 816 MHz |
| OC3 change | 0 |

The pose path later exposed a person-active CPU regression that looked like a
YOLO slowdown: ByteTrack's tiny Kalman matrices caused multithreaded BLAS to
spin all six Orin cores. The engine now fixes BLAS/OMP to one thread before any
numerical runtime is imported. With one active pose track, live p50 changed
from roughly 11-14 ms to 1.5 ms for ByteTrack; paired YOLO returned to about
27 ms and the complete batch to about 31 ms. Operator diagnostics report the
outer YOLO prediction separately from Ultralytics preprocess, TensorRT
inference, and postprocess timing so this failure cannot be misdiagnosed as GPU
capacity again.

The production engine passed its 18-hour physical dual-camera soak on
2026-07-28:

| Acceptance measure | Result |
|---|---:|
| Engine PID changes / camera reader restarts | 0 / 0 |
| Combined FPS, median / final | 54.0 / 54.0 |
| Per-camera AI FPS, median | 27.0 |
| Paired batching | 100% |
| Detector p50, initial / final stable window | 26.110 / 26.361 ms |
| Stable engine RSS growth | -8.0 MiB |
| Maximum temperature | 60.5°C |
| OC3, start / end | 2 / 2 |
| CUDA, NvMap, OOM, or runtime failure logs | 0 |

The monitor collected 6,418 samples over 64,800 seconds. Every automated gate
passed, including at least 40 combined FPS, at least 99% paired batching, final
normalized throughput of at least 90%, detector degradation below 15%, RSS
growth below 256 MiB, and temperature below 70°C.

The preceding run exposed a late AdaFace `cublasCreate` allocation failure on
Jetson Linux r36.4.7. The production stack now creates and warms the persistent
AdaFace CUDA owner for batch sizes one and two before capture and enrollment
start. The passing soak had no engine restart or matching allocation failure.

Post-soak acceptance also verified:

- one seven-image browser enrollment completed on the shared live model stack
  and became part of the registry without restarting the engine;
- forced failure and recovery of each camera child independently returned to
  52.5 combined FPS on the same engine PID;
- restarting both UI clients left the engine PID unchanged at 54 FPS;
- a manual camera write returned exact applied readback and disabled
  face-priority exposure.

## Repository map

```text
src/smartcampus/edge/       production engine, scheduler, IPC clients, controls
src/smartcampus/backends/   YOLO/ByteTrack, SCRFD provider policy, AdaFace
src/smartcampus/            camera, exposure, identity, enrollment leaf modules
tools/                      generic diagnostics, calibration, evaluation, and soak tools
jetson/                     Jetson deployment, hardware notes, and Jetson-only tooling
tests/                      focused contract and policy tests
web/                        authoritative browser enrollment app
models/person/              active YOLO detector and pose weights
models/face/                active AdaFace checkpoints
models/archive/             retired local weights kept for comparison/reference
data/models/                generated/runtime artifacts (for example passage ONNX)
data/scenes/                local LiDAR/scene assets, excluded from deploy
data/evaluation/            local video/image fixtures, excluded from deploy
data/runtime/               mutable enrollment and runtime state
output/                     generated reports; old runs live in output/archive/
tmp/                        disposable pytest base directory
configs/                    tracked schemas and deployment templates
config.json                 portable production config
camera.md                   camera profiles and exposure ledger
docs/development.md         local workflow and code ownership
```

Keep new artifacts in the drawer that owns them. A benchmarked but retired
weight belongs in `models/archive/`; an old application belongs in
the owning domain's archive; a generated report belongs in `output/`. Do not put
local captures, model weights, or scratch experiments at the repository root.
`tmp/` is disposable test state and should never be treated as a result; old
one-off tools belong in `tools/archive/`.

## Quick checks

```powershell
.\dev.ps1 test
.\dev.ps1 web-build
.\dev.ps1 jetson deploy
.\dev.ps1 jetson desktop status
```

The Python suite is intentionally small and should complete in well under 30
seconds. Hardware capture, acceleration, recovery, and soak validation remain
separate because fake cameras cannot prove UVC, GStreamer, CUDA, power, or
thermal behavior.
