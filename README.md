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
  reader-pinned five-slot shared-memory buffer. The engine borrows the latest
  slot through a reference-counted lease instead of copying every frame in the
  parent; the preview path copies only its own rate-limited frames.
- The parent keeps at most one unconsumed frame per camera.
- While both cameras are healthy, inference starts only with a two-frame batch.
  Startup waits for both first frames. A single-camera batch is allowed only
  after the other capture process is explicitly down.
- Pair dispatch is paced to 98% of the slower configured camera rate. Camera
  notifications replace pending frames; they do not wake inference early or
  create a queue. With 30 and 29.9 FPS cameras, the target is about 29.3 paired
  batches/s, subject to actual inference capacity.
- YOLO/ByteTrack, shared SCRFD, face quality, AdaFace, matching, and enrollment
  all use one persistent GPU execution owner.
- The active CVLFace AdaFace IR101 checkpoint declares RGB input. Frames remain
  BGR through capture, SCRFD, and quality code, then are reordered once at the
  AdaFace boundary; the versioned `-rgb-v1` matcher namespace prevents older
  BGR enrollment vectors from being reused accidentally.
- YOLO filters NMS and tracking to the only production class, `person`; removed
  entry experiments no longer spend CPU post-processing irrelevant classes.
- Kiosk and operator processes read downscaled raw frames and atomic JSON
  status. They do not import PyTorch, ONNX Runtime, Ultralytics, or camera code.

The camera writer never waits for inference or preview. If all ring slots are
temporarily protected, it drops that unpublished write, reports
`ring_no_free_slots`, and keeps the capture process alive. An unconsumed leased
packet is released when its camera is explicitly marked down, so startup or
recovery cannot pin a camera behind an obsolete pair.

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
  -> AdaFace IR101 batch (maximum four faces per Jetson forward)
  -> immutable enrollment snapshot match
  -> raw shared-memory preview + structured health snapshot
```

Recognition uses accept, hold, and unknown states. It requires repeated strong
evidence and a distinct-label margin before locking an identity. A registry
mutation atomically saves the new store and swaps the immutable matcher
generation, so adding, renaming, or deleting an identity cannot shift an index
under a live match.

Browser enrollment lives in `web/`. Convex/R2 network work runs outside model
locks. The browser uploads and hashes at most three JPEGs concurrently. The
Jetson atomically claims one pending session, verifies and downloads at most
three R2 objects concurrently, then uses the already-loaded SCRFD/AdaFace stack
between live batches. SCRFD remains one bounded request per frame; accepted
AdaFace crops use warmed batches of at most four without adding another GPU
owner or concurrent CUDA work. The worker checks uploads every two seconds,
runs idle identity convergence every 30 seconds, and defers only under critical
memory pressure.

Enrollment images are the long-lived source of truth for future face-model
changes. The browser records each JPEG's SHA-256 and byte length; the Convex
worker reads the R2 objects back and marks a session `verified` before the
engine can complete enrollment. Embeddings are derived stores: every backend
namespace carries its checkpoint/preprocessing manifest, and samples retain
source-session/object provenance without copying pixels into logs or the
registry. R2 retains every uploaded JPEG under its enrollment session. A full
enrollment replaces that label's previous vector snapshot atomically after
verification; it never mixes legacy vectors into the new seven accepted
samples plus one explicitly derived template centroid.

The display clients additionally keep one small derived frontal thumbnail per
enrolled label under the ignored runtime directory for the LCD roster; it is
presentation-only and never replaces the retained R2 source images.

Do not delete the current legacy matcher merely because the RGB-v1 namespace
exists. A model swap must build a new namespace from verified source media,
cold-load and smoke-test it, switch the active backend, exercise rollback, and
only then wait through the declared rollback-retention period before making a
retired store eligible for guarded cleanup. The cleanup gate records the
replacement identity hashes, source-manifest hashes, switch, cold-start smoke,
rollback, and retention evidence; inactive status alone is not enough. Missing
or corrupt R2 media blocks both migration and destructive cleanup; it is
reported as an integrity failure and requires recovery or re-enrollment.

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

## Pose-aware passage and kiosk attendance

The production engine now runs the conservative camera-plane handoff detector
when `passage.enabled` is true. Camera-plane geometry is mandatory: neither
pose direction nor a LiDAR bird's-eye floor plan can by itself distinguish a
door crossing from a hallway pass-by. The physical kiosk renders the resulting
occupancy roster below its two previews; the roster also accepts a known-person
inside-camera presence when a cross-camera handoff was missed.

The operator's **LCD preview** button opens a read-only portrait mirror of the
physical 600x1024 kiosk. It reuses the operator's existing shared-memory frames
and status snapshot, so opening or closing the mirror does not start cameras,
models, or another renderer on the engine.

The first raw paired replay, `doorway_session4_20260730_180318`, contains four
crossings plus in-room disappearances, hallway pass-bys, circling, a backward
exit, and a spinning/sideways entry. The prior synthetic Conv1D classifier
confirmed **0/4** events. A conservative candidate using a large local track
ending in the calibrated door-side zone followed by a large track beginning on
the opposite camera confirmed **4/4 with zero false events**. That result was
fitted and measured on one person in one take, so it is a feasibility result,
not a reliability estimate or permission to update occupancy.

`HandoffTransitionDetector` implements the causal endpoint evidence and
`PassageReconciler` performs timestamped cross-camera confirmation. Pose remains
supporting evidence for later event semantics; inferred YOLO eye keypoints are
not used as a crossing gate. The current live policy is intentionally
conservative and was measured at **4/4 labelled crossings with zero false
events** on one real take. Treat that as a working kiosk attendance heuristic,
not a site-wide accuracy guarantee: held-out sessions should still cover
multiple people, tailgating, simultaneous opposite directions, bags, occlusion,
day/night lighting, and camera restarts. The reproducible collection and replay
workflow lives in `docs/development.md`.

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
Jetson Linux r36.4.7. That accepted soak warmed the persistent AdaFace CUDA
owner for batch sizes one and two before capture and enrollment start. The
current revision additionally warms batch four; both revisions keep the
permanent CUDA owner and startup warm-up so the first live face cannot trigger
a late workspace allocation.

### 2026-08-02 performance audit evidence

The pre-change deployed 640-pixel pose engine was replayed on the hash-verified
real doorway pair `doorway_session4_20260730_180318` (1,125/1,141 frames). The
model-free handoff detector confirmed **4/4 labelled crossings with zero false
events** and ran at 23.35 paired replay cycles/s. A full production-order replay
of the same pair (including SCRFD, quality gates, and shared AdaFace) ran at
32.04 paired cycles/s because the take contains long empty intervals. A
face-bearing stress replay remains the capacity test: repeated interleaved
trials measured 20.35/20.48 paired cycles/s with `schedutil` and
20.59/20.74 with the active lease's CPU `performance` governors. The latter is
only about a 1% gain, so it is treated as a latency refinement rather than a
face-throughput solution; asynchronous recognition is not enabled without an
identity/queue quality harness.

A second-pass detector-size ablation then compared 640, 608, and 576 runtime
pixels on the same labelled take and on the face-bearing clips. The validated
608 setting preserved the 4/4 handoff result, zero false events, and the same
track-ID counts as 640, while reducing the full production replay median cycle
from 26.30 ms to 24.99 ms (about 5%). The 576 setting was faster, but changed a
track-ID count and face-candidate opportunities, so it was rejected. SCRFD is
already at the deployed 320x320 setting; 416/512 were slower without better
yield. The SCRFD model's input is fixed batch-1, so cross-camera SCRFD batching
would require a separately built and validated detector engine. Existing YOLO
batch-2 and cross-camera AdaFace batching remain enabled; the Jetson AdaFace
chunk cap is now four. This tuning targets the
Jetson's fixed 1920x1080 landscape camera inputs; portrait liveness footage
remains an acceptance workload and was not used to claim a universal speedup.

The deployed 608 configuration also completed a warm 120-second live-stack soak
with all health gates passing: both camera readers held 27 FPS (54 combined),
detector p50 stayed at 23.1 ms, there were no reader restarts or runtime
failures, stable engine RSS growth was 0 MiB, peak temperature was 57.9 C, and
OC3 stayed unchanged. A preceding 10-minute run had one startup IPC sample
before the stack settled; the follow-up warm run is the accepted stability
result.

The final 2026-08-02 resource-flow pass then moved status publication to a
coalescing background publisher and cached the expensive rolling metric
snapshots between refreshes. On the exact deployed version, a 120-second soak
held **57 combined FPS median** (28.5 per camera), **100% paired batches**, zero
ring exhaustion, zero reader restarts, -0.746 MiB stable engine RSS growth, a
23.408 ms initial/final detector p50, 58.2 C peak temperature, and OC3 2 to 2.
The parent-copy metric stayed at 0.0 ms for both cameras; status publication
fell to roughly 9-13 ms median and no longer runs on the inference thread.
The kiosk and operator clients also reuse unchanged attendance pixels and avoid
an extra preview serialization allocation, with no preview stalls during the
same soak.

The scheduler margin was then measured at 1.00 and 0.98 on warm 120-second
quiet-scene runs. The 0.98 setting delivered 58 combined median batches/s
(29 per camera), 100% paired batches, zero ring exhaustion or reader restarts,
stable RSS, temperatures below 60 C, and unchanged OC3. The 1.00 diagnostic
ceiling reached 59 combined median batches/s but removes useful delivery-jitter
margin, so 0.98 is the production setting; this does not claim extra capacity
for a face-heavy scene.

The face-heavy replay used the available front and low-light clips for 570
timed pairs after warm-up. It exercised both active stream slots but is not a
multi-person ground-truth take. The limiting stages were the batched
YOLO/ByteTrack call (about 48 ms mean), recognition preparation (about 21 ms),
and occasional AdaFace forwards (about 81 ms p95). A controlled attempt to
overlap the two SCRFD calls was not repeatable across 600-pair runs, so it was
removed rather than adding an unverified queue or concurrency path. AdaFace now
reuses its warmed batch-1 through batch-4 CUDA input buffers; a direct comparison
produced bit-identical embeddings and norms.

A follow-up multi-face resource probe measured AdaFace at 57.49 ms per face for
batch 1, 28.56 ms for batch 2, and 15.61 ms for batch 4 on four distinct
replay detections. Batch-4 output had zero measured absolute difference from
the batch-1 references and cosine 1.0, while reserved CUDA memory increased
from 314 to 338 MiB in a fresh process. Batch 8 raised total call latency to
about 102.6 ms and reserved 372 MiB, so it was rejected. The default Jetson
cap is now four; `SMARTCAMPUS_ADAFACE_MAX_BATCH_SIZE=2` remains an explicit
rollback/probe override.

The pose-keypoint face-crop experiment remains outside the production default.
Ungated three-point crops were about 23% faster but changed quality decisions
on low-light/profile material. Camera-profile calibration plus confidence,
frontal, and calibration-disagreement gates produced exact SCRFD quality
decision parity on 261 overlapping samples and raised the gated hybrid replay
to about 11.38 paired cycles/s versus 10.42 for SCRFD-only. An unseen raw
clip set still dropped pose-vs-SCRFD embedding cosine to a 0.941 median, and
SCRFD is the calibration proxy rather than human landmark ground truth. The
production-capable hybrid is implemented behind `recognition.face_path_mode`,
but the deployed value remains `scrfd` until a labeled multi-session
identity/liveness evaluation and Jetson qualification pass. The flag is not an
identity-score retry: fallback is limited to pose geometry or face-quality
failure.

The follow-up 2026-08-02 Jetson identity A/B used the enrolled `Phanith`
WebFace12M store, the calibrated pose path (`0.22` frontal nose gate and
`0.30` calibration-disagreement gate), and the same YOLO/ByteTrack/AdaFace
owner for both variants. On the session-4 outside-camera entry windows, the
registry accepted Phanith on both entry events for both paths with the same
accepted-frame coverage. Across the other usable doorway takes, pose-only
produced registry acceptance on the same or more outside-camera fragments;
session 3 had no usable person tracks and is excluded from quality scoring.
Across all twelve supplemental liveness videos, both paths registry-accepted
Phanith on every clip where either path succeeded (10/10
positive clips); pose retained 2,389 versus SCRFD's 2,521 accepted-frame
snapshots (94.8%) while its median paired throughput was about 7.0% higher.
No other enrolled label was accepted in these probes. The result supports a
pose-first doorway path rather than paying SCRFD for every person, but the
SCRFD fallback remains useful for a narrow, plausible-frontal recovery case:
the probe still used SCRFD-derived calibration, one enrolled identity, and no
independent impostor/liveness ground truth. These results were run against the
currently deployed WebFace12M registry; repeat the A/B after the RGB `-rgb-v1`
enrollment rebuild before changing the production default.

The detector-only follow-up on 2026-08-02 removed ByteTrack and temporal memory:
each native frame got one YOLO pose result, and every YOLO person fed both the
production SCRFD path and the calibrated pose crop into separate AdaFace
batches. Across the twelve liveness videos, SCRFD produced 3,212 high-quality
Phanith registry matches versus 2,583 for pose; on paired observations SCRFD
had 652 high-quality matches where pose did not, while pose had 23 where SCRFD
did not. Among quality-passing candidates, pose's registry-acceptance yield was
84.6% versus SCRFD's 82.5%, but that is a selected-population diagnostic, not
intrinsic crop-quality or accuracy evidence; keypoint/gate failures reduced
candidate availability. On the raw doorway
camera files, pose produced 854 high-quality registry matches versus SCRFD's
835, with 190 pose-only versus 171 SCRFD-only high-quality matches. The
registry contains only Phanith, so these are enrolled-match coverage—not
independent identity or liveness accuracy. The evidence supports pose-first
processing as a policy to investigate, with targeted SCRFD recovery when pose
cannot produce a valid crop; the actual fallback has not yet been benchmarked.
It does not justify deleting SCRFD or claiming that its cost can be avoided for
every person in production.

The same pass benchmarked a fixed-shape host/device YOLO buffer path. It
preserved detections exactly on the real doorway frames but was slower
end-to-end on this Jetson, so it was deliberately not shipped. The current
608/640 quality and model settings were not changed in that experiment.

The real doorway pair has no capture-timestamp `sync.json`; the replay records
that limitation and uses duration-normalized frame alignment. New recordings
must use `tools/record_dual_camera.py`, which writes the timestamp mapping.

A face-bearing diagnostic run held the deployed recognition path for 2.15 hours
without a crash, restart, thermal limit, swap increase, or OC3 increment. The
first harness retained every timing sample, so its roughly 57.5 MiB RSS rise
was benchmark bookkeeping rather than production state; the harness now uses
bounded deterministic reservoirs (`--max-retained-samples`, default 20,000) for
long runs. The run was interrupted by the local command timeout before its
final JSON write, so it is diagnostic evidence, not a replacement for the
completed physical soak above.

The active replay harness refuses to start while `smartcampus-engine.service`
is active. Stop the production engine first; otherwise a second TensorRT,
SCRFD, and AdaFace owner can exhaust Jetson unified memory and produce a
misleading benchmark failure. Replay and live inference share the production
batch executor in `src/smartcampus/edge/batch_processing.py`; reports include
its execution contract and source hashes, so a benchmark cannot silently
become a separate pipeline. Live status and profile traces additionally record
the adapter, A/B stream order, config/code digests, lifecycle policy, and a
pixel-free input manifest with frame shapes, source indices, timestamps, and an
input digest. A missing or mismatched contract is a harness failure, not a
performance result.
The replay also acquires the same reversible Jetson performance lease as the
service and holds its activity boost by default; `--no-performance-lease` is an
explicit DVFS experiment. SCRFD is warmed once during AdaFace initialization so
its TensorRT workspace is allocated before the first person arrives.

For the next optimization pass, use `tools/profile_pipeline_workloads.py` with
`tools/profile_workloads.example.json`. It runs fixed easy and hard pairs in
fresh benchmark processes, uses native-rate replay when `--sample-fps 0` is
selected, and safely restores the engine service. Each run produces a summary,
bounded per-pair JSONL trace, resource samples, and bounded failure/journal
evidence; the comparison report groups throughput, tails, memory, thermals,
and failures by workload and face path. This is still offline replay evidence:
camera-reader, preview, exposure, passage, and UI behavior require the live
soak. Do not use a fixed FPS target as the only decision rule—small gains in
memory pressure, tail latency, determinism, diagnostics, or maintainability
are worthwhile when quality and stability do not meaningfully regress and the
total benefit outweighs added complexity. The profiler defaults to
`--face-paths production`, which derives the active SCRFD or hybrid path from
the production config; explicit pose variants are marked experiments rather
than being confused with deployed behavior.

The final live-stack check restarted only the engine and observed its lease for
125 seconds: all four services stayed active with zero restarts, both cameras
held about 30 FPS with no repeated frames or reader restarts, the engine stayed
within normal memory pressure with zero process swap, and the lease remained at
performance CPU governors, 816 MHz GPU, and 3199 MHz EMC. A separate five-minute
post-restart camera window had no UVC/kernel warnings.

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
