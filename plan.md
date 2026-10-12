# Repo overhaul plan

Updated 2026-10-13. This is the only plan. The first plan at `2905631b` is the
scope reference. Owner documents describe current behavior and measured
decisions; this file holds remaining work and the rules for continuing it.

## Current state

Repository cleanup is complete. Reopen it for a concrete fault or useful
simplification, rather than repeating settled reviews. Continue measured
whole-device improvements; do not treat the system as fully optimized.

The current seven-phase production reference is
`jetson/benchmark/output/remote-async-final-full-sync-control-20261013`: 20 seconds
of warmup and 30 seconds per phase, with the selected minimal Xorg session,
current service policy and synchronous one-chunk remote stream. Quiet / normal /
busy / overload reached about 29.94 / 29.97 / 28.61 / 21.89 processed FPS per
camera. The run completed its intended workload, restored services and kept OC3
unchanged at 171. Source misses and scheduler replacements remain visible under
saturation. These are limits, not reasons to skip work or lower quality.

**30 FPS is a goal, not a deployment or cleanup gate.** Light live 30 FPS does
not establish dense-load capacity. The earlier
[appliance receipt](jetson/receipts/whole-appliance-optimization-20261012.json)
names the source, two short repeats and causal comparisons. Those short repeats
omit enrollment-only, enrollment and recovery; do not compare them to the full
review as a causal improvement or regression. Older runs can use different clocks,
inputs and measurement methods; do not attribute their difference to one change.

Current selection is GPU 816 / CPU 1728 / memory 3199 MHz, with OC3 fallback
and bounded recovery. The appliance display is the qualified minimal GDM/Xorg/
xcb session with no GNOME Shell/compositor; that change saved roughly 0.5 GiB
and improved the matched loaded run. Keep the protection and verified recovery
backups. Do not raise electrical limits.

## Next work, in order

The GPU-input event trial was removed: isolated caller savings were only about
five microseconds and loaded screens showed no established gain. Focus next on
millisecond-scale work and blocking. Warmup now selects the normal scene by name;
older short lists could warm up in busy mode and start event recording too early.
Reports retain process instances and join existing model-batch frame/dispatch IDs
to preview delivery and recording. These are engine-facing IDs, not every physical
exposure. Check saved source and tracing methods before comparing capacity.

1. Use the harness against a concrete question. CPU scheduling and launched CUDA
   work now share one Perfetto timeline. The core tracing pass is complete;
   the whole diagnostic contract is not. See
   [whole-device tracing](jetson/jetson.md#whole-device-tracing) and its
   [qualification](jetson/receipts/system-tracing-20261012.json).
   Call IDs now link benchmark spans to caller scheduling. Optional native
   detail adds proportional memory, syscall/block/network events and targeted
   CPU/switch-out stacks. Remaining work is physical-source/output lineage,
   deeper symbol/unwind coverage. Recorder application I/O now has an opt-in
   pipe-write/fsync probe; use it only for concrete recorder questions. Use native
   data sources first; extend or repair a collector when required evidence is
   missing. Expensive detail stays optional, with its scope and cost explicit.
   Deep tracing is privileged and changes throughput; never correct its FPS or
   use it as capacity evidence. Benchmark UTC/perf-counter/monotonic anchors
   support later joins; similar field names do not establish a shared clock.
2. Choose a concrete bottleneck from current evidence. Dense pose-face geometry
   batching is now retained: the October 12 matched short control/candidate and
   full seven-phase qualification finally earned the native owner's complexity.
   The fast path calls the same OpenCV geometry in one C++ batch only for 4+
   eligible tracks with the default calibration; tiny, malformed, customized,
   or unavailable-native cases stay on the exact scalar path. Jetson parity was
   exact across the tested B1-B30 cases. Busy/overload short-screen throughput
   improved about 27.01->28.73 / 18.61->22.09 FPS while overload `model_batch`
   caller CPU fell about 18.63->11.93 ms. The full candidate completed all
   176 enrollment requests with OC3 169->169 and services restored. See
   [dense pose geometry acceptance](jetson/receipts/native-pose-geometry-dense-acceptance-20261012.json).
   A full batching-only/scalar alternative reached only 26.78/19.11 FPS in
   busy/overload versus 27.87/21.62 for the native candidate, so the C++ owner
   earns its complexity against the simpler implementation too.
   Camera A JPEG decode remains on the qualified exact-pixel software path.
   Recorder diagnostics now show FFmpeg pipe backpressure rather than `fsync` as
   the main event-mode stall. A two-thread paired-feed trial was rejected after
   both full candidate attempts tripped unchanged OC3 protection while the
   sequential control completed; there is no valid completed-work gain to earn
   the added concurrency. Detector/pose completion, pose profile specialization,
   Passage snapshot IPC and detector-input staging have also been screened.
   The display-session trial was reopened after recorder display isolation and is
   now retained as a minimal GDM/Xorg/xcb session; direct EGLFS/DRM remains
   rejected on the installed Qt/NVIDIA stack. In-process GStreamer recording was
   rejected because it did not preserve selected MPEG-4 Q3 decoded quality.
   Async remote-stream handoff was also rejected: it saved about two points of
   one-core remote CPU but did not improve matched full busy/overload throughput,
   so the simpler synchronous one-chunk stream remains selected. Passage's
   installed directional TorchScript
   step now uses the existing runtime graph's inference optimizer after an exact
   alternating Jetson A/B earned the one-call complexity; see
   [the Passage step receipt](jetson/receipts/passage-step-kernel-optimization-20261012.json).
   Continue ranking always-on service CPU before adding any new concurrency or
   buffers.
3. Test a small reversible candidate on the Jetson. Prefer removing or reusing
   work. Keep a small gain only if it earns its code and maintenance cost.
   Reject changes that merely shift cost or weaken behavior.
4. Verify the integrated result, commit and push, check deployed bytes and
   restore intended services. Keep useful evidence with its owner and remove
   temporary code/output.

The [host-wait diagnostic](jetson/receipts/detector-host-wait-detail-20261012.json)
distinguishes caller CPU, off-CPU time, runnable delay and CUDA completion wait.
It does not fully distinguish driver/library blocking from host locks or GIL
reacquisition. Do not claim a narrower cause without evidence. A two-worker
OpenCV trial failed to improve loaded rates and was removed.

The [pose GPU diagnostic](jetson/receipts/pose-gpu-attribution-20261012.json)
extends the same explicit `--gpu-timing` observer to pose. Loaded pose calls are
mostly required GPU execution/completion rather than CPU scheduling delay. Do
not add pose CPU workers or priority changes from that evidence. Detector and
pose source backbones have different learned weights, so feature sharing would
change model semantics. A narrower B2 TensorRT pose plan was not faster than the
selected B4 plan and was rejected; keep one pose engine that also serves
enrollment.

The retained dense native pose-face batch is deliberately not a general rewrite
of face geometry. B1-B3 stay scalar because the native bridge does not earn its
fixed cost there; non-default calibration and malformed inputs also fall back.
Keep the Jetson parity probe when changing either implementation so exact boxes,
confidence, scores, source landmarks, predicted landmarks and transforms remain
the acceptance contract.

## Worker needs; simple provision

For diagnosis, the worker needs evidence that explains cost, waiting and lost
work. Tool limits do not define the goal. Required data stays required when a
collector fails; repair or replace that collector.

| Useful evidence | Available now / remaining work |
| --- | --- |
| Which process/thread ran, on which core, and when | Native scheduling intervals and process lifetimes |
| Why progress stopped | States, wakers, CUDA flows and targeted CPU/switch-out callchains; unwinding and symbols can be partial |
| What the GPU executed and waited for | Launched CUDA kernels/copies, selected APIs, streams/contexts and flows; existing uninstrumented GPU processes are outside this capture |
| Which work reached each output | Batch frame/dispatch IDs link to preview and recorded outputs; physical capture and deferred-job completion remain separate |
| What memory costs and who uses it | RSS/system counters, optional PSS/shared-page attribution and logical CUDA lifetimes; sampled peaks and physical allocation ownership remain partial |
| What storage and networking cost | Selected syscall timing, native packet/block events and targeted stacks; per-application byte ownership/backpressure still needs a concrete diagnosis |
| What condition the device was in | Clocks, temperature, power, OC events, memory pressure and service changes |
| Whether the evidence is trustworthy | Exact inputs/settings/source, capture scope, lost events, missing fields and observer cost |

The manager provides one command entry, native raw files, indexed offline
queries and a short overview. Zoom by time, process/thread or work ID. Keep
units, clock origin and source beside each measurement. Use recorded links for
cause; overlapping times alone are context. Expensive detail is a requested zoom,
and its absence must remain explicit. Prefer the same standard trace/SQL format
for CPU and GPU when the producer passes device qualification.

| Worker needs | Existing owner provides |
| --- | --- |
| Know what to change | One owner document, production selection, nearby behavior tests |
| Run, inspect and deploy | `dev.ps1 help`, owner help, Jetson health/alignment/deploy |
| Try a change | Smallest owner's `experiment/<question>/`; call production code |
| Diagnose compute | Compute runner, saved phase costs, timeline, queues and completed work |
| Check real results | Production replay, recording timing, Passage review and truth labels |
| Recover and retain evidence | Service recovery, recording index and owner output |

Do not add another CLI framework, inference loop, config route or handbook.
Use repo-local `tmp/` or OS temp for scratch; never use the repository parent.
Integrate accepted trials, retain useful measurements and lessons, then remove
the trial. Git holds rejected code. Recordings, labels, observations, source
models and recovery backups are durable data.

## Coverage of the original overhaul

| Area | Decision to preserve |
| --- | --- |
| Folders | Code, tests, evidence and output stay with their owner. Jetson has benchmark, deploy, hardware, test and receipts. No empty experiment or archive trees. |
| Commands | One `dev.ps1` front door delegates to existing owners. Capture, review, replay and device operations retain their distinct jobs. |
| Config/deployment | One production selection, read by builders and runtime. Remove one-value controls. Selective updates verify sent bytes and service isolation; research qualification is separate. |
| Recording/attendance | One recording policy and shared timing reader, campus-day boundaries, durable corrections and owner queries behind thin HTTP routes. No second ledger or recording database. |
| Docs/experiments | Few current owner docs. Each stage states what runs, why, measured cost and useful alternatives. Git owns retired trials. |
| Dependencies | Python with native inference/image libraries, TypeScript UI/backend and the small native launcher. Another language needs measured benefit. |
| Tests/gates | Keep behavior, exact pixels/geometry, ownership, durable data and recovery checks. Combine duplicate cases; remove implementation-layout and call-count gates. Source-bound evaluation still fails closed. |
| Harness | Compute and video have separate purposes and reuse production. A future setting sweep should be a thin serial loop over the existing runner/comparison, only when repeated trials justify it. |

## Benchmark contract

**Compute:** call `ProductionEngine.run()` with real capture/decode, models,
recording, enrollment, previews and local viewers. Controlled inputs set demand;
model outputs are replaced before production filtering. This tests compute and
completed work, not accuracy. Pause the pilot for exclusive runs and restore
its prior state. Cloud delivery, classroom actuation and physical exposure-command
I/O remain excluded.

Keep the fixed scenario: 20-second warmup, seven 30-second phases, up to
30 people / 20 eligible faces per camera and three viewers. Short runs screen
candidates; full matched runs establish their effect. Preserve scenario, model
and source hashes, settings, clocks and measurement method.

Sampled tracing is standard capacity measurement. Detailed tracing and extra
GPU timing are diagnostic. Synthetic image content, clients, sampling and trace
collection cost compute. Do not invent corrected FPS by subtracting their costs.
Report completed counters, physical capture, prepared and processed FPS
separately. Do not add overlapping stage times or treat aggregate recognition
counts as correct names. Collect closed runs with SHA-256 verification before
releasing duplicate synthetic media.

**Video:** reuse production replay on fixed real frames. Preserve source pixels,
inclusive indexes, timestamps, gaps and hashes. Replay omits live capture queues
and is not full-device capacity. Score results only where truth labels support
them; predictions are not truth.

The frozen selection is `jetson/benchmark/data/real-recordings-20261008.json`:
five windows, 710 pairs, about 56 seconds at 960x540 and 2 or 15 FPS. Original
sessions stay under recording data. It is not original 30 FPS evidence.
Crossing truth covers three source sessions; other windows and names remain
unscored. Broader field collection and model accuracy are separate work.

## Runtime decisions

- Each processed pair runs detection, TrackTrack and same-frame pose. Pose shares
  the prepared detector tensor. Preserve source geometry, pixels and thresholds.
- Face harvesting is not capped to raise FPS. Deferred PAD/AdaFace remains fair
  across streams. Confirmed names use fresh source evidence for a six-second
  recheck; strong contradictory identity revokes the lock. Do not silently
  replace this current policy with an older handoff.
- Camera B uses qualified native YUYV with exact consumer views and a BGR
  fallback. Camera A retains software JPEG decode; rejected hardware decode
  changed model outputs. Native helpers and GPU-concurrency trials that failed
  their measured comparison stay retired.
- Preview is 640x360 at 30 FPS, JPEG 72. Recording is 2 FPS background, 15 FPS
  events and 5 FPS degraded. Enrollment retry is two seconds. Keep the 24 GiB
  free-space floor and 3 GiB working allowance.
- Camera-read wall time includes sensor wait. All-thread capture CPU includes
  caller CPU. Dashboard timing separates camera work, later face/enrollment
  work, resize/pad and tensor setup/upload. Targets are not measured delivery.
- Pairs retain source timestamps, dispatch IDs and measured skew. Shared dispatch
  is not simultaneous exposure. Preview arrival is independent; playback/review
  uses recorded alignment. Transfers preserve source time. Device frame age
  excludes later network/browser delay.
- Real footage is evaluation-only. Passage trains/calibrates on synthetic data.
  Named-identity truth, Passage model tuning, useful-light field checks,
  dashboard redesign and expanded classroom policy are separate work.
  Do not actuate classroom lights during this pass without permission.

## Finish each checkpoint

Read AGENTS.md and changed owners. Stay on main and preserve unrelated work.
Run relevant behavior checks during development and full verification at
integration. Verify exact deployed bytes and intended services. Keep the plan
current and short; completed measurements belong with their owner.
