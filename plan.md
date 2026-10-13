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

## Continue from here

The current optimization pass is closed at the measured complexity/benefit
boundary. No accepted candidate is waiting for integration. This does not prove
that every device workload is optimal, that overload is lossless, or that the
harness has complete attribution.

1. Reopen work for a concrete fault, a new requirement or new evidence. Use the
   existing compute/video runner and Perfetto tools to answer that question.
2. Prefer removing or reusing work. Keep a new implementation only when exact
   behavior checks and matched Jetson evidence earn its maintenance cost.
   Diagnose blocking before adding streams, workers or queues.
3. Keep observer cost, missing data, source/model/settings hashes, clocks and
   completed work beside the result. Saturation losses are results, not a reason
   to reject useful matched comparisons or invent corrected FPS.
4. Verify integrated behavior, commit/push, check deployed bytes, restore services
   and remove trial code. Keep durable recordings, labels and recovery data.

Current behavior and rejected alternatives belong in the owners and receipts:

- [Pipeline](pipeline/pipeline.md) owns native dense geometry, shared inference,
  recognition and recording. [Dense geometry evidence](jetson/receipts/native-pose-geometry-dense-acceptance-20261012.json)
  includes the simpler scalar alternative. Enrollment and small batches remain
  scalar; use the existing exact parity probe when changing either path.
- [Jetson](jetson/jetson.md) owns the qualified minimal display session, service
  controls, recorder/preview costs and [residual CPU audit](jetson/receipts/system-residual-process-audit-20261013.json).
  Prior clock, encoder, hardware decoder and concurrency trials stay retired
  unless materially new evidence changes their tradeoff.
- [Tracing](jetson/jetson.md#whole-device-tracing) provides caller scheduling,
  native stacks, I/O detail and launched CUDA work. Physical-source/output
  lineage, partial symbols/unwinding, existing uninstrumented GPU processes and
  broader application I/O attribution remain incomplete. Extend the collector
  when a concrete diagnosis needs them; expensive detail stays optional.

Short scenarios now warm up in normal by name. Older short lists could warm up
in busy mode and start event recording before normal. Recorder transition reports
prefer the recorded session-start monotonic timestamp; older age-based estimates
are labeled. Engine-facing frame/dispatch IDs link to preview and recorded
selections, not every physical exposure or deferred-job completion.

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
