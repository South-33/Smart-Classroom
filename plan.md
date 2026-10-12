# Repo overhaul plan

Updated 2026-10-12. This is the only plan. The first plan at `2905631b` is the
scope reference. Owner documents describe current behavior and measured
decisions; this file holds remaining work and the rules for continuing it.

## Current state

Repository cleanup is complete. Reopen it for a concrete fault or useful
simplification, rather than repeating settled reviews. Continue measured
whole-device improvements; do not treat the system as fully optimized.

The [October 12 appliance repeat](jetson/receipts/whole-appliance-optimization-20261012.json)
reached about 30.02 / 29.83 / 27.16 / 18.49 processed FPS per camera in
quiet / normal / busy / overload in four 15-second phases. Busy and overload recording reached about
13.47 / 12.6 FPS against their 15 FPS target. Overload enrollment did not finish.
Source misses and scheduler replacements remain visible. These are limits,
not reasons to skip work or lower quality.

**30 FPS is a goal, not a deployment or cleanup gate.** Light live 30 FPS does
not establish dense-load capacity. The receipt names the exact deployed source,
two short repeats and causal comparisons. They omit the default enrollment-only,
enrollment and recovery phases. Older runs can use different clocks,
inputs and measurement methods; do not attribute their difference to one change.

Current selection is GPU 816 / CPU 1728 / memory 3199 MHz, with OC3 fallback
and bounded recovery. Keep the protection and verified recovery backups.
Do not raise electrical limits.

## Next work, in order

1. Review the harness against the task. Make saved results useful for deciding
   what to change: stage CPU and wall time, native/driver waits, process load,
   queues, frame loss, enrollment progress, recording and viewer delivery.
   Extend an existing measurement only when the missing information matters.
   Keep expensive diagnostics optional and state their overhead and limits.
2. Choose a concrete bottleneck from current matched evidence. Remaining leads
   are detector/pose input and native waits, Camera A MJPEG decode and event
   recording. Native TrackTrack has removed the older Python tracker bottleneck.
   Diagnose actual blocking before adding streams, workers or queues.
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

## Worker needs; simple provision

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
