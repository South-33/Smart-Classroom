# Repo overhaul plan

Updated 2026-10-12. This is the only plan. The first plan at `2905631b`
is the scope reference. Repository cleanup and the follow-up hygiene pass are complete; later optimization
removed more repeated work across capture, inference, tracking, recording and
streaming. Owner documents and receipts hold the measured decisions.

The review through `4e6c703d` is complete. It fixed model-install rollback loss
after an early rename failure, incomplete service restoration after partial
masking, shared-tensor pose item undercounting and silently incomplete source
traversal. Unused camera hooks and rejected benchmark adapters were removed.
Production settings, pixels, inference and queue policy are unchanged.

Full local verification passed. Deployment matched 585/585 files. The short
`review-check-20261011` exercised shared pose batches, clients and restoration;
29 collected files passed hash verification. Its five-second phases did not
complete enrollment or establish capacity: coverage remains explicitly false.
After restoration, all five services were active with zero restarts and both
cameras processed 30 FPS in the light live workload.

Production uses the native motion-only TrackTrack core, shared detector/pose
input, admission-driven face pixels and a separate Passage process on Jetson.
Direct Camera A JPEG-to-BGR decode and one-chunk preview delivery are retained.
Qualified Camera B now stays in native YUYV through capture and materializes only
exact detector/exposure/recognition views plus requested recording color. Physical
pixel checks and loaded repeats are recorded in
`jetson/receipts/outside-native-yuyv-20261012.json`.
The integrated committed appliance was then fully deployed and repeated at about
30.0/29.8/27.2/18.5 FPS per camera for quiet/normal/busy/overload while keeping
recording shortfalls, frame losses and overload enrollment incompletion visible.
See `jetson/receipts/whole-appliance-optimization-20261012.json`; do not treat its
comparison with older harness runs as a matched causal FPS attribution.
Fixed-size native preparation, native batched face geometry, native exposure
metering and aggressive GPU overlap trials are rejected. Do not restore their
hooks or tests. Git owns rejected code; recordings and labels remain durable.

Current device selection is GPU 816 / CPU 1728 / memory 3199 MHz, with OC3
fallback and bounded recovery. Recent short busy/overload runs reached roughly
25–26 / 18–19 FPS per camera. Those runs still show source-frame misses and
scheduler replacements. **30 FPS is a goal, not a deployment or cleanup gate.**
Do not hide loss, skip required work, reduce quality or claim that light-scene
30 FPS proves dense-load capacity. The current clock and appliance receipts
own exact workloads, run names and qualification limits.

Compute benchmarking measures controlled demand and completed work. Video
replay measures actual results on fixed real recordings. Neither substitutes
for the other. Named-identity accuracy, Passage model development and broader
field coverage remain separate work; they are not repo-cleanup gates.

## Scope of this pass

1. Check changed code/config and existing behavior tests for regressions. Identity
   checks cover fair queues, locked names and tracker retirement. Camera checks
   cover capture, exposure policy and recovery; useful room lighting is not a
   cleanup requirement. Simplify a real redundant path rather than adding gates.
2. Review benchmark faithfulness last. Compare actual workload, enabled stages,
   recognition demand and measurement cost with live operation. Lower controlled
   benchmark FPS alone does not prove a production regression. Fix demonstrated
   runner defects; do not reduce required work or invent corrected FPS.
3. Verify the integrated changes, push a clean checkpoint, check deployed bytes
   and restore intended services. Close this pass without starting model training
   or an open-ended optimization campaign.

The checks above are complete. Reopen cleanup for a demonstrated fault or a
useful simplification, not to repeat settled reviews. A general cleanup
continuation must not restart Passage model tuning or field collection.
Later benchmark work should isolate workload and harness costs before treating
lower controlled FPS as a live regression; the total harness cost is not proved.
Completed decisions live with their owners. Do not restart rejected marginal
trials without new evidence. Only the canonical worktree remains; do not recreate
retired experiment trees.

## Worker needs; simple provision

| Worker needs | Existing owner provides |
| --- | --- |
| Know what to change | One owner document, production config, nearby behavior tests |
| Run, inspect and deploy | `dev.ps1 help`, owner help, `jetson health`, `alignment`, `deploy` |
| Try something new | Smallest owner's `experiment/<question>/`; call production code |
| Measure cost | Compute benchmark, time series, queues and completed work |
| Check real results | Video replay, recording timing, Passage review and truth labels |
| Recover and retain evidence | Existing service recovery, recording index and owner output |

Do not add another CLI framework, inference loop, config route or handbook.
After an experiment, integrate accepted code, retain useful evidence with the
owner, and remove the trial. Git holds rejected code. Recordings, labels,
observations, source models and recovery backups are durable data.

## Coverage of the first plan

| Area | Current shape and decision |
| --- | --- |
| Folders and names | Owner code, tests, evidence and output stay together. Jetson has benchmark, deploy, hardware, test and receipts. Do not add empty experiment or archive folders. |
| Commands | `dev.ps1` dispatches to existing owners. Capture, review, replay and device operations have different jobs. Keep them; do not merge their implementation just to reduce the command count. |
| Config and deployment | One production selection; builders read it. Remove controls with only one supported value. Selective deploy checks sent bytes and service isolation, without requiring optional research state. |
| Recording and attendance | One policy reader, shared timing reader and campus day for playback/review, durable corrections, and owner queries behind thin HTTP routes. Read-only APIs already supply agent inspection; another ledger or CLI is unnecessary. |
| Experiments and docs | Trials belong to the smallest changed owner. Integrate accepted code; keep useful evidence and lessons; delete rejected machinery. Owner docs describe current stages and alternatives. |
| Dependencies and languages | Keep Python with native inference/image libraries, TypeScript UI/backend and the small native launcher. The laptop and NVIDIA runtime have different dependency constraints. A new language needs measured benefit. |
| Tests and gates | Keep behavior, pixel/geometry, buffer ownership, data and recovery checks. Repeated presence, identity-role, review-cache, recorder and preview-policy checks are combined around public behavior; private layout/performance call-count gates are removed. Source-byte review binding still fails closed. The rejected Passage GRU trial code/tests are gone; current TCN coverage and track-sequence input/history checks remain. Accuracy campaigns and electrical/environment diagnostics are not routine deployment requirements. |
| Benchmark tools | Compute and video purposes are separate and reuse production. Automatic setting sweeps from the first plan are still later work; individual runs and comparison already work. |

## Two benchmark purposes

| Name | What it answers | Implementation and limits |
| --- | --- | --- |
| **Compute benchmark** | What limits complete device throughput? | Existing runner calls `ProductionEngine.run()`. Real models run; controlled rows set downstream demand before production filtering. Scenario counts control people, eligible faces, unknown tracks, enrollment and viewers. It does not measure accuracy. |
| **Video benchmark** | What results does production produce on fixed real frames? | Reuse existing production replay and Passage review. Preserve pixels, inclusive frame indexes, source timestamps and hashes. Publish quality scores only where truth labels support them. Replay excludes live capture queues; it is not full-device capacity. |

Compute coverage, loaded capacity and real-result accuracy are separate claims.
Keep physical camera FPS separate from processed FPS. Recognition counts show
executed work, not correct names. Do not add overlapping stage times together.

Keep the compute scenario unchanged: 20-second warmup, seven 30-second phases,
up to 30 people / 20 faces per camera and three viewers. Capture, prep, real
models, recording, enrollment and local viewers run. Cloud delivery, classroom
actuation and physical exposure-command I/O are excluded. Sampled tracing is
standard capacity measurement; detailed tracing is diagnostic. Tracing and
synthetic encoding still cost compute. Never invent corrected FPS by subtraction.
Compare matching inputs, clocks and methods. Pause the pilot for exclusive runs
and restore its prior service state. Collect closed runs with SHA-256 verification
before releasing duplicate synthetic media. Preserve real footage.

## Decisions to preserve

- Clocks: **GPU 816 / CPU 1728 / memory 3199 MHz**. Online Super firmware
  recovery succeeded on L4T 36.5.2. Keep verified recovery backups, OC3 fallback
  and gradual recovery. Do not raise electrical limits.
- Each processed pair runs detection, TrackTrack and same-frame pose. Face
  harvesting is not capped for throughput; deferred PAD/AdaFace service remains
  fair across streams. Confirmed names are reverified from fresh source evidence
  every six seconds and revoked on a strong contradictory identity.
- Accept optimizations only for a useful measured improvement. Do not skip
  required frames or stages, or add gates for marginal speed. Retain decisions
  and reusable comparisons with the owner; remove rejected trial code.
- Fair face admission, deferred model batching and exact native TrackTrack are
  accepted. Historical and current rates use different workloads, clock profiles
  and reporting methods. Compare matched runs from the appliance receipts;
  do not treat an old rolling-rate report as the current counter-FPS baseline.
- Preview: 640x360, 30 FPS, JPEG 72. Recording: 2 FPS background, 15 FPS events,
  5 FPS degraded. Enrollment retry: 2 seconds. Keep the 24 GiB free-space floor
  and 3 GiB working allowance.
- Dashboard timing separates camera processing, later face/enrollment work,
  camera resize/pad and model tensor setup/upload. All-thread capture CPU includes
  the calling thread. Camera-read wall time includes sensor wait. Recording
  targets and preview encoding are not measured network delivery.
- Pose timing counts executed model calls, not idle updates or detector decoding.
  Health shows recent call count and Idle. Brief detections or enrollment can
  trigger real calls between displayed previews; variation alone is not a bug.
- Camera pairs retain source timestamps, dispatch IDs and measured skew. Shared
  dispatch is not simultaneous exposure. Live previews arrive independently;
  playback and review use recorded alignment. Transfers do not rewrite source
  time. The browser preserves integer timestamps; device source age excludes
  subsequent network/browser delay.
- Real footage is evaluation-only, never Passage training input. Review labels
  describe visible source frames; model predictions are not truth labels.
- Dashboard redesign and expanded classroom policy remain separate. Do not
  actuate room lights during this pass without user permission.

## Later work; not repo-cleanup gates

The October 11 [polling check](jetson/receipts/polling-cost-20261011.json) retained
one binary process-counter read and simpler recording/preview file polling.
Full status-sampler CPU fell about 33%; no repeatable production FPS gain is
claimed. Matching full runs reached about 29.7 / 24.4 / 15.4–15.7 FPS per camera
in normal / busy / overload, with source loss and event recording below 15 FPS.
These full runs do not replace the earlier short-run rates as a matched baseline.
Continue from this evidence; inspect the largest loaded costs before adding code.
Do not subtract sampler costs from FPS. Orin Nano has no NVENC encoder;
an OS update cannot remove software encoding.
Terminal setup now stops old power-indicator application groups as well as
hiding autostart. Removing 34 groups freed about 897 MiB and left clocks,
OC3 protection and all five services intact. The full unchanged
`appliance-clean-session-20261011` run reached 29.84 / 25.19 / 15.88 FPS per
camera in normal / busy / overload. Source losses remain visible; this is the
current clean-session reference, not a proved repeatable FPS improvement.
Do not attribute its results to sampler code alone.
Temperature polling now skips seven unused readings while preserving fresh
CPU/GPU temperatures and OC3 counters; isolated CPU fell 1.55 to 1.03 ms per
call. AdaFace also omits a redundant wait after its blocking output copies,
with exact batch-1/2/4 outputs and about 0.01 ms isolated savings. These small
simplifications add no scheduling or quality change and prove no loaded FPS gain.
AdaFace input construction now also removes the much larger redundant CPU copy:
aligned BGR crops are written once into the final checkpoint-order BCHW batch
instead of stacking BGR and then copying it again through advanced channel
indexing. TensorRT inputs, embeddings and norms were exact at batches 1/2/4.
Matched loaded screens reduced face-ID thread CPU by about 20% in busy/overload;
recognition completions were maintained or improved. Busy throughput was flat
on the repeat, so this is accepted work removal rather than an FPS claim.
The shared memory sampler now obtains PyTorch CUDA allocator statistics once
instead of rebuilding the same mapping through four convenience helpers. An
isolated Jetson check fell from about 0.92 to 0.18 ms thread CPU per memory
sample with the same four current/peak counters. The matched sampler cleanup
then reduced benchmark sampler thread CPU from 2.14 to 1.38/1.40 ms per 100 ms
sample and repeated 26.48/26.26 busy FPS per camera versus 25.53 control.
Overload moved in the same direction but was variable, so do not generalize
that into a large overload gain. Completed short diagnostics also return shell success even when
their saved coverage result is false, so operational failure is no longer
confused with expected screening incompleteness.
The short GPU diagnostic now separates detector CUDA intervals from wall time;
overload showed about 13.1 ms outside the measured GPU intervals per sampled
call. The follow-up harness now also samples detector completion wait, caller
CPU/off-CPU time, internal host intervals, context switches and Linux run-queue
delay only when extra GPU timing is requested. The boundary-corrected overload
samples showed about 17.9 ms off-CPU but only about 1.7 ms runnable delay. The
required CUDA completion wait was about 6.0 ms off-CPU; preprocessing was about
6.0 ms off-CPU with about 0.8 ms run-queue delay. A temporary substep trace spread
that preprocess wait across frame uploads, channel reorder and normalization.
The remaining host gap is therefore mostly blocking around the detector input
and native CUDA path, not detector-thread CPU or runnable scheduler starvation.
The measurements do not fully separate driver/library blocking from host-lock
or GIL reacquisition, so do not claim a narrower cause without new evidence.
Scheduler-detail markers add about 0.37 ms to a sampled detector call before
existing CUDA-event overhead, so this remains diagnostic and is never corrected
out of FPS. A later direct Jetson A/B supplied the missing evidence for pinned
transfer ownership: one detector-owned reusable B2 host buffer preserved the
exact model input, cut isolated completed conversion from 2.12 to 1.45 ms, and
repeatedly reduced overload detector wall time by about 6-7% and detector thread
CPU by about 11%. The two standard loaded candidate runs improved overload FPS
from 16.27 to 16.66 and 16.58 per camera without changing loss accounting,
quality, thresholds, queue semantics or clocks. A matched
two-worker OpenCV screen then failed to improve busy/overload rates (25.76/16.53
to 25.53/16.17 FPS per camera); the original engine was restored. The 27 exact
pixel cases passed, but there was no reason to keep the setting. GPU timing
requests are now part of saved measurement metadata and comparison scope.
Future GPU scheduling work must reduce the remaining measured blocking without
weakening ordering, queue limits or output semantics. Do not remove the stream
dependency/completion waits: current consumers require completed detector input
and output. Keep heavier profiling explicitly diagnostic.

- Passage accuracy and truth review belong to model development. Its owner holds
  the misses, false events and rejected count-cap trial. Check visual truth before
  changing a model: the Oct 9 follow-up found an incorrect same-person track link
  in one saved exit label. Its event timing still needs a complete review.
- Quantitative named-identity accuracy requires human-confirmed names and belongs
  to a separate model-validation study if requested. The current scope treats the
  selected face model as a component; deterministic crop/preprocess/embedding/
  matching/locking behavior remains covered by implementation tests. Never infer
  a correct name from appearance or a model output.
- Camera exposure calibration is complete. Camera A keeps the useful occupied
  room bright for detector/pose/tracking and uses one archive-calibrated close-
  face anti-washout ceiling. Camera B meters only clear background and freezes
  around people. Remaining inside useful-light shortage is a physical room/
  camera limit, not a reason to add more exposure gates or lower health targets.
- The loaded capacity goal remains **30 processed FPS per camera** under the unchanged
  declared demand. Review benchmark/live differences first; deeper performance
  work comes after this pass. Preserve required stages, pixels and track semantics.
- When repeated setting trials justify automation, add a thin serial sweep over
  the existing compute runner and comparison. Keep trial settings under owner
  output, preserve production selection, and restore services after failure.
  Do not add another pipeline, profile registry or model-promotion gate.

The curated selection has five windows, 710 pairs and about 56 seconds. Videos
remain under `pipeline/production/recording/data`; the manifest is at
`jetson/benchmark/data/real-recordings-20261008.json`. Pixels are 960x540 at
2 or 15 FPS, not original 30 FPS evidence. Existing review truth covers crossings
in three source sessions; the other windows and named identities remain unscored.

## Finish each checkpoint

Read `AGENTS.md` and changed owners first. Keep the primary checkout on `main`;
preserve unrelated changes. Verify deployed bytes. Use relevant behavior checks
while developing and full verification at integration. Keep tests for actual
failures, exact pixels/geometry, buffer ownership, durable data and recovery.
Remove duplicate default checks and tests that merely restate implementation.

After a pass, leave only genuine later tasks here. Keep the plan while
agreed work remains. Keep docs short and current: each pipeline stage states
what runs, why, measured cost and useful rejected alternatives.
