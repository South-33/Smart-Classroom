# Repo overhaul plan

Updated 2026-10-09. This is the only plan. The repeat review uses the first plan
at `2905631b` as its scope reference. The repeat cleanup review is complete.
It fixed misleading Pose timing and timestamp rounding, removed obsolete Pose
controls and a research-state deployment gate, and shared recording timing and
review rules. Repeated tests were combined and historical recognition evidence
was moved into its owner's output without data loss. Full verification passed;
deployed bytes matched all 550 files and all five services were active.
Passage model accuracy, field coverage and the large performance pass are later
work. Quantitative named-identity accuracy is a separate biometric/model-
validation study, not a current implementation blocker. They must not become
repo-cleanup gates.
**Loaded 30 FPS per camera remains a target, not a condition for closing this
pass.** Do not claim that capacity or real-result accuracy is proved.

Benchmark usefulness checkpoint closed: code, measurement and deployment checks
passed. Reports use completed-frame counter intervals, label sampled timings,
and show phase demand and completed work. Cached synthetic geometry removed
avoidable harness work.
One matched full pair measured normal/busy/overload at 26.60/17.46/9.75 before
and 26.72/17.75/10.25 FPS per camera after. Both completed coverage and restored
services, with no recording drops or OC3 increase. This is a harness improvement,
not a production speed gain; total harness cost and loaded 30 FPS remain unproved.
See `jetson/receipts/benchmark-usefulness-20261009.json`.

The final full source-manifest sync recorded 551 deployed files from `1e75c7b1`.
Jetson alignment verified 551/551 exact bytes; health passed with all five
intended services active and zero reported restarts. Full `dev.ps1 verify` and
all 40 benchmark tests passed before deployment. Camera exposure calibration is
now closed with retained real-frame evidence for both cameras. The inside camera
can still report degraded useful-room brightness because the current room is
physically dark at the selected motion-safe endpoint; that physical-light limit
is accepted and out of scope. The current live 30 FPS does not prove loaded
capacity.
No benchmark follow-up is needed for repository-cleanup closure. Do not restart
model tuning or settled marginal trials.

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
trials without new evidence. Preserve `SmartCampus2-committed-restore`.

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

- Clocks: **GPU 918 / CPU 1574.4 / memory 3199 MHz**. Online Super firmware
  recovery succeeded on L4T 36.5.2. Keep verified recovery backups, OC3 fallback
  and gradual recovery. Do not raise electrical limits.
- Each processed pair runs detection, TrackTrack and same-frame pose. Face
  harvesting is not capped for throughput; deferred PAD/AdaFace service remains
  fair across streams. Confirmed names are reverified from fresh source evidence
  every six seconds and revoked on a strong contradictory identity.
- Accept optimizations only for a useful measured improvement. Do not skip
  required frames or stages, or add gates for marginal speed. Retain decisions
  and reusable comparisons with the owner; remove rejected trial code.
- Fair face admission, deferred model batching and exact dense NMS are accepted.
  Latest accepted full normal/busy/overload rates: **27.14 / 18.74 / 10.51 FPS
  per camera**. Coverage passed; 30 FPS did not. Receipts hold exact comparisons.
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
- Loaded capacity remains **30 processed FPS per camera** under the unchanged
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
