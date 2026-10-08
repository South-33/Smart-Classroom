# Repo overhaul plan

Updated 2026-10-08. This is the only active plan. The repo/tool cleanup and
regression review are complete. The user has deferred the large performance pass.
**Loaded 30 FPS per camera remains a target, not a condition for closing the
repo cleanup.** Do not claim that capacity or real-result accuracy is proved.

## Work now

- [x] Check compute-benchmark faithfulness against live work. Four matched short
  runs retained the same requested demand, input generator, models and settings.
  Removing stage intervals changed mean overload rate by only 0.03 FPS; retain
  sampled tracing. Reports expose disabled inference and remaining harness cost.
  Current dark-room live 30 FPS dispatch does not run both cameras' inference.
  Earlier lit-room screenshots still need their own demand comparison.
  The owner receipt records varying face completions and incomplete enrollment;
  these short diagnostics do not replace full acceptance.

- [x] Decide the inherited Kalman trial from its completed full comparison.
  Keep it only if the gain justifies maintaining an upstream override.
  Restore accepted production code on the Jetson after the decision.
- [x] Finish camera recovery after an unexpected frame layout. Test recovery
  through the capture loop; avoid tests that only repeat a helper's code.
  A forced native-reader exit on each Jetson camera resumed fresh frames in
  about 2.05 seconds without an engine restart or source-index reset. Old shared
  memory was released. Cable loss and identity continuity remain unproved.
- [x] Finish recorded-window replay using existing production functions and
  recording timing. Verify hashes, exact frame bounds and paired clocks.
  The five windows completed on the Jetson; 17 result files were SHA-256 verified.
  Replay exclusions and absent truth labels remain explicit.
- [x] Review the whole repo: folder owners, CLI/help, config readers, recording,
  attendance, review, dependencies, tests and docs. Remove unused code and
  duplicate settings. CLI entry points, current doc links and workspace build
  inputs passed review. The obsolete identity migration tool is removed.
- [x] Simplify Jetson folders from their actual contents. Camera calibration
  belongs with hardware. Service checks belong with deployment. Remove stale
  generated folders and retired migration tools; retain useful measurements.
  Five work folders remain. Completed trial worktrees are removed.
- [x] Run relevant checks and full `dev.ps1 verify`; commit/push, deploy, check
  alignment and health. Remove completed temporary worktrees and trials.
  Preserve the unrelated `SmartCampus2-committed-restore` worktree.

Update boxes after measured work. Completed decisions belong in owner documents
and reusable receipts. Do not copy their history or inventories here.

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
- Each processed pair runs detection, TrackTrack and same-frame pose. Unknown
  tracks get bounded, fair face harvesting and PAD/AdaFace work. Confirmed names
  stay on their TrackTrack ID until retirement. Preserve quality thresholds.
- Accept optimizations only for a useful measured improvement. Do not skip
  required frames or stages, or add gates for marginal speed. Retain decisions
  and reusable comparisons with the owner; remove rejected trial code.
- Fair admission, bounded face harvesting and exact dense NMS are accepted.
  Latest accepted full normal/busy/overload rates: **27.14 / 18.74 / 10.51 FPS
  per camera**. Coverage passed; 30 FPS did not. Receipts hold exact comparisons.
- Preview: 640x360, 30 FPS, JPEG 72. Recording: 2 FPS background, 15 FPS events,
  5 FPS degraded. Enrollment retry: 2 seconds. Keep the 24 GiB free-space floor
  and 3 GiB working allowance.
- Dashboard timing separates camera processing, later face/enrollment work,
  camera resize/pad and model tensor setup/upload. All-thread capture CPU includes
  the calling thread. Camera-read wall time includes sensor wait. Recording
  targets and preview encoding are not measured network delivery.
- Real footage is evaluation-only, never Passage training input. Review labels
  describe visible source frames; model predictions are not truth labels.
- Dashboard redesign and expanded classroom policy remain separate. Do not
  actuate room lights during this pass without user permission.

## Remaining acceptance work

- [ ] Reach **30 processed FPS per camera** in unchanged normal, busy and overload
  compute phases with requested enrollment, recording, viewers and restoration.
  Prioritize hard scenes. Do not silently omit required work or change model
  pixels, quality thresholds or track semantics.
- [x] Extend fixed-window results to the shared Passage runtime. All 710 saved
  pairs completed on the Jetson. Reuse existing crossing truth and scoring;
  verify source hashes, map label clocks, exclude clipped and unreviewed spans.
  Three selected sessions have existing source-bound crossing labels. These
  short windows found one matched and two missed events, not full accuracy.
- [ ] Complete real-result acceptance: crossing quality with sufficient context,
  track switches, time to correct identity and locked-name retention. Named
  identity truth is absent. Never infer a name from appearance or treat a model
  prediction as a correct identity. Keep results and evidence gaps explicit.
  Current reviewed-observation replay: 248 sessions, 222 eligible for scoring,
  218/252 matched crossings, 34 misses and 22 false events; precision 90.8%,
  recall 86.5%. This is historical observation replay, not fresh pixel accuracy.
  A fresh 180-pair check confirmed one track after 1166.6 ms with no subsequent
  name change; its name remains unverified.
- [ ] Validate indoor image quality under useful room lighting. Do not lower
  thresholds to hide physical darkness.
- [ ] Expand evidence where needed: original 30 FPS paired recordings, sustained
  crowds in both views, repeated crossings, real indoor night, confirmed
  identities and severe weather/camera interruptions.

The curated selection has five windows, 710 pairs and about 56 seconds. Videos
remain under `pipeline/production/recording/data`; the manifest is at
`jetson/benchmark/data/real-recordings-20261008.json`. The durable manifest is now with its benchmark owner. Pixels are 960x540 at
2 or 15 FPS, not original 30 FPS evidence. Existing review truth covers crossings
in three source sessions; the other windows and named identities remain unscored.

## Finish each checkpoint

Read `AGENTS.md` and changed owners first. Keep the primary checkout on `main`;
preserve unrelated changes. Verify deployed bytes. Use relevant behavior checks
while developing and full verification at integration. Keep tests for actual
failures, exact pixels/geometry, buffer ownership, durable data and recovery.
Remove duplicate default checks and tests that merely restate implementation.

When cleanup finishes, leave only genuine later tasks here. Keep the plan while
agreed work remains. Keep docs short and current: each pipeline stage states
what runs, why, measured cost and useful rejected alternatives.
