# Repo overhaul plan

Updated 2026-10-08. This is the only active plan. **The software cleanup is done; the loaded 30-FPS-per-camera requirement is not.** Do not delete this plan or claim the overhaul complete until that result is measured on physical hardware, followed by a final whole-project review. Completed decisions live with their owners and in Git, not in another handoff or history section here.

## Work from the smallest owner

1. Read `AGENTS.md`, confirm `main`, clean status and worktrees, and preserve unrelated work. The second detached worktree is not ours.
2. Read the applicable owner: [`pipeline/pipeline.md`](pipeline/pipeline.md), [`pipeline/passage/passage.md`](pipeline/passage/passage.md), [`jetson/jetson.md`](jetson/jetson.md), [`pipeline/production/cameras/cameras.md`](pipeline/production/cameras/cameras.md), [`classroom/classroom.md`](classroom/classroom.md), or [`ui/dashboard/dashboard.md`](ui/dashboard/dashboard.md).
3. Use `dev.ps1 help` and the owner's command help. One production config selects models, capture, preview and recording behavior. One Jetson benchmark calls production models and real installed clients. Do not build a second CLI framework, benchmark engine, config route or agent handbook.
4. Put a reversible trial in the smallest owner's `experiment/<question>/`. Compare source-frame behavior and device cost before accepting it. Integrate useful code, update the owner, remove trial code, commit and push. Preserve recordings, labels, observations, source models and evidence.

| Worker needs | Manager provides through existing owner |
| --- | --- |
| Know what to change | Owner document, `production/config.json`, tests next to behavior |
| Run and inspect work | `dev.ps1 validate --help`, `dev.ps1 test <owner>`, `dev.ps1 jetson help` |
| Try a safe alternative | One owner-local experiment calling production, exact-output tests |
| Measure real performance | `dev.ps1 jetson benchmark run`, then `benchmark collect`, `dev.ps1 benchmark compare` |
| Deploy and recover | `dev.ps1 jetson deploy`, `health`, `alignment`; services restored after bench |
| Find durable evidence | Existing recording timing index, Passage review, Jetson receipts and collected runs |

Do not add tools to restate these operations. Prefer fewer names and one owner for each action. Remove completed trials and obsolete paths; Git retains history. Keep intentional guards for physical hardware, labels and footage, interrupted writes, exact geometry, and honest performance reports.

## Acceptance

- [x] Place runtime, Passage, classroom, UI, deployment, owner tests and durable data under their owners; retire unused code and duplicate settings. Read owner documents for exact decisions.
- [x] Select preview **640×360, 30 FPS, JPEG 72**, recording **2 FPS background, 15 FPS events, 5 FPS degraded**, enrollment retry **2 seconds**. Retain **24 GiB** free-space floor and **3 GiB** working allowance. Review retains protected labels, observations and source pixels.
- [x] Complete two-camera benchmark coverage, viewer delivery, enrollment, interrupted-controller recovery, report provenance, and SHA-256-verified synthetic evidence collection. Keep physical camera delivery separate from processed FPS.
- [x] Measure selected pose matching, face geometry, keypoint tuple conversion and dense-scene exposure reductions with exact-result tests. No whole-workload 30-FPS claim follows from isolated speed gains.
- [x] Retire the one-time Jetson model-source migration. The current device has all four selected sources in their owner folders; old source paths were absent. Missing selected sources now stop builds before export.
- [x] Review the agent entry path and remove completed-plan history and a stale vendor whitespace exemption. The nine tracked Markdown files have no broken relative links. Full local `dev.ps1 verify` passed across Python, Passage, recording, Jetson helpers, backend, both web apps and the native shell. This does not establish loaded device capacity.
- [ ] **Keep the core camera path complete on every processed frame and finish unknown-track identity.** Detect both frames, update TrackTrack, run same-frame pose, and check face eligibility for unknown tracks. PAD and AdaFace only need to identify unknown tracks, opportunistically in bounded batches; confirmed names stay attached to the TrackTrack ID until retirement. The old 180-frame locked-face recheck was unnecessary. Measure per-unknown-track identity progress, queue age, first lock, and retention; a crop attempt is not one mandatory embedding. Tune PAD/AdaFace batch size **after** optimizing the core camera path. No false every-frame face-embedding gate.
- [ ] **Prove at least 30 processed FPS on each of the two physical cameras in the unchanged normal, busy and overload phases.** All requested work must complete: actual detector, pose, PAD and identity models; **96/96 enrollments**; complete useful recordings with zero dropped pairs or failed sessions; requested local viewers with zero measured client failures; restored production services. Do not omit work to increase the counter.
- [ ] After passing the physical workload, review the whole repo once more: command/help entry points, owner boundaries, unused paths, data protection, tests and docs. Run relevant tests, full `dev.ps1 verify`, full Jetson deployment/alignment and health, confirm a clean `main`, commit/push, retain the useful evidence with owners, and remove this plan.

## Current device state

The October 6 update reduced GPU, CPU and memory clocks. **Online recovery succeeded
on October 8**, on the same L4T 36.5.2 release, without USB or an OS downgrade.
The installed matching Super capsule, platform selector and kernel DTB restored
25W Super. Actual production clocks are **918 MHz GPU / 1728 MHz CPU / 3199 MHz
memory**. Both boot slots are normal. Existing overcurrent, power and temperature
protection remains. See [Jetson operations](jetson/jetson.md#runtime-and-hardware-boundary)
and [the recovery receipt](jetson/receipts/clock-restored-20261008.json).

The earlier USB-only conclusion was wrong. `nvpmodel` alone, including a clean
reboot, did not change the standard firmware table. Those attempts remain in
[gpu-profile-regression-20261008.json](jetson/receipts/gpu-profile-regression-20261008.json).
Keep ignored recovery backups in `.codex/clock-restore-20261008` on both machines.
The temporary recovery service is removed; firmware repair is not a new startup tool.

The last unchanged reduced-clock run was
`jetson/benchmark/output/clock-baseline-612-20261008`: **18.75 / 12.52 / 7.19
processed FPS per camera** in normal/busy/overload, 96/96 enrollments, 1,010
recorded pairs, zero drops, 65 SHA-256-verified files. These numbers describe the
reduced-clock configuration. They do not establish capacity at the restored clocks.
The first restored run, `clock-restored-918-20261008`, completed all work at
**25.58 / 16.67 / 9.20 FPS/camera**, with 1,152 written pairs and zero drops.
One startup OC3 event reduced GPU clocks to 816 MHz for that run. The controller
now retries upward after a stable cooldown; measure this behavior before accepting
any optimization branch. Loaded 30 FPS and per-track acquisition remain open.

## Next work, in order

1. Qualify the OC3 cooldown and recovery with the full scenario. The first
   restored run is collected and verified. Compare against the 612 MHz
   run with the same scene, models, sampling and clients. GPU, CPU and memory
   changed together; do not attribute their combined gain to GPU alone. Report
   actual processed FPS, model stages, clock fallback, recording and enrollment.
2. The `a172271` optimization branch is reviewed, qualified on Jetson and
   merged into main at `4a24e7d`. Exact isolated CPU costs improved exposure,
   box conversion and crop diagnostics. The full candidate completed all work
   at 26.04/17.12/9.25 FPS in normal/busy/overload, with zero recording drops.
   Clock histories differ from the reference; gains cannot be assigned to source
   alone. Unused locked-track overlap work and duplicate tests were removed.
   Early recording lease release was already on main. See the branch review receipt.
3. Find the clock balance using the unchanged candidate workload. Git shows
   the last pre-update service selected 1497.6 MHz CPU; 1728 MHz in the handoff
   was a historic qualified maximum. Compare both and, if useful, 1574.4 MHz.
   `clock-cpu1498-20261008` is running with a temporary service override. Remove
   `smartcampus-engine.service.d/90-clock-sweep.conf` after the sweep and select
   the measured setting through the existing service installer. Do not raise
   power limits to hide OC3. Normal clocks should remain fast; burst fallback
   should recover after a stable interval.
4. Evaluate `perf/camera-capture-cpu-screen-20261008` at `6ba8532` separately.
   It reads directly into a free camera ring slot. Its 8–9% laptop result is not
   Jetson proof. Check the real OpenCV backend, unsupported-call fallback, flipped
   cameras, reconnects, pixel equality and leases. Inspect older optimization
   worktrees for unique work. Merge accepted changes into main, then remove the
   finished agents' temporary worktrees and branches. Preserve the unrelated
   detached `SmartCampus2-committed-restore` worktree.
5. Profile remaining device CPU costs, especially TrackTrack Kalman updates,
   association, pose matching and face eligibility. Detector and pose infer whole
   frames; their neural cost does not multiply by person count. Their postprocessing
   and per-person work do. Preserve TrackTrack IDs and exact geometry. Do not sum
   overlapping tracker/pose wall times. Do not count camera wait as active CPU work.
6. Add the missing per-unknown-track acquisition evidence to the existing benchmark:
   track arrivals, queued work age, first identity lock and retention. Repeated crop
   attempts are not distinct people or required embeddings. Tune PAD/AdaFace batch
   admission after measuring the core path. Run the unchanged full workload until
   the physical acceptance above is met, then complete the final repo review.

## Useful prior findings

- Confirmed names stay on a TrackTrack ID until retirement. Commit `97f535d`
  removed the obsolete 180-frame face recheck and clears pending work on lock.
- Same-frame pose overlaps CPU tracking. Early geometry rejection and smaller
  keypoint conversion reduce real CPU work without removing valid opportunities.
  Measurements: `benchmark-primary-limit-20261008.json`,
  `benchmark-primary-exposure-20261008.json` and the face-affine run, under Jetson
  receipts or benchmark output. Their lower-clock FPS is historical.
- The multi-lease camera reader was rejected: it prepared obsolete frames under
  crowd load and reduced loaded throughput. The bounded fairness rule remains,
  so deferred recognition and enrollment progress even when frames keep arriving.
- Tracing adds CPU cost. Device samples retain their actual timestamps; stage
  views support 1/10/50/100 ms. `benchmark-timeline-20261008.json` records the
  sampler change. Compare runs with matching measurement methods.
- The synthetic scenario runs actual models, then seeds controlled outputs.
  It establishes compute coverage, not real-scene accuracy. `coverage_complete`
  does not imply identity acquisition or loaded 30 FPS. Do not weaken those claims.

## Device comparison

```powershell
.\dev.ps1 jetson benchmark run --output jetson/benchmark/output/<new-run>
.\dev.ps1 jetson benchmark collect <new-run>
.\dev.ps1 benchmark compare jetson/benchmark/output/<reference> jetson/benchmark/output/<new-run>
.\dev.ps1 jetson health
.\dev.ps1 jetson alignment
```

Keep `jetson/benchmark/scenarios.json` unchanged: 20-second warmup, seven
30-second phases, up to 30 people / 20 faces per camera and three viewers.
Capture/decode, real models, prep, recording, enrollment and local viewers run.
Cloud delivery, classroom actuation and physical exposure-command I/O are outside
this scenario. Restore services after every run. Collect closed runs with SHA-256
verification before releasing duplicate synthetic media; never remove real footage
for benchmark space. Retain the 24 GiB floor and 3 GiB working allowance.

## Outside this overhaul

Dashboard redesign, expanded Passage occupancy policy and new classroom behavior remain separate future work, not reasons to change the current selected behavior during performance evaluation. Their owners describe the current boundaries. Do not add them to this plan to manufacture completion.
