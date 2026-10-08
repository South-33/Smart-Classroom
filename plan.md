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
- [ ] **Prove at least 30 processed FPS on each of the two physical cameras in the unchanged normal, busy and overload phases.** All requested work must complete: actual detector, pose, PAD and identity models; **all requested enrollment images**; complete useful recordings with zero dropped pairs or failed sessions; requested local viewers with zero measured client failures; restored production services. Do not omit work to increase the counter.
- [ ] After passing the physical workload, review the whole repo once more: command/help entry points, owner boundaries, unused paths, data protection, tests and docs. Run relevant tests, full `dev.ps1 verify`, full Jetson deployment/alignment and health, confirm a clean `main`, commit/push, retain the useful evidence with owners, and remove this plan.

## Current checkpoint

- Online Super firmware recovery succeeded on L4T 36.5.2, without USB or an OS
  downgrade. Both boot slots are normal. Keep the verified ignored recovery
  backups on laptop and Jetson. See the Jetson owner and clock-restoration receipt.
- Selected working clocks: **918 MHz GPU / 1574.4 MHz CPU / 3199 MHz memory**.
  Hard enrollment bursts can still trigger OC3. The existing controller drops
  GPU clocks, waits for stable power/temperature/counters, and raises them again.
  Do not raise electrical limits. Short sweeps are not long-term stability proof.
- Both useful optimization branches are merged (`4a24e7d`, `6c6b7df`). The five
  finished perf worktrees/branches are removed. The unrelated detached
  `SmartCampus2-committed-restore` worktree remains. Exact measurements and rejected
  duplicate work are in the branch-review and camera-destination receipts.
- Benchmark input generation now preserves identical pixels without a native-frame
  copy. Normal generator CPU fell **1.86 -> 0.024 ms/frame**; raw processed rate
  rose **24.99 -> 26.01 FPS/camera** with production unchanged. Busy/overload reached
  **16.66 / 8.92 FPS**, so loaded capacity remains unmet. All work completed, with
  zero recording drops and 65 SHA-256-verified files. See
  [benchmark input cost](jetson/receipts/benchmark-input-cost-20261008.json).
- Raw stress FPS includes tracing, controlled outputs, sampling and on-device
  viewer clients. Scene counts are per camera: normal means four people and two
  eligible faces in each view. Random texture changes encoding load. Never present
  this as a one-person live scene or subtract CPU cost to invent corrected FPS.
- Dashboard full-cycle timing now measures intervals between camera dispatches,
  including waits and bounded recognition/enrollment. Hot path remains camera-batch
  work. The timer change is local until the next deployment.
- Full local `dev.ps1 verify` passed. Next deployment must install the selected CPU
  default and remove `smartcampus-engine.service.d/90-clock-sweep.conf`; it must not
  leave the temporary sweep override as a second setting.

## Parallel curation

The user assigned real paired-camera curation to another agent. This agent owns
runtime, clocks and benchmark code. Coordinate device access: recording scans,
transfers and other heavy jobs invalidate a timed performance run.

The real set will be the ordinary-scene baseline; synthetic scenes remain stress
cases. Inspect pixels, retain source timing and hashes, record cadence/resolution,
and report missing cases. Do not call 2/15-FPS archive footage original 30-FPS
coverage. Real footage is evaluation data, never Passage training input.

## Next work, in order

1. Commit/push the measured clock and benchmark improvements. Deploy the integrated
   source, remove the CPU sweep override, then check actual clocks, all five services
   and file alignment. Preserve the recovery backups and real data.
2. Profile core CPU work on the Jetson: TrackTrack update/association, pose matching
   and face eligibility. Use the production functions directly. Put trials under
   their smallest owner; retain useful measurements and remove rejected code.
   Preserve TrackTrack IDs, source pixels, geometry, model input sizes, thresholds
   and every required processed-frame stage. Sum neither nested nor overlapping
   wall times. Camera wait is not decoder CPU time.
3. Add track-scoped recognition evidence to the existing benchmark: first sighting,
   first eligible face, queued-work age, first identity lock and retention. Repeated
   crops are not distinct people or required embeddings. Record a failed/no-lock
   track honestly. Random texture cannot prove real identity accuracy. Keep the
   benchmark as an input/measurement adapter around production, not a second engine.
4. Tune PAD/AdaFace batch admission after the core path is measured. Confirm unknown
   tracks make bounded progress and locked names persist until track retirement.
5. When the curated recordings are ready, replay them through production and state
   what the source adapter changes about capture/decode, cadence and image quality.
   Keep the declared synthetic stress load for comparison. Measure benchmark-only
   cost before assigning a throughput change to production. Finish the physical
   30-FPS target and identity evidence without silently omitting work.
6. Complete the final whole-repo review and acceptance checks above. Keep this plan
   until the physical target passes; software cleanup alone is not completion.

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
