# Repo overhaul plan

Updated 2026-10-08. This is the only active plan. **The software cleanup is done; the loaded 30-FPS-per-camera requirement is not.** Do not delete this plan or claim the overhaul complete until that result is measured on physical hardware, followed by a final whole-project review. Completed decisions live with their owners and in Git, not in another handoff or history section here.

## Work from the smallest owner

1. Read `AGENTS.md`, confirm `main`, clean status and worktrees, and preserve unrelated work. The second detached worktree is not ours.
2. Read the applicable owner: [`pipeline/pipeline.md`](pipeline/pipeline.md), [`pipeline/passage/passage.md`](pipeline/passage/passage.md), [`jetson/jetson.md`](jetson/jetson.md), [`pipeline/production/cameras/cameras.md`](pipeline/production/cameras/cameras.md), [`classroom/classroom.md`](classroom/classroom.md), or [`ui/dashboard/dashboard.md`](ui/dashboard/dashboard.md).
3. Use `dev.ps1 help` and the owner's command help. One production config selects models, capture, preview and recording behavior. Both benchmark purposes call production code and share run control, measurements and reports. Do not build a second CLI framework, inference loop, config route or agent handbook.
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

## Two benchmark purposes

| Name | Worker needs | Simple implementation and limits |
| --- | --- | --- |
| **Compute benchmark** | Control people, eligible faces, new unknown tracks, enrollment and viewers separately. Find CPU/GPU work, waits, memory use, frame age, queue delay and completed work over time. | Existing `jetson/benchmark` runner calls `ProductionEngine.run()`. Real model inference runs; controlled model rows set downstream demand before production filtering and decoding. One scenario file selects the load. Report raw throughput, added measurement cost and omitted work. It does not measure accuracy. |
| **Video benchmark — planned** | Find missed people, track switches, identity delays, lost names and wrong Passage results on repeatable real inputs. | Replay fixed paired windows through production with real model outputs. Reuse run control and reports where they fit. Keep source timing, hashes, resolution and labels with the dataset; retain source videos with recording. Report only quality measures supported by truth labels. Do not copy the production loop. |

Keep both under `jetson/benchmark`, with output under that owner. Use existing
Passage review and evaluation for labels and Passage-specific scores. Add only
the missing video input path when implementing it. Do not add a second scenario
config or generic plugin system now.

Compute coverage, the 30-FPS compute target and real-result quality are separate
claims. Recognition counts show executed work; they do not prove correct names.
The compute report must not fail an accuracy check that it cannot perform.

## Acceptance

- [x] Place runtime, Passage, classroom, UI, deployment, owner tests and durable data under their owners; retire unused code and duplicate settings. Read owner documents for exact decisions.
- [x] Select preview **640×360, 30 FPS, JPEG 72**, recording **2 FPS background, 15 FPS events, 5 FPS degraded**, enrollment retry **2 seconds**. Retain **24 GiB** free-space floor and **3 GiB** working allowance. Review retains protected labels, observations and source pixels.
- [x] Complete two-camera benchmark coverage, viewer delivery, enrollment, interrupted-controller recovery, report provenance, and SHA-256-verified synthetic evidence collection. Keep physical camera delivery separate from processed FPS.
- [x] Measure selected pose matching, face geometry, keypoint tuple conversion and dense-scene exposure reductions with exact-result tests. No whole-workload 30-FPS claim follows from isolated speed gains.
- [x] Retire the one-time Jetson model-source migration. The current device has all four selected sources in their owner folders; old source paths were absent. Missing selected sources now stop builds before export.
- [x] Review the agent entry path and remove completed-plan history and a stale vendor whitespace exemption. The nine tracked Markdown files have no broken relative links. Full local `dev.ps1 verify` passed across Python, Passage, recording, Jetson helpers, backend, both web apps and the native shell. This does not establish loaded device capacity.
- [ ] **Keep the core camera path complete on every processed frame.** Detect both frames, update TrackTrack, run same-frame pose, and check face eligibility for unknown tracks. PAD and AdaFace identify unknown tracks in bounded batches; confirmed names stay on the TrackTrack ID until retirement. Tune batch size after profiling the core path. In compute runs, measure admitted/completed work and queue age. Check correct identities and retention with real inputs separately; one crop is not one required embedding.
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
  work. This change is deployed.
- Full local `dev.ps1 verify` passed. Commit `bffa6ce` was deployed with **537/537
  files aligned**, all five services healthy and the selected CPU default installed.
  The temporary CPU sweep override is removed.
- The revised compute benchmark completed all seven phases, **176/176 enrollment
  images**, no measured phase client failures and restored services. Normal/busy/
  overload reached **25.45 / 16.12 / 8.58 FPS per camera**. All 65 collected files
  were SHA-256 verified; OC3 stayed at 6. It seeds raw rows before production
  postprocessing, so it is a new measurement reference, not a production regression.
  See [compute reference](jetson/receipts/compute-raw-rows-20261008.json).
- Live snapshots reached **30 FPS** with face-ID activity and roughly **17–18 ms
  hot path**. Synthetic normal reached about 26 FPS. Do not call this difference
  a production capacity loss: scene demand, encoding and measurement work differ.
  A matched short normal-phase comparison is now available. It identifies
  measurement cost, but does not reproduce the lighter real-room scene.
- Short matching normal demand at selected clocks: detailed trace **25.35 FPS**
  per camera, reduced event writing **27.59-27.62 FPS**. Each trial passed its
  declared coverage and **29 files** were SHA-256 verified. Normal demand is
  four people and two eligible unknown faces **per camera**, not per site.
  This off-path reduction changed instrumentation, not production. Do not
  describe the simple compare command's settings match as a methods match.
  See [measurement cost](jetson/receipts/benchmark-measurement-cost-20261008.json).
- JPEG-72 encoding of a resized seeded texture took about **2.13 ms CPU**
  per 640x360 frame versus **1.86-1.89 ms CPU** for current live preview
  pixels in one isolated check. Synthetic preview bytes were also larger.
  This is not exact benchmark-frame encoding or an FPS correction.
- Live capture-child **all-thread** CPU was about **12.08 ms/delivered frame**
  inside MJPEG and **7.31 ms** outside YUYV; their calling-thread shares were
  only **1.31 / 2.72 ms**. An isolated GStreamer thread-count trial showed
  no reliable saving over repeat drift, so the capture backends stay selected.
  Capture health now reports both CPU values at its existing two-second interval.
  `read_ms` includes sensor wait. See [capture cost](jetson/receipts/camera-total-cpu-20261008.json).
- Source now includes the capture CPU counters and dashboard tooltip. Verify
  deployed bytes with `jetson alignment` at each checkpoint rather than
  assuming source is live. The exposure endpoint warning persists under
  current low light; room-light quality is not cleared.

## Video inputs already curated

The other agent completed five paired windows: **710 pairs, about 56 seconds**.
The manifest is at `jetson/benchmark/output/real-recordings-20261008/manifest.json`;
videos remain under `pipeline/production/recording/data`. No duplicate videos were
created. Twenty core source hashes were verified by that agent. Preserve this
selection; move the durable manifest with all readers when adding the video path.

Encoded pixels are **960×540 at 2 or 15 FPS**, with retained source timing.
This is useful real-result evidence, not original 30-FPS capture. Gaps include
verified crossing truth, sustained crowds in both cameras, real indoor night
pixels and confirmed identity success. The video benchmark remains later work.
Real footage is evaluation data, never Passage training input. Do not scan or
transfer recordings during a timed device run.

## Next work, in order

1. Use the revised compute reference above; input placement, report labels and
   full-run validation are complete. Preserve raw measurements and compare only
   matching methods. Keep real-result checks in the planned video benchmark.
2. Continue profiling core CPU work on the Jetson: TrackTrack update/association, pose matching
   and face eligibility. Use the production functions directly. Put trials under
   their smallest owner; retain useful measurements and remove rejected code.
   Preserve TrackTrack IDs, source pixels, geometry, model input sizes, thresholds
   and every required processed-frame stage. Sum neither nested nor overlapping
   wall times. Camera wait is not decoder CPU time.
   The [TrackTrack profile](jetson/receipts/tracktrack-cpu-profile-20261008.json)
   measured about 10.22 ms caller CPU per camera with 30 moving tracks. Per-track
   update/Kalman and repeated box-array work dominate. This was isolated with the
   pilot live, not a full-workload comparison; no runtime change was accepted.
3. Measurement-cost comparison is complete as a *short diagnostic*; the two
   matching runs and JPEG/capture probes are retained with their owners. Now
   check which remaining work limits full normal/busy/overload throughput.
   For iteration, use the same production benchmark runner with a temporary
   experiment scenario: 20-second warmup followed by 15-second quiet, normal,
   busy and overload phases. The quiet phase keeps the runner's existing
   warmup assumption intact, so warmup still uses the normal load. This is a
   screening comparison only. A candidate must
   clearly win there before spending time on the unchanged full seven-phase
   acceptance run. Do not treat the short screen as evidence that the 30-FPS
   target, enrollment, recovery or recording acceptance has passed.
   The full unchanged compute run remains the acceptance baseline. Do not
   subtract overlapping CPU times to invent corrected FPS. No extra public
   benchmark mode or second capture path was retained.
4. Per-unknown-track PAD/AdaFace progress is now measured and bounded harvest
   scheduling is accepted. The matched full run improved normal/busy/overload
   to about **27.38 / 18.35 / 10.25 FPS per camera** versus the accepted
   fairness-only reference at **26.94 / 17.36 / 9.09**. In overload,
   admitted tracks improved **92 -> 105**, completed identity work **55 -> 60**,
   and eligible tracks still waiting for first admission fell **28 -> 15**.
   Keep this scheduler and the no-cross-track-eviction rule. Do not tune
   recognition thresholds from compute results; correct identity and retention
   still require the real-video benchmark.
5. Plan the later video benchmark from the curated inputs. Add the missing truth
   labels before publishing accuracy scores. Record per-unknown-track first sighting,
   first eligible face, queue age, first correct identity and retention. State what
   replay changes about capture/decode, cadence and pixels. Keep this separate from
   controlled compute capacity; do not delay compute diagnosis for absent labels.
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
  does not imply identity accuracy or loaded 30 FPS. `compute_target_met` requires
  both coverage and the loaded 30-FPS target; video quality is assessed separately.

## Final whole-repo pass

These areas were implemented, but still need the final integrated review. Do not
treat the performance tasks as the whole overhaul.

The current integration review checked the single `dev.ps1` entry path,
owner documents, runtime config ownership, the Python/backend/web/native
dependency boundaries, recording and attendance readers, protected footage
and saved-review ownership, and the trial/output folders. It added no new
CLI mode, framework, model route or capture path. Full local `dev.ps1 verify`
passed on October 8, including backend type checks, 11 hosted-web tests,
64 dashboard tests/build, Python owner suites and the native shell. This is
not a substitute for the final device-loaded capacity check. Repeat the
integrated review after any accepted performance changes; do not remove
this plan while the unchanged 30-FPS normal/busy/overload requirement fails.

- **Folders and tools:** one owner per job; no unused public commands, duplicate
  inference loops, root output dumps or copied configuration.
- **Experiments:** one-off and large trials use the smallest owner's `experiment/`;
  integrate accepted work, retain useful evidence and remove temporary code.
- **Recording and review:** image and video review share source-frame evidence;
  metadata, timing, attendance queries and manual corrections keep one owner.
  Check retention and protected labels/footage; do not lower the disk reserve.
- **Tests:** remove duplicate and fixed-default checks. Keep tests for real
  failures, exact geometry/pixels, buffer ownership, durable evidence and recovery.
  Use shared end-to-end checks where they replace redundant private-helper tests.
- **Docs:** each pipeline stage states current work, why it was chosen, measured
  baseline, relevant rejected attempts and the next useful question. Keep model
  decisions with their owner; keep this plan limited to unfinished work.
- **Stack and deployment:** keep Python/native libraries unless device profiling
  justifies C++ or Rust. Check backend and both UIs, package/build configuration,
  command help, deployed bytes and restored services. Dashboard redesign remains
  outside this pass.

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

## Latest dashboard correction

The user requested an honest health page during this pass. It separates camera
processing, later face/enrollment batches and Passage worker work. Camera
resize/pad and YOLO tensor setup/upload are separate timed steps. Recording
target and on-device preview output must not be shown as measured disk write
or network delivery rates. Per-call averages cannot be added as one cycle.
This is a measurement correction; wider dashboard redesign remains later work.

## Outside this overhaul

Dashboard redesign, expanded Passage occupancy policy and new classroom behavior remain separate future work, not reasons to change the current selected behavior during performance evaluation. Their owners describe the current boundaries. Do not add them to this plan to manufacture completion.
