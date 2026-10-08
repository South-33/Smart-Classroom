# Repo overhaul plan

Updated 2026-10-08. This is our one working plan. Continue it until the overhaul is complete. Then keep current decisions in the owner documents and remove this file.

Planning decisions and the listed software cleanup are complete. One acceptance target remains: **30 processed FPS per physical camera under the complete loaded workload**. The current Jetson cannot demonstrate that rate. The last exact-result CPU optimization was retained, but the complete workload did not become faster. Do not call the overhaul complete or delete this plan until new physical-device evidence meets that target.

## Start here

The user has authorized the overhaul, useful deletions, Jetson restarts, benchmark pauses, commits and pushes. Continue implementation. Use plain language, about 80% ASD-STE100. Ask in chat only when a missing decision changes behavior or scope. Do not use the question prompt or test planning HTML.

1. Read `AGENTS.md`. Check directory, branch, status and worktrees. Keep this checkout on `main`. Preserve other work.
2. Read **Current work** and **Next work**. Read the affected owner document before editing code.
3. Check files and recent commits. Another agent may have completed a task since this note. A commit name does not establish deployed files or running processes.
4. Finish a useful change. Check it, update this plan and the owner, then commit and push. Continue when the result is ready.
5. Before stopping, restore services, remove your temporary trials and state the exact next action here. Preserve real recordings, labels, saved observations, selected models and useful measurements.

Do not add a second plan or handoff document. Do not redesign the dashboard or add classroom behavior during this pass.

## Current work

- **Selected behavior:** keep preview 640x360 / 30 FPS / JPEG 72, MPEG-4 Q3 recording at 2 FPS background / 15 FPS events / 5 FPS degraded, and enrollment retry 2 seconds. Full one-setting trials and their unchanged reference completed all work, restored services and had zero measured client failures. Lower event rate improved busy processing about 6% in one comparison but saved roughly half its event frames. Smaller previews saved bandwidth; slower enrollment gave no clear loaded gain. See `jetson/receipts/benchmark-secondary-settings-20261008.json`.
- **Accepted runtime:** pose matching preserved 1,800 outputs with about 5% overload improvement; face geometry preserved 2,400 outputs with isolated CPU savings. The latest tuple conversion preserved 804 exact/ownership cases and reduced isolated Jetson CPU from 15.30 to 4.23 microseconds. Its full `keypoint-tuples-check` completed 96/96 enrollment images, 964 recorded pairs, zero drops and restored services. All 64 files are verified on the laptop. Normal/busy/overload processing was about 17.8/11.1/6.1 FPS per camera; no throughput gain is established. See `benchmark-keypoint-tuples-20261008.json`. TrackTrack remains selected. OpenCV one-worker and 1-ms Python thread trials gave no loaded gain and are removed.
- **Benchmark evidence:** comparisons save declared and parsed settings, source/model hashes, actual completed work, each viewer's deliveries and timed client failures. Older missing fields stay unknown. Collection checks every SHA-256 before releasing duplicate synthetic device media; retry accepts rebuilt reports but rejects changed source bytes. Process CPU waits for a full interval; do not use the invalid first sample in older warmup traces.
- **Recording:** one selected policy retains the 24-GiB floor and 3-GiB working room. Active leases, saved labels/deferred cases/retractions/frozen truth protect source pixels; empty drafts do not. Unreadable saved review stays protected. Two complete reference recordings and selected/alternative model sources are verified laptop data. Image and video review share one task and canonical labels. Acquisition roles and retention order live in `pipeline/pipeline.md`, not another catalog.
- **Checks and deployment:** full `dev.ps1 verify` passed before the latest small edits; later 25 pose, 23 benchmark and front-door checks passed. Full deployment at `ee5e926` aligned 524/524 files; `30ccc7a` later aligned 527/527 files. The pose and two benchmark files were then selectively sent and their actual SHA-256 values matched before the complete run. Keep `main`; the other detached worktree is unrelated.

**Latest recording result:** `long-recording-shutdown-check` completed all 100 enrollment images and 2,526 written pairs, with zero drops, zero failed sessions and restored services. All 70 source files are SHA-256 verified locally. All nine sessions fully decoded with equal camera, sample, timing and manifest counts. Minimum sampled free space was 26.97 GiB. Keep the selected policy and working allowance; see `jetson/receipts/recording-long-load-20261008.json`. The first longer check exposed a final-session encoder fault. `30ccc7a` fixed it through the service's stop policy and aligned 527/527 sent files. Reports now inspect session errors, and status preserves closing errors. Earlier receipt coverage results predate this discovery; rebuild old reports from their retained manifests before claiming complete recordings.

**Latest fixed reference:** deployment at `3c5936d` aligned all 528/528 sent files. `cleanup-final-reference` then completed the unchanged fixed workload: 96/96 enrollment images, 958 saved pairs, zero recording/trace drops, eight complete recording sessions, zero measured client failures and restored services. All 64 source files passed laptop SHA-256 checks before duplicate synthetic device media were released. Normal/busy/overload processing remains about 17.65/11.20/6.09 FPS per camera. Use `jetson/receipts/benchmark-cleanup-reference-20261008.json` and its complete local run as the next comparison reference. No throughput gain is claimed. Live health afterward passed: all five services active, zero automatic restarts, recorder/telemetry current and remote bridge available. The live snapshot was about 25.5 processed FPS per camera; it is not the loaded benchmark.

**Current primary profile:** `jetson/benchmark/output/primary-cpu-profile-20261008` is a saved eight-second-per-phase Jetson diagnostic, not a capacity comparison: CPU profiling added overhead and enrollment did not finish in the enrollment, busy or overload phases. All 35 saved source files were verified and duplicate synthetic media released; services restored. The profile uses the same production inference loop and actual models, before semantic replacement. The unchanged complete reference gives tracking-plus-pose mean wall time of 30.23/38.87/66.38 ms per two-camera batch for normal/busy/overload, with tracking CPU of 3.29/6.60/14.08 ms per camera call. During overload the GPU averaged 18.77% while processed rate was 6.09 FPS per camera. Current function CPU work includes TrackTrack association and many pose-face/geometry calls; the prior October 7 function profile does not establish current costs. See `jetson/receipts/benchmark-primary-limit-20261008.json`. No runtime optimization was accepted from this diagnostic.

**Current exposure reduction:** density-aware person masking now clears sample-grid rectangles instead of constructing two full Boolean grids for each person. A Jetson before/after check preserved all 320 measured luma, highlight, clipping and occlusion outputs; the isolated 30-box path used about 21–22% less thread CPU. The unchanged complete `primary-exposure-slices-20261008` run finished all 96 enrollment images, eight recording sessions, 949 written pairs, zero drops or session failures, every requested viewer and zero measured phase client failures. All 64 collected source files passed SHA-256 checks, duplicate synthetic media were released and services restored. The normal/busy/overload rate change against the clean reference was about +0.08/~0.00/-0.09 FPS per camera; this is within the observed run range and **does not establish a full-workload throughput improvement**. See `jetson/receipts/benchmark-primary-exposure-20261008.json` and the saved run. Keep the exact-result CPU reduction, but do not claim 30 FPS.

**Worker/manager cleanup underway:** retired the one-time old model-source migration from the deploy builder after confirming on the Jetson that the four current model sources exist and all four legacy paths are absent. The builder still refuses a missing selected source before launching any model export. Tests now cover the current selection and fail-before-build behavior, not migration history. Other old model sources are not being removed as part of this code cleanup.

**Next action:** the user authorized choosing a larger implementation or hardware path, without lowering honest acceptance criteria. The exposure trial closed the remaining small owner-local CPU opportunity but did not improve complete-load throughput. Loaded 30 FPS per camera under the selected two-camera busy/overload demand remains an unsolved hardware/architecture limit. Before adding costly native code, establish that a concrete tracker/recognition native owner can preserve exact tracking and face decisions, and save at least the measured per-batch deficit on the real Jetson. Otherwise qualify a more capable supported Jetson on the *unchanged* full scenario before migrating production. Changing hardware requires hardware access; do not claim an upgrade or 30 FPS without that device evidence. Do not change TrackTrack, omit model or client work, reduce useful recording or force unsupported clocks.

**Checkout and cleanup:** latest production deployment at `5dde9df` passed complete 531/531 file alignment. Final live health passed: all five services active, zero automatic restarts, recording and telemetry fresh, remote bridge available; live processed A/B were about 26 FPS each in that snapshot, not the loaded measurement. This pass leaves no active task, stopped service, trial directory or temporary worktree of ours. The other detached worktree is unrelated. All useful checkpoints are on `main` and pushed. Latest 70 exposure tests passed; earlier full verification and owner checks remain recorded. Do not repeat broad checks without another change or unresolved failure. Real recordings, labels, observations and selected/alternative model sources remain durable owner data.

**Open limit:** loaded 30 FPS is still unmet. Storage and cleanup are complete. The current Jetson primary profile points to serial CPU-heavy tracking/pose/geometry work as a major constraint, not a demonstrated safe small change. The short profile is incomplete by design and cannot replace the complete reference. A substantial processing-path or hardware/target decision is needed before an honest 30-FPS claim. Hardware/software clock limits are in `jetson/jetson.md`; do not force unsupported clocks.

## Worker and manager review

A worker needs a useful action, clear inputs and trustworthy results. A manager should provide these through the existing owner, with fewer settings, copies and commands. Apply this review to each remaining change:

| Worker needs | Simplest way to provide it | Current action |
| --- | --- | --- |
| Change a model once | One production selection and its stage builder; no approved-name list | Complete; preserve compatible model changes |
| Try an idea safely | An owner-local trial using production calls and existing inputs | Accepted pose/face code integrated; completed trial code removed |
| Measure the whole device | One runner calls production and real clients | Fixed repeat and per-viewer delivery check complete |
| Keep benchmark evidence and free device space | One collect command copies, verifies every file, then releases duplicate synthetic media | Complete; real run and retry passed |
| Explain a comparison | Saved settings, hashes, actual work and time graphs | Comparison now names changed source/model files |
| Change preview or recording behavior once | One selected policy shared by startup and benchmark | Shared selection and clean longer recording check passed |
| Find recording or attendance evidence | One timing reader and one attendance owner | Complete; preserve unknown/missing evidence |
| Work in one area | Code, tests, data, generated files and notes with that owner | Main moves complete; review remaining commands and notes |
| Finish or hand off work | Useful commit, cleanup and this current plan | Update after each useful result |

Do not call an approach ideal because it looks tidy. Keep it when it removes repeated work or improves correctness, cost, clarity or maintenance. A faster isolated function still needs a complete workload check. Keep Python unless device evidence justifies the build and interface cost of C++ or Rust.

## Next work

### 1. Improve measured loaded throughput

- [x] Run actual models before controlled outputs. Preserve real capture/decode and production preparation, queues and scheduling.
- [x] Finish enrollment alongside live faces. Waiting cameras retain priority; one overdue enrollment item gets progress only when no camera waits.
- [x] Reproduce installed recorder and dashboard client CPU, memory and scheduling controls. Separate engine service controls remain an explicit omission.
- [x] Verify real killed-controller recovery and warmup after both cameras deliver fresh processed frames. Do not reset the phase clock after a later stall.
- [x] Repeat the unchanged fixed scenario and preserve its complete evidence.
- [x] Finish the pose-matching trial. One overlap calculation replaced repeated scalar pair calculations. All 1,800 equivalence cases passed; overload gained about 5% in the complete workload, while normal rate stayed within the reference range. No new flag or dependency.
- [x] Use CPU/stage evidence to reduce tracking, face geometry, exposure or preparation work. Exact pose/geometry and current exposure masking reductions are measured and retained without changing source-frame geometry or production engine calls. They do not establish 30-FPS loaded throughput, which remains a separate open limit.
- [ ] Demonstrate 30 processed FPS **for both physical cameras in every loaded phase** with actual model work, 96/96 enrollment progress, complete useful recording and every requested viewer served. Current Jetson results remain near 17.65/11.20/6.09 normal/busy/overload FPS; the exposure candidate is not a capacity gain. A different supported physical device or a proven large CPU-path reduction is needed. Neither is available/established in this pass; preserve this blocker, do not mark it complete from isolated timings or a quiet live snapshot.

Useful prior receipts under `jetson/receipts`: `benchmark-cpu-20261007.json`, `benchmark-pose-reuse-20261007.json`, `benchmark-tracing-overhead-20261007.json`, `benchmark-client-policy-20261007.json`, `benchmark-recovery-20261007.json`, `benchmark-startup-20261007.json`.

Profiling adds work. Nested CPU spans and overlapping stage times cannot be added to total device time. Detailed tracing added roughly 8% cost in a short normal scene; it does not explain the full loaded limit. Controlled output construction was small. Physical delivery remains near 30 FPS while preparation/processing falls under load.

### 2. Choose secondary settings and remove repeated settings

- [x] Add per-phase delivery evidence for each viewer/camera through the existing trace. Rates use full phase duration; gaps include phase boundaries. Older runs keep these fields unknown. One/three-viewer device coverage passed.
- [x] Run the whole pipeline with one to three viewers. Preview rate, size and JPEG quality trials are complete; the selected combination passed the full fixed workload. Keep 640x360 / 30 FPS / JPEG 72.
- [x] Measure recording and enrollment tradeoffs with that same workload. Keep 15-FPS events and 2-second enrollment retry; lower rates reduced useful work without meeting the primary target. The receipt retains the measured busy-phase benefit of 5-FPS recording.
- [x] Deploy and verify the shared preview policy. Startup and benchmark read rate, JPEG quality and size from production config. Live API and installed launcher checks passed; prior selected values are preserved.
- [x] Deploy and verify consolidated recording policy. All nine old device audit values are now selected in config and all 26 behavior values match the running recorder. The old environment reader and its two unused mutation commands are removed. Installed launcher, live settings and saved audit counters passed verification at `cc2717f`; the default whole workload passed with complete work and restored services. Research collection still needs declared settings/source provenance; ordinary deployment does not.

Use the existing run/report/compare commands. Add a setting-trial command only if it removes repeated work. Do not build another benchmark engine, generic plugin system or planner that sums isolated costs.

### 3. Review recording choices and storage use

The user renewed this requirement: assess the whole repo from the worker's needs, then provide those needs through the simplest owner tools. Recording allocation and both Passage review views are included.

- [x] Measure retained archive cost by background/event/audit and useful evidence. Archive, live low-light and sustained synthetic-event measurements are retained; their coverage limits remain explicit. Use existing manifests, recorder status, timing and review state; do not add another catalog database.
- [x] Review what to acquire: low-rate context, high-rate candidate interactions, model failures and independent negative controls. Keep acquisition independent of model predictions so missed crossings remain reviewable. Keep source geometry, frame clocks, paired pixels and anonymous observations; metadata alone cannot establish visual truth.
- [x] Choose retention from evidence value: active/reviewed/labeled evidence, passage interactions, named observations and recent context have different uses. Protect active sessions and valid review claims. Do not silently delete durable truth or change existing real-footage retention during a benchmark.
- [x] Reserve working space for ordinary operations and the complete benchmark. Current disk checks and one selected 3-GiB allowance keep cleanup above the unchanged 24-GiB floor; the full device check passed with saved evidence. Longer high-motion/event coverage remains useful validation, not a new deployment gate.
- [x] One collect command now preserves complete benchmark evidence on the laptop before releasing duplicate synthetic device media. No benchmark data belongs in the real archive.
- [x] Keep image and video review in one task with shared source frames, instructions and save rules. The owner implementation and real front-door packet builder passed 36 relevant checks.

### 4. Finish owner cleanup and integrated checks

- [x] Review remaining owner notes, commands, settings and tests. Remove unused callers and repeated defaults. Keep each decision with one owner.
- [x] Continue the test review by owner. The old config/default/retired-field checks and seven later weak/repeated checks are removed. Terminal attendance now checks redraw, current presence and unavailable evidence with shared cases; exposure reuse/fallback checks share one setup. All 135 affected backend/runtime/terminal checks passed, with one existing skip. Keep embedding order, source geometry and recovery checks. Remove layout, filename, source-text, selected-default and retired-behavior assertions. Combine cases for one rule. Do not replace clear small checks with a large mocked end-to-end test.
- [x] Run checks relevant to the final changes. Full local verification passed; the later service/report fix passed 112 checks, media cleanup passed 30 and removal of unused tracker options passed 62. Add further checks only for another change or unresolved failure.
- [x] Complete final deployment, compare actual deployed files, check live health and restore intended services. Deployment at `3c5936d` aligned 528/528 files; the clean fixed workload and later live health passed.
- [x] Commit and push useful results. Keep this plan while loaded 30 FPS remains open; remove it only when all remaining work is complete and current decisions live with their owners.

## Completed work

- Owner folders and live Jetson paths are migrated. Production owns stages and tests; Passage owns training/review/evaluation; classroom owns room control; UI has web and dashboard owners. Model builders stay with each stage.
- Retired broken calibration/doorway tools, repeated SSH helpers, RTMPose routes, old `profile`/`capacity` runners, summed-cost planning and fixed-workload gates. Removed about 6,400 lines of replaced benchmark code/settings/tests. Keep recorded replay and exact-row tracker comparisons because they answer different questions.
- Vercel workspace build inputs now retain every package file. The Git deployment for `d8cec91` reached READY. A future failure needs current evidence, not a repeated lockfile workaround.
- Recording, attendance recovery and review reuse `TimingIndex`; attendance owns journal/evidence merging and exact footage links. The dashboard route calls that owner.
- Manual identity corrections have one durable attendance-journal row per event. Recorder finalization no longer overwrites them. They survive footage retention. No current archived manifests needed conflicting correction reconciliation.
- Site-day handling uses campus `Asia/Phnom_Penh` across Python, SQLite and browser, including a client on another date.
- Recording archive now lives at `pipeline/production/recording/data`; readers and deployment protection moved together. Before/after file, inode, size and metadata checks passed. Root `output` is absent on laptop and Jetson.
- Tracker data, Passage training caches, old research evidence, camera validation data, review observations and derived caches stay with their owners. Canonical reviews preserved 1,255 files / 271,545,124 bytes after six expired claims were cleared. Audit: 260 sessions, zero invalid sessions, 12 already incomplete sessions. All 248 observation paths changed without label-field changes; 149 review tests passed.
- Historical owner moves preserved real footage and research evidence. Six old research links already lack footage; do not invent coverage. The continuation move receipt covers 1,665 later files/links, not the complete original tree. Historical text compression retained decompressed hashes. Distinct retired models remain available on the laptop or in retained archives.

## Agreed structure and experiments

Folders are rooms. Keep code, tests, tools, durable inputs, generated output and notes with the smallest owner that contains the change. Create folders only when they need contents. Keep `node_modules` and tool caches where their tools need them; ignore them in normal searches.

```text
pipeline/
  pipeline.md
  production/
    config.json
    engine.py
    cameras/ detection/ tracking/ pose/ recognition/
    recording/data/ attendance/ preview/ test/
  passage/
    passage.md
    training/ review/ benchmark/
jetson/
  jetson.md
  deploy/ hardware/ services/ benchmark/
classroom/
  classroom.md
  automation.py control.py tuya/ test/
backend/convex/
ui/
  web/
  dashboard/
    dashboard.md
    server/ client/ terminal/ desktop/
```

Put trials in `experiment/<question>/` under their smallest owner. A one-off and a large experiment use the same rule. One script is enough for a short trial. Add a short continuation note only when needed. Record the question, changed input, command, result and next action.

A model trial changes that run's selection. Save resolved settings. Do not change live settings for a trial or add a chain of override files. An implementation trial uses production call boundaries. Accepted code moves into its owner. Keep useful measurements and lessons; delete rejected/trial code and disposable output. Git keeps retired implementations. Do not create archive-code folders.

Generated files use their owner's `output/`; temporary files use that task's `output/tmp` and are cleared on success or failure. Store each large input once. Labels, observations, recordings and baselines are durable even if an old path contains `output`. Before moving data, update all readers/writers and deployment protection, verify content and references, then remove the unused old path.

## Benchmark contract

Target 30 FPS on each physical camera. Pause the pilot for performance measurement and restore its previous service state, including after failure. Use production code and real local recorder, dashboard, terminal and telemetry. Keep one model/camera owner. Do not force benchmark-only idle work or silently skip requested work.

The fixed scenario uses seed 20261007, 20 seconds of warmup, 30 seconds per phase and 100 ms resource samples:

| Phase | People/camera | Faces/camera | Enrollment images/request | Viewers |
| --- | ---: | ---: | ---: | ---: |
| Quiet | 0 | 0 | 0 | 1 |
| Normal | 4 | 2 | 0 | 1 |
| Enrollment only | 0 | 0 | 8 | 1 |
| Enrollment | 4 | 2 | 8 | 1 |
| Busy | 12 | 6 | 8 | 3 |
| Overload | 30 | 20 | 12 | 3 |
| Recovery | 2 | 1 | 0 | 1 |

Use moving seeded texture after real capture/decode. Run the selected models before supplying controlled boxes, landmarks and PAD results. Flat/black images can skip darkness checks or make compression too cheap. Synthetic load measures compute, not accuracy.

Use isolated identities, attendance and recordings. Do not write synthetic students to pilot data or operate classroom hardware. Run exposure calculations but simulate physical commands/readback. Keep every replaced, omitted and added cost visible.

Current omissions: cloud download/claim/watch, physical classroom commands, external Wi-Fi/Tailscale delivery, physical exposure-command I/O, on-demand screen streaming and separate engine service resource controls. The identity gallery is small and synthetic. Local viewers do not measure external delivery. Do not add isolated costs and call that a complete appliance result.

Save source/model hashes, resolved settings and origins, service state, actual work counts and time data. Report physical delivery, unique images, prepared/processed rates and frame age separately. Record CPU/process work, GPU total, memory, clocks, power, temperature, queue work, overlap, recording pairs/drops/gaps and preview delivery. GPU total does not identify an exact stage GPU percentage. Missing data stays unknown. Count completion within the requested phase; later enrollment completion cannot prove earlier capacity.

The recorder's free-space reserve stays at 24 GiB. Check space before pausing. A fixed run recently wrote about 495 MB including traces/videos. Keep useful copies and verify hashes before removing disposable synthetic device files. Do not lower the reserve or remove real footage. A benchmark can exit 2 for missing work after successfully restoring services; read summary, result and service state.

```powershell
.\dev.ps1 jetson benchmark run --output jetson/benchmark/output/<new-run>
.\dev.ps1 jetson benchmark collect <new-run>
.\dev.ps1 benchmark report jetson/benchmark/output/<saved-run>
.\dev.ps1 benchmark compare <reference-run> <candidate-run>
.\dev.ps1 jetson benchmark recover jetson/benchmark/output/<interrupted-run>
.\dev.ps1 jetson health
.\dev.ps1 test <changed-owner-tests> -q
```

Runs use deployed files. Sync changes first. Generated runs are ignored and do not arrive through Git. Laptop copies contain complete videos and raw traces. Older reference/diagnostic device traces were offloaded after decompressed and laptop hashes matched; their device summaries remain. `shared-policy-check` also uses its complete laptop evidence; its large device traces were offloaded. Check availability before comparing. Short runs check the runner; they are not a capacity baseline.

## Recording, attendance, documents and checks

Keep paired videos, frame samples, timing index, session manifest and durable attendance journal. They have different jobs. Catalog/calendar caches are derived. Do not add a metadata service, another catalog database, repeated correction files or another config chain.

Keep visible now, observed inside earlier, outside-only sightings, confirmed crossing, manual identity and unknown coverage distinct. Passage does not identify students; a face sighting does not prove an earlier arrival. Missing old facts remain unknown. Today's config must not fill historical gaps. Passage training/calibration uses synthetic data only; real recordings support review and evaluation.

Keep documents few, short and current. `pipeline.md` describes active stages; Passage, Jetson, cameras, classroom and dashboard own their detailed decisions. For each stage keep current behavior, reason, measured cost and limits, tested alternatives/rejection reasons, and one useful next question. Write `not measured` when needed. Separate untested ideas from failed trials. Link evidence instead of copying score tables. `AGENTS.md` holds only costly, actionable working facts.

Normal deployment reads the selected config, builds compatible artifacts, updates services and reports actual running state. It needs no shadow mode, approved model filename or benchmark promotion score. Keep checks for hardware, live correctness, protected data, buffer release, geometry, causal state, interrupted writes, attendance retention, service recovery and honest evaluation.

## Later work

- Dashboard redesign.
- Persistent occupancy from Passage, missed-event recovery and extra access rules.
- Simple classroom behavior: visible inside presence includes unknown/stationary people. After ten empty minutes send lights-off and explicit AC-off. On return turn on lights only. Do not infer AC state. Unavailable vision is unknown and pauses automation.
- Alternative codecs, deeper scheduler changes and old model/tracker reassessment when measured evidence shows a useful need.
