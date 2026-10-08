# Repo overhaul plan

Updated 2026-10-08. This is our one working plan. Continue it until the overhaul is complete. Then keep current decisions in the owner documents and remove this file.

Rough progress: **86%**. Most folder, tool and saved-data work is complete. The fixed benchmark has a complete repeat, preview trials are measured, and recording working space is verified. Loaded 30-FPS tuning, acquisition/longer storage checks and final cleanup remain. This is an engineering estimate, not a test score.

## Start here

The user has authorized the overhaul, useful deletions, Jetson restarts, benchmark pauses, commits and pushes. Continue implementation. Use plain language, about 80% ASD-STE100. Ask in chat only when a missing decision changes behavior or scope. Do not use the question prompt or test planning HTML.

1. Read `AGENTS.md`. Check directory, branch, status and worktrees. Keep this checkout on `main`. Preserve other work.
2. Read **Current work** and **Next work**. Read the affected owner document before editing code.
3. Check files and recent commits. Another agent may have completed a task since this note. A commit name does not establish deployed files or running processes.
4. Finish a useful change. Check it, update this plan and the owner, then commit and push. Continue when the result is ready.
5. Before stopping, restore services, remove your temporary trials and state the exact next action here. Preserve real recordings, labels, saved observations, selected models and useful measurements.

Do not add a second plan or handoff document. Do not redesign the dashboard or add classroom behavior during this pass.

## Current work

- **Latest complete check:** `jetson/benchmark/output/process-sampling-check` finished 96/96 enrollment images, every requested viewer and Passage phase, 960 written pairs, zero recording/trace drops, clean client exits and restored services. Mean processed FPS per camera remains about 17.9 normal, 11.2 busy and 6.2 overload. The preceding `owner-cleanup-check` also completed all work. All 63 files of each run passed laptop SHA-256 checks before duplicate device media were released. See `jetson/receipts/benchmark-owner-cleanup-20261008.json`. No throughput gain is claimed. The separate unchanged reference/repeat differs by at most 2.01%; see `benchmark-repeat-20261007.json`.
- **Accepted runtime work:** pose matching preserved 1,800 exact outputs and improved full-workload overload about 5%; face geometry preserved 2,400 exact outputs and reduced isolated CPU cost, without an established throughput gain. See `benchmark-pose-matching-20261007.json` and `benchmark-face-geometry-20261007.json`. TrackTrack remains selected. The unused AdaFace batch environment override is removed; the production owner retains its measured four-crop Jetson limit, already shared with warmup, enrollment and benchmarks.
- **Measurement and tools:** process CPU now waits for a full interval and uses the actual read time. The old first warmup sample reached 4,000% of one core; the corrected run starts unknown, then measured 70.31%, with a maximum of 118.55%. Do not use the old first sample for process cost. Total device load and thread CPU are separate measurements. Collection verifies every byte before release; later retries allow the two reports to be rebuilt while checking all source evidence. The real command accepted rebuilt reports and rejected changed source bytes. Twenty-seven benchmark/soak checks passed; repeated dynamic test imports are removed.
- **Selected secondary work:** preview and recording read one production config. Keep preview at 30 FPS / JPEG 72 and recording at MPEG-4 Q3 with current acquisition rates. Complete 15-FPS and JPEG-50 trials saved CPU/bandwidth but did not establish loaded processing gains. H.264 ultrafast CRF28 saved isolated encoder CPU, with similar bytes, more regional pixel error and worse interrupted low-rate prefixes. Trial code/configs/images are removed. See `benchmark-preview-rate-20261007.json`, `benchmark-preview-quality-20261008.json` and `recording-codec-20261008.json`.
- **Recording space and durable inputs:** the 24-GiB floor stays. Current disk checks and a 3-GiB working allowance start cleanup at 25.5 GiB and refill to 27 GiB. The complete device workload passed; see `recording-working-space-20261008.json`. Retired device selectors/audit commands are removed; all 26 behavior values and saved counters were preserved (`recording-policy-20261007.json`). Recorder deployment follows its owner and checks source hashes. Two complete 960x540 reference sessions are durable laptop data under `pipeline/production/recording/data`; all 12 files matched their source hashes. Their paths are in the codec receipt. Seventy-one old model alternatives and four selected sources remain verified on the laptop. Do not clear durable inputs as trial output.
- **Review and checks:** Passage video/images share one task, clock, label store and instructions. The Windows command uses that owner packet builder; 36 relevant checks passed. Seven later weak/default checks are removed. Repeated attendance and exposure cases share setups; 135 affected backend/runtime/terminal checks and 142 backend/runtime/enrollment checks passed, each with one existing skip. Recording checks remain focused on geometry, retention and interrupted writes. Full local verification passed before the later targeted edits.

**Next action:** the full `python-handoff-check` is running with a 1-ms Python thread interval; keep or remove it only after collection and comparison. The OpenCV one-worker trial preserved pixels and saved isolated CPU but reduced full-workload FPS; it is rejected and removed. See `benchmark-opencv-workers-20261008.json`. Then complete preview-size, recording/enrollment and longer storage checks. Continue the owner/test review. Prior investigation: remove repeated production work. Read `pipeline/pipeline.md`, `pipeline/production/tracking/tracker.py` and `pipeline/production/detection/prepare.py`. Use the latest complete run for stage cost and the earlier CPU receipt for candidate locations. In `owner-cleanup-check`, tracking CPU per camera call was about 3.3 / 6.7 / 14.2 ms in normal/busy/overload; input preparation was about 4.4 ms per camera. Exposure CPU grew from about 0.8 to 6.0 ms per camera. These spans can overlap or contain other work; do not sum them into device cost. TrackTrack's implementation is in the installed Ultralytics dependency; start with repeated repo-side work, including per-row coordinate restoration. Measure one owner-local trial using production calls and exact source-frame geometry, then run the unchanged full scenario if it earns integration. Record source/model hashes. Do not infer failed geometry from a rejected crop or skipped recognition; keep the current-frame exposure fallback until a trial proves equivalence. Do not call isolated speed, reduced preview bytes or corrected sampling a production throughput gain.

**Storage work still open:** acquisition roles and retention priorities are now documented with recording. Saved canonical reviews protect their source footage, including deferred cases and unreadable state; empty drafts do not pin pixels. Review longer high-motion/event coverage. Retained archive measurements were about 165 GiB, 93% video; historical background/event cost was about 20.8/83.3 MiB per recorded minute (`recording-storage-20261008.json`). A 15.5-minute low-light window wrote about 24.4 MiB/minute with zero writer drops; this is not a peak guarantee. Keep recent low-rate context, candidate interactions and acquisition independent of Passage predictions. Protect active/reviewed/labeled evidence. Benchmark startup leaves its output estimate above the early cleanup trigger. Do not lower the reserve or add a separate catalog/quota system.

**Device and checkout:** deployment at `42eca33` aligned 521/521 files. The later sampler trial synced only `jetson/benchmark/run.py`, checked its actual hash and restored services after the full run. Check Git status/log and `jetson alignment` for the latest committed deployment. Quiet live operation has reached about 30 FPS per camera; low-light unavailable vision is unknown occupancy. Loaded 30 FPS remains unmet. The other detached worktree is not ours to remove.

## Worker and manager review

A worker needs a useful action, clear inputs and trustworthy results. A manager should provide these through the existing owner, with fewer settings, copies and commands. Apply this review to each remaining change:

| Worker needs | Simplest way to provide it | Current action |
| --- | --- | --- |
| Change a model once | One production selection and its stage builder; no approved-name list | Complete; preserve compatible model changes |
| Try an idea safely | An owner-local trial using production calls and existing inputs | Accepted pose/face code integrated; completed trial code removed |
| Measure the whole device | One runner calls production and real clients | Fixed repeat and per-viewer delivery check complete |
| Keep benchmark evidence and free device space | One collect command copies, verifies every file, then releases duplicate synthetic media | Complete; real run and retry passed |
| Explain a comparison | Saved settings, hashes, actual work and time graphs | Comparison now names changed source/model files |
| Change preview or recording behavior once | One selected policy shared by startup and benchmark | Both readers verified live and complete workload passed |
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
- [ ] Use CPU/stage evidence to reduce tracking, face geometry, exposure or preparation work. Keep behavior and source-frame geometry. Do not copy the pipeline loop into another runner.

Useful prior receipts under `jetson/receipts`: `benchmark-cpu-20261007.json`, `benchmark-pose-reuse-20261007.json`, `benchmark-tracing-overhead-20261007.json`, `benchmark-client-policy-20261007.json`, `benchmark-recovery-20261007.json`, `benchmark-startup-20261007.json`.

Profiling adds work. Nested CPU spans and overlapping stage times cannot be added to total device time. Detailed tracing added roughly 8% cost in a short normal scene; it does not explain the full loaded limit. Controlled output construction was small. Physical delivery remains near 30 FPS while preparation/processing falls under load.

### 2. Choose secondary settings and remove repeated settings

- [x] Add per-phase delivery evidence for each viewer/camera through the existing trace. Rates use full phase duration; gaps include phase boundaries. Older runs keep these fields unknown. One/three-viewer device coverage passed.
- [ ] Run the whole pipeline with one to three viewers. Vary preview rate, size and JPEG quality one useful setting at a time, then check the combined choice.
- [ ] Measure recording and enrollment tradeoffs with that same workload. Secondary work can reduce its rate, but must remain useful.
- [x] Deploy and verify the shared preview policy. Startup and benchmark read rate, JPEG quality and size from production config. Live API and installed launcher checks passed; prior selected values are preserved.
- [x] Deploy and verify consolidated recording policy. All nine old device audit values are now selected in config and all 26 behavior values match the running recorder. The old environment reader and its two unused mutation commands are removed. Installed launcher, live settings and saved audit counters passed verification at `cc2717f`; the default whole workload passed with complete work and restored services. Research collection still needs declared settings/source provenance; ordinary deployment does not.

Use the existing run/report/compare commands. Add a setting-trial command only if it removes repeated work. Do not build another benchmark engine, generic plugin system or planner that sums isolated costs.

### 3. Review recording choices and storage use

The user renewed this requirement: assess the whole repo from the worker's needs, then provide those needs through the simplest owner tools. Recording allocation and both Passage review views are included.

- [x] Measure retained archive cost by background/event/audit and useful evidence. The first read-only snapshot is saved; exact live write rate still needs time-based counters. Use existing manifests, recorder status, timing and review state; do not add another catalog database.
- [x] Review what to acquire: low-rate context, high-rate candidate interactions, model failures and independent negative controls. Keep acquisition independent of model predictions so missed crossings remain reviewable. Keep source geometry, frame clocks, paired pixels and anonymous observations; metadata alone cannot establish visual truth.
- [x] Choose retention from evidence value: active/reviewed/labeled evidence, passage interactions, named observations and recent context have different uses. Protect active sessions and valid review claims. Do not silently delete durable truth or change existing real-footage retention during a benchmark.
- [x] Reserve working space for ordinary operations and the complete benchmark. Current disk checks and one selected 3-GiB allowance keep cleanup above the unchanged 24-GiB floor; the full device check passed with saved evidence. Longer high-motion/event coverage remains useful validation, not a new deployment gate.
- [x] One collect command now preserves complete benchmark evidence on the laptop before releasing duplicate synthetic device media. No benchmark data belongs in the real archive.
- [x] Keep image and video review in one task with shared source frames, instructions and save rules. The owner implementation and real front-door packet builder passed 36 relevant checks.

### 4. Finish owner cleanup and integrated checks

- [ ] Review remaining owner notes, commands, settings and tests. Remove unused callers and repeated defaults. Keep each decision with one owner.
- [ ] Continue the test review by owner. The old config/default/retired-field checks and seven later weak/repeated checks are removed. Terminal attendance now checks redraw, current presence and unavailable evidence with shared cases; exposure reuse/fallback checks share one setup. All 135 affected backend/runtime/terminal checks passed, with one existing skip. Keep embedding order, source geometry and recovery checks. Remove layout, filename, source-text, selected-default and retired-behavior assertions. Combine cases for one rule. Do not replace clear small checks with a large mocked end-to-end test.
- [ ] Run checks relevant to the final changes. Run broad integration checks when shared interfaces or packaging change.
- [ ] Complete final deployment, compare actual deployed files, check live health and restore intended services.
- [ ] Commit and push useful results. Remove the plan only after all remaining work is complete and current decisions live with their owners.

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
