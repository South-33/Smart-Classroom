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

- The fixed reference and unchanged repeat are complete. Both finished 96/96 enrollment images, all Passage phases, recording and viewers, with no trace/recording drops and restored services. Their largest phase mean FPS difference was 2.01%. See `jetson/receipts/benchmark-repeat-20261007.json`. This is an engineering reference, not a confidence interval.
- Pose matching is accepted: exact outputs in 1,800 cases, about 5% overload improvement in the complete workload. See `jetson/receipts/benchmark-pose-matching-20261007.json`.
- The unused AdaFace batch environment override is removed. The production owner keeps its measured four-crop Jetson limit; warmup, enrollment and benchmarks already read that same embedder. The live engine and remote service had no override. All 142 affected backend/runtime/enrollment checks passed, with one existing skip. No speed improvement is claimed from this cleanup.
- Preview and recording now read one production config. Retired device selectors and unused audit commands are removed. Recording kept all 26 behavior values and saved audit counters. Deployment at `cc2717f` aligned 512/512 files. See `jetson/receipts/recording-policy-20261007.json`.
- `shared-policy-check` is the complete current-policy reference: 96/96 enrollment images, 952 written pairs, no recording/trace drops, every requested viewer and Passage phase, clean client exits and restored services. Mean processed FPS was about 17.7 normal, 11.1 busy and 6.1 overload per camera. See `jetson/receipts/benchmark-shared-policy-20261007.json`. The short `preview-policy-check` has incomplete busy enrollment coverage and is only a diagnostic.
- Face geometry is accepted: 2,400 exact-output comparisons and isolated Jetson CPU time about 0.252 to 0.210 ms/call. The complete `face-geometry-check` changed only that production file, finished 96/96 enrollment images and 965 written pairs, with no recording/trace drops and restored services. Small FPS changes do not establish a throughput gain. Client failure counters, including two preview timeouts, remain visible. See `jetson/receipts/benchmark-face-geometry-20261007.json`.
- Complete laptop reference/candidate files remain under `jetson/benchmark/output`. Older duplicate device traces were offloaded only after laptop and decompressed hashes matched; device summaries remain. Collection verifies every file before release. Later retries check source evidence and allow the two reports to be rebuilt; the real command accepted regenerated reports and rejected changed source evidence. Real recordings are untouched. Seventy-one old model alternatives remain preserved on the laptop. Four selected model sources are also verified there; only identical retired device copies were removed.
- Latest health passed: all five services active, zero automatic restarts, about 30 quiet processed FPS per camera. Inside vision is unavailable in low light; this is not an empty room. Loaded 30 FPS remains unmet.

- Preview rate and quality trials both passed the complete default workload, each with 96/96 enrollment images, every requested viewer and Passage phase, no recording/trace drops, and restored services. All 63 files of each run passed SHA-256 on the laptop before duplicate device media were released. Both trial configs are removed. Keep live preview at 30 FPS / JPEG 72: neither trial establishes a loaded processing gain. The 15-FPS cap saves quiet CPU/bandwidth; JPEG 50 saves about 35% synthetic bandwidth. Real-frame readability and external delivery remain separate questions. See `jetson/receipts/benchmark-preview-rate-20261007.json` and `benchmark-preview-quality-20261008.json`.
- Passage video and images now share one review task, source clock, labels and instructions in the Passage owner. The Windows front door calls its packet builder. Video packets provide the image command; image pages provide the video path. All 36 relevant review/CLI checks passed. Six weak tests were removed; 103 runtime/tracker/telemetry checks and 76 automatic-recording checks passed, with one existing skip. Full local verification passed before these later targeted edits.
- Read-only archive measurement found about 165 GiB of closed recordings, 93% video. Retained background from the last 24 hours occupies about 22 GiB. Historical background averages about 20.8 MiB per recorded minute, events 83.3 MiB/minute. These are retained mixed-scene measurements, not a current live write-rate guarantee. See `jetson/receipts/recording-storage-20261008.json`. Recording settings and real evidence were not changed by this measurement.

- Recording codec trials are complete; trial code and frame images are removed. Keep MPEG-4 Q3. H.264 ultrafast CRF28 reduced isolated current-size event CPU about 16%, but paired bytes were about equal and small-person regions had more pixel error. Both codecs recovered matching camera/sample/timing prefixes at 2 and 15 FPS; H.264 lost more unfinished frames in the 2-FPS termination check. There is no native quality or complete device throughput claim. The first 480x270 audit sample is excluded from current-size claims. See `jetson/receipts/recording-codec-20261008.json`.
- Two complete 960x540 reference sessions now have stable laptop copies under `pipeline/production/recording/data`; all 12 files passed SHA-256 and match the measured source video hashes. Exact paths and file hashes are in the codec receipt. These are durable data. The two raw measurement files remain under the recording owner's `output`; source videos, timing, samples and manifests are preserved. Real device recordings and policy are unchanged.

Recording working space is deployed and verified. Current disk checks, early worker wakeup and one working allowance replace the stale cleanup result. The 24-GiB floor stays; cleanup starts at 25.5 GiB and refills to 27 GiB. Normal retention refilled to about 27 GiB in 3.9 seconds. `recording-space-check` passed the unchanged full workload: 96/96 enrollment images, 953 written pairs, zero recording/trace drops, every requested viewer and Passage phase, clean client exits and restored services. All 63 files passed SHA-256 on the laptop before duplicate synthetic device media were released. See `jetson/receipts/recording-working-space-20261008.json`. All 171 affected checks passed. Keep the encoder and acquisition rates unchanged. Recorder deployment now follows its owner folder and checks source hashes; a real `policy.py` deployment preserved the engine and audit schedule.

**Next action:** use the latest complete run and prior CPU receipts to choose the next production work to remove. Start with stage CPU, face-crop rejection/call counts, preparation and exposure fallbacks. Preserve source-frame geometry and scheduling. Test one change through production calls, then run the unchanged complete scenario. Do not treat a faster isolated function, lower preview bytes or removed benchmark overhead as production throughput. Models and source inputs must be recorded. `recording-space-check` is the current policy reference; the unchanged-repeat evidence remains separate.

**Storage work still open:** review longer high-motion/event coverage and useful acquisition. A 15.5-minute archive window wrote about 24.4 MiB/minute with background at both endpoints, zero writer drops and a five-second periodic cleanup. This is one low-light scene, not a peak guarantee. Working room is now verified; benchmark startup leaves its estimated output above the early cleanup trigger. Keep acquisition independent of Passage predictions, recent low-rate context and candidate interactions, and protect durable review evidence. Do not lower the reserve or add another catalog/quota system. Image/video review and attendance keep their source-frame and missing-evidence rules.

The working-space fix at `83187b0` is pushed and deployed: 521/521 payload files aligned. Health after the complete benchmark passed with all five services active, zero automatic restarts and about 30 quiet processed FPS per camera. Follow-up evidence and the recorder-command cleanup are checked; its source hash, unchanged engine and persisted audit schedule passed on the device. Use Git status/log and `jetson alignment` for the latest checkpoint rather than treating the quoted measurement commit as the newest state. The other detached worktree remains untouched.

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
- [ ] Review what to acquire: low-rate context, high-rate candidate interactions, model failures and independent negative controls. Keep acquisition independent of model predictions so missed crossings remain reviewable. Keep source geometry, frame clocks, paired pixels and anonymous observations; metadata alone cannot establish visual truth.
- [ ] Choose retention from evidence value: active/reviewed/labeled evidence, passage interactions, named observations and recent context have different uses. Protect active sessions and valid review claims. Do not silently delete durable truth or change existing real-footage retention during a benchmark.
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
