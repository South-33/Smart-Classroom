# Repo overhaul plan

Updated 2026-10-07. This is our one working plan. Continue it until the overhaul is complete. Then keep current decisions in the owner documents and remove this file.

Rough progress: **82%**. Most folder, tool and saved-data work is complete. The fixed benchmark now has a complete repeat. Loaded 30-FPS tuning, secondary-setting trials and final cleanup remain. This is an engineering estimate, not a test score.

## Start here

The user has authorized the overhaul, useful deletions, Jetson restarts, benchmark pauses, commits and pushes. Continue implementation. Use plain language, about 80% ASD-STE100. Ask in chat only when a missing decision changes behavior or scope. Do not use the question prompt or test planning HTML.

1. Read `AGENTS.md`. Check directory, branch, status and worktrees. Keep this checkout on `main`. Preserve other work.
2. Read **Current work** and **Next work**. Read the affected owner document before editing code.
3. Check files and recent commits. Another agent may have completed a task since this note. A commit name does not establish deployed files or running processes.
4. Finish a useful change. Check it, update this plan and the owner, then commit and push. Continue when the result is ready.
5. Before stopping, restore services, remove your temporary trials and state the exact next action here. Preserve real recordings, labels, saved observations, selected models and useful measurements.

Do not add a second plan or handoff document. Do not redesign the dashboard or add classroom behavior during this pass.

## Current work

- Full local verification passed on 2026-10-07: Python, backend types, both UI builds and the native shell. Later benchmark checks passed: 20 tests. The shared preview-selection and remote checks passed: 56 tests. Pose and tracking checks passed: 33 tests. Eight terminal checks passed after removing one color-only assertion.
- Full deployment passed at `93fc6aa`: 511/511 source files aligned and selected model engines already current. Live API reports preview 30 FPS / JPEG 72 from the shared config. Retired preview flags and device keys are absent. Health passed after startup: all five services active, zero automatic restarts, both quiet cameras processing about 30 FPS.
- `fixed-scenario-reference03` and `fixed-scenario-repeat01` both completed the default scenario. Each completed 96/96 enrollment images, had no recording or trace drops, stopped both clients cleanly and restored all five services. Actual Passage inference counts advanced in every phase.
- Both runs used the same production, model, config, scenario and installed client settings. Only `jetson/benchmark/report.py` changed between their source records. This postprocessing change separated physical capture from prepared frames. Read both runs with the current reader; do not treat the first run's old summary label as physical capture.
- The largest phase mean processed-rate difference was 2.01%. This pair is now the engineering reference for this declared workload. It is not a confidence interval or proof of loaded 30 FPS. See `jetson/receipts/benchmark-repeat-20261007.json` and `benchmark-fixed-scenario-20261007.json`.
- Mean processed FPS per camera: about 29 quiet, 17.7ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â€šÂ¬Ã…â€œ17.9 normal, 10.8ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â€šÂ¬Ã…â€œ11.1 busy and 5.7 overload. Physical cameras deliver about 30 FPS. The loaded target remains unmet. GPU load falls as crowded-scene CPU work grows.
- Complete laptop copies of both runs passed SHA-256 checks: 63 files each. Their synthetic device videos were removed only after verification. Closed device traces were gzip-compressed with decompressed SHA-256 checks: 58 files reclaimed about 835 MB. Reports can read plain or compressed traces. Device summaries and recovery state remain plain files; complete videos remain on the laptop.
- Unused historical model alternatives were preserved on the laptop at `pipeline/production/output/human_stack/models`: all 71 files passed SHA-256. Removing only their unused device model/archive copies reclaimed about 341 MB. Selected production models are untouched. Device receipt: `jetson/deploy/output/retired-model-offload-20261007.json`.
- Latest health passed after the repeat: all five services active, zero automatic restarts, about 30 quiet processed FPS per camera, fresh recorder and telemetry. Inside vision is unavailable due to low light. Do not describe unavailable vision as an empty room.

- The pose-matching trial is accepted. Its complete default run, `pose-matching-check`, finished 96/96 enrollment images and 954 recorded pairs with no drops, clean clients and restored services. All 63 laptop files passed SHA-256. Device synthetic videos were removed after verification; traces remain compressed. See `jetson/receipts/benchmark-pose-matching-20261007.json`. Local/device trial code and empty trial folders are removed.
- The report now checks actual Passage inference progress in each phase, using existing saved status. Submission counts alone cannot establish model execution. Both reference runs and the candidate pass that check.

- `viewer-delivery-check` verified per-viewer frame counts, FPS, bytes, phase-boundary gaps and source age using the existing trace. It completed every required task with 60/60 enrollment images, 670 recorded pairs, zero trace/recording drops and clean restored clients. All 51 laptop files passed SHA-256; synthetic device videos were removed after verification and traces are compressed. See `jetson/receipts/benchmark-viewer-delivery-20261007.json`. It used 20-second phases and 10-second warmup, so it is a diagnostic, not the fixed reference.
- Preview rate and JPEG quality now join size in the local production config. Server startup and benchmark clients use the same reader. Selected values stay at the device's existing 30 FPS / JPEG 72. Two old CLI flags and two device preview variables are removed; installation clears only those retired keys. Full local verification, deployment and the live API check passed. `preview-policy-check` used 20-second phases: all 60 enrollment images completed, but the busy request crossed into overload. Coverage correctly fails that phase; this is not a complete capacity run. Every required viewer delivered frames and all services were restored. All 45 laptop files passed SHA-256; 10 synthetic device videos were removed after verification and closed traces were compressed. See `jetson/receipts/benchmark-preview-policy-20261007.json`. Use the default 30-second phases for the next complete check.

- Recording policy consolidation is implemented locally. All 26 behavior values match the live recorder, including its nine old audit overrides and paused interval. Startup and the benchmark now read only the production config; two unused audit mutation commands are removed (about 500 lines). Research schedules, counters and saved contracts remain. All 164 recording/benchmark checks passed. Deployment passed at `cc2717f`: 512/512 files. The running recorder preserves every behavior value and saved audit counter; its process and launcher load no retired environment; the unused file is removed. See `jetson/receipts/recording-policy-20261007.json`. The default whole-workload check passed: `shared-policy-check`, 96/96 enrollment images, 952 recording pairs, no drops, every viewer and Passage phase completed, clean clients and restored services. All 63 laptop files passed SHA-256; synthetic device videos were removed and traces/sidecars compressed. See `jetson/receipts/benchmark-shared-policy-20261007.json`.

**Next action:** finish the owner-local face-geometry trial in `pipeline/production/recognition/experiment/face-geometry`. It removes redundant point copies/normalization; 2,400 exact-output comparisons passed on Jetson and isolated geometry CPU cost fell from about 0.252 to 0.210 ms/call. Production is unchanged. Use `shared-policy-check` as the current-policy reference for a complete candidate workload before accepting code. Preserve enough disk space above the 24-GiB reserve first; verified laptop raw copies may replace duplicate synthetic device evidence, never real recordings. Then run secondary-setting trials and finish owner cleanup.

## Worker and manager review

A worker needs a useful action, clear inputs and trustworthy results. A manager should provide these through the existing owner, with fewer settings, copies and commands. Apply this review to each remaining change:

| Worker needs | Simplest way to provide it | Current action |
| --- | --- | --- |
| Change a model once | One production selection and its stage builder; no approved-name list | Complete; preserve compatible model changes |
| Try an idea safely | An owner-local trial using production calls and existing inputs | Pose trial integrated and removed; use the same rule for the next trial |
| Measure the whole device | One runner calls production and real clients | Fixed repeat and per-viewer delivery check complete |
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

### 3. Finish owner cleanup and integrated checks

- [ ] Review remaining owner notes, commands, settings and tests. Remove unused callers and repeated defaults. Keep each decision with one owner.
- [ ] Keep tests that catch useful failures. The old default-value/retired-field config test is removed; 102 runtime/entrypoint checks passed with one existing skip. Remove layout, filename, source-text, selected-default and retired-behavior assertions. Combine cases for one rule. Do not replace clear small checks with a large mocked end-to-end test.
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
.\dev.ps1 benchmark report jetson/benchmark/output/<saved-run>
.\dev.ps1 benchmark compare <reference-run> <candidate-run>
.\dev.ps1 jetson benchmark recover jetson/benchmark/output/<interrupted-run>
.\dev.ps1 jetson health
.\dev.ps1 test <changed-owner-tests> -q
```

Runs use deployed files. Sync changes first. Generated runs are ignored and do not arrive through Git. Laptop copies contain complete videos and raw traces. Older reference/diagnostic device traces were offloaded after decompressed and laptop hashes matched; their device summaries remain. `shared-policy-check` still retains compressed device traces/sidecars. Check availability before comparing. Short runs check the runner; they are not a capacity baseline.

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
