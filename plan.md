# Repo overhaul plan

Updated 2026-10-07. This is our one working plan. Keep it until the overhaul is complete. Then put current decisions in their owner documents and remove this file.

Rough overall progress: **80%**. Structure, tool retirement, recording/attendance ownership and saved-data moves are mostly complete. A repeatable fixed benchmark, loaded 30-FPS tuning, secondary-setting sweeps and final config/deployment cleanup remain. This is an engineering estimate, not a test pass rate or a measured completion score.

## Start here when taking over

Continue the implementation. Do not start a new planning pass. The user has authorized the overhaul, useful deletions, Jetson restarts, benchmark pauses, commits and pushes. Use plain language, about 80% ASD-STE100. Ask in chat only when a missing decision changes behavior or scope.

1. Read `AGENTS.md`. Check the directory, branch, status and worktrees. Keep this checkout on `main` and preserve unrelated changes.
2. Read **Current state** and **Next work** below. Read the affected owner document before editing its code.
3. Inspect current files and recent Git commits. Another agent may have finished a listed task after this note was written. Use measurements and deployed file hashes, not assumptions from a commit name.
4. Continue the first unfinished task. Finish a useful change, check it, update this plan and its owner, then commit and push. Continue to the next task when the result is ready.
5. Before stopping, restore services, remove your disposable trials, and record the exact remaining problem here. Keep useful measurements and all durable recordings, labels and observations.

Do not add another plan or handoff document. This file is the shared handoff. Do not redesign the dashboard or implement new classroom behavior during this pass.

### Current work to resume

- Full local verification passed on 2026-10-07, including Python, backend types, both UI builds and the native shell.
- Complete deployment passed at `ab4755c`; the latest full source sync/alignment passed at `ce56696`: 508/508 files matched. Final health passed with all five services active, zero automatic restarts and about 30.5 quiet processed FPS per camera. Inside vision remains unavailable due to low light; keep that explicit. The current report reader is deployed. The earlier mixed-source `service-policy-check02` is historical evidence only.
- Real interrupted-run recovery and fresh-camera warmup passed on the device. `fixed-scenario-reference03` completed the default scenario with full coverage: 96/96 enrollment images, 943 written frame pairs, zero recording/trace drops, clean client exits and all services restored. All 63 copied files passed SHA-256; complete synthetic videos stay on the laptop and their verified device copies were removed. See `jetson/receipts/benchmark-fixed-scenario-20261007.json`. Repeat before accepting a reference. Failed `reference01` had a camera-B startup delay; `reference02` was stopped for disk headroom.
- Device and laptop root `output` are absent. Historical device files now live with their owners; the move kept real footage and saved evidence. Six old Passage research links already lack retained footage; do not invent that coverage. Move and compression receipts stay under device `jetson/deploy/output`. After verifying decompressed hashes, 144 additional historical text files freed about 612 MB. Real footage, current reviews and selected models remain intact; keep the recording reserve.
- Commit each useful result and update this section before stopping. A source commit alone does not prove which files or service processes are deployed.

Next action: make room for a second fixed run without touching real footage or lowering the reserve. Keep `reference03` on the laptop as the provisional comparison source. Repeat with the same measured production, model, config and scenario bytes, check workload coverage and freshness, then use the result to choose the next CPU/preparation trial. Do not restart planning or redesign the dashboard.

### Evidence and commands

- The latest completed diagnostic is `jetson/benchmark/output/complete-payload-check`: all required work executed, including enrollment in the combined face phases, attendance queries, recording and preview. Both clients exited with code 0; all five pilot services restored. Its 45-file laptop copy passed SHA-256 checks.
- `jetson/receipts/benchmark-complete-payload-20261007.json` keeps the result and its limits. It completed all 60 requested enrollment images. Mean processed FPS per camera was about 29 quiet, 18 normal, 11.2 busy and 5.8 overload. Complete workload coverage does not mean the 30-FPS target was met.
- That run used 20-second phases and 10-second warmup. It is a diagnostic, not the fixed baseline. `fixed-scenario-reference01` used the unchanged 30-second phases and 20-second warmup, but failed camera-B coverage during the quiet phase. Keep its failure visible; it cannot become the reference.
- `benchmark-client-policy-20261007.json` verifies installed recorder/remote resource controls and clean shutdown. `benchmark-recovery-20261007.json` verifies real controller-SIGKILL recovery. Both are under `jetson/receipts`.
- The benchmark still omits separate engine systemd controls, physical exposure-command I/O, cloud transport, physical classroom commands and external network delivery. These limits and benchmark-added work stay visible in every report.
- `benchmark-cpu-20261007.json` and `benchmark-pose-reuse-20261007.json` identify tracking, face geometry and exposure metering as main-thread costs. The first same-frame geometry reuse reduced duplicated solves. Profiling adds work; use its call counts and relative costs, not its FPS. Nested CPU and overlapping stage totals cannot be added.
- `benchmark-tracing-overhead-20261007.json` measured roughly an 8% tracing penalty in a short normal scene. Tracing is material but does not explain the full throughput limit. Preserve time evidence while separating measurement overhead from runtime cost.
- The first complete fixed run is `fixed-scenario-reference03`, with mean processed rates about 17.9 normal, 11.1 busy and 5.7 overload per camera. Physical delivery stays near 30 FPS. Its receipt uses the corrected report reader on raw saved samples; the original device summary still uses the old prepared-rate capture label. Do not reuse that label as a physical camera rate.
- Older `full-device-benchmark-20261007.json` retains incomplete enrollment diagnostics. Keep those failures as historical evidence; they do not describe the latest completed run.
- A benchmark exits with code 2 for incomplete coverage. The SSH helper reports that as an error even when services restored. Read `summary.json`, `result.json` and `services.json` to identify the failure.
- Generated runs are ignored and do not arrive through Git. Check laptop/device availability before using a saved run. Performance runs pause the pilot; restore its prior state after errors or interruption.

```powershell
git status --short
git log -6 --oneline
.\dev.ps1 benchmark report jetson/benchmark/output/full-workload-progress-check
.\dev.ps1 jetson benchmark run
.\dev.ps1 jetson benchmark recover jetson/benchmark/output/<interrupted-run>
.\dev.ps1 jetson health
.\dev.ps1 test <changed-owner-tests> -q
```

`dev.ps1 jetson benchmark run` executes files already on the Jetson. Sync changed files first. Use `dev.ps1 jetson sync -Only 'path1,path2'` for a narrow trial. A full deployment checks its complete payload. Reports use saved measurements and do not run models again.

Disk space is close to the selected recording reserve. The runner checks it before pausing services. Copy useful synthetic runs to the laptop, verify the copy, then remove only your disposable synthetic videos from the Jetson. Keep their measurements. Do not lower the reserve or remove real footage to make a benchmark pass.

## Current state

The main folder moves are complete. The Jetson runs the new paths. The benchmark is still in progress. Do not call the overhaul complete or claim that both cameras meet 30 FPS under full load yet.

Completed:

- Production code, tests and selected settings live under `pipeline/production`.
- Passage owns its training, review, labels and model evaluation under `pipeline/passage`.
- Classroom code and tests live under `classroom`.
- The hosted web app lives under `ui/web`. Dashboard code, its server, terminal and desktop wrapper live under `ui/dashboard`.
- Jetson tools call the model builders owned by each pipeline stage.
- Removed the extra checks that fixed model filenames and settings. A compatible model change uses the selected config.
- Recording settings come from the production config. Existing device overrides are still read and their source is reported. Installation no longer rewrites recording numbers.
- Removed unused tools, unused RTMPose code, repeated SSH commands, and tests that only checked source text, selected defaults or layout.
- Engine-only deployment accepts runtime files by owner folder. It no longer needs a second filename list updated whenever a module or Passage model changes.
- Fixed the first deployment after the moves. The selected model sources were compared byte for byte before removing their duplicate old copies.
- The integrated project check passed. The last full deploy matched all 497 expected files. All five Jetson services were active. A health snapshot showed about 30.5 FPS per camera. This was a quiet live check, not a full-load benchmark.
- All 248 saved Passage sessions passed the source and label audit after their tools moved. Saved labels and observations remain intact.
- Fixed Vercel's frozen install by keeping every workspace package file in its build input. The Git deployment for `d8cec91` completed with status READY.

In progress:

- One benchmark runner that uses the production engine and real clients.
- Time graphs, executed-work counts, saved-run comparison and recovery after an interrupted benchmark.
- Jetson checks confirmed service restoration, recording, preview and about 100 ms median sampling. The service order, inherited clock settings and compact pose export are corrected. Reports use actual saved recording timing and retain every stage call for time graphs.
- Fixed a busy-scene CPU reserve that did not recover when pose stopped running. A bounded one-item progress rule now lets enrollment finish when no camera frame or live face work is waiting. Combined face phases still block enrollment and miss the processed-FPS target. These runs are not accepted baselines.
- Pipeline notes now describe each active stage with its current implementation, reason, measured evidence, other attempts and next question. Detailed dashboard behavior lives with `ui/dashboard`.
- Review the remaining recording and attendance code, settings, tests and output paths.
- Recording review and attendance recovery now reuse one `TimingIndex` sample-time lookup per file. Viewer caching preserves source-frame seeking, ties and truncated-video handling. All 143 recording checks passed. No saved-data format changed.
- `attendance/store.py:read_attendance_day` now owns evidence merging and exact footage links. The dashboard route calls it. The attendance and remote-server checks passed: 24 tests, including journal history without footage and explicit source failure.
- Removed the replaced `profile` and `capacity` tools, their fixed workload gates and tests: about 6,400 lines. `dev.ps1 benchmark` owns full-device run/report/compare/recover. `dev.ps1 validate replay` still owns recorded-video inference, and `production/tracking/benchmark` owns exact-row tracker comparisons. Startup batch measurements and device traces cover current stage costs; a new model diagnosis belongs in its owner's experiment rather than another permanent pipeline runner.

## Decisions we have made

- Organize the repo by responsibility: `pipeline`, `jetson`, `classroom`, `backend` and `ui`.
- Each folder is a room. Keep its code, tests, tools, data and notes there. Connect rooms through direct calls and clear inputs.
- Build for LLM agents first. A worker should find the owner from the folders, read its short notes and use its existing tools.
- Use short names and plain language. Follow about 80% of ASD-STE100. Keep a technical term only when it gives a more exact meaning.
- Prefer the simplest approach that does the whole job. Combine repeated work. Remove code and settings that no longer have callers.
- Keep `dev.ps1` as the common entry point. It calls owner code. It does not implement every tool itself.
- Keep one selected production config. Startup, model builds, recording and benchmarking read it.
- Keep the same production code in the benchmark. Do not copy the pipeline loop, model defaults or scheduler.
- Target 30 FPS on each camera. Measure Jetson costs on the Jetson.
- Stop the pilot before a performance run. Restore the service state that existed before the run, including after an error.
- Measure the complete local workload before choosing rate or scheduling changes. Secondary work may run at a lower frame rate, but it must remain useful.
- Keep the current dashboard appearance and behavior. Its redesign is later work.
- Keep the committed tracker and pose overlap. It shares the camera input and runs independent CPU and GPU work together without adding a frame of delay.
- Rewrites and deletions are allowed. Preserve useful behavior and durable data. Git keeps retired code.
- Commit and push useful checkpoints. Keep this checkout on `main` and preserve other agents' changes.
- Engineering choices such as sample intervals and test ranges are delegated. Ask the user only when a missing decision changes scope or behavior.
- Ask questions in chat. Do not use the broken question prompt. Do not test planning HTML.

## Folder structure

Create a folder only when it needs real contents. This structure shows responsibilities. It does not require empty folders or one file for every concept.

```text
AGENTS.md                         short working memory
README.md                         public introduction
dev.ps1                           common commands
plan.md                           this temporary working plan

pipeline/
  pipeline.md                     production stages, reasons and measured costs
  production/
    config.json                   selected pipeline and recording settings
    engine.py                     connects the live stages
    cameras/
    detection/
    tracking/
    pose/
    recognition/
    recording/
      data/                       durable recordings, mainly on the Jetson
    attendance/
    preview/
    test/                         checks that cross production stages
  passage/
    passage.md                    model work, review and evaluation
    training/
    review/
      labels/                     saved labels bound to their source frames
      data/                       reusable review inputs
      output/                     disposable viewing files
    benchmark/                    Passage behavior and accuracy checks

jetson/
  jetson.md                       setup, services, deployment and recovery
  deploy/
  hardware/
  services/
  benchmark/
    run.py                        runs timed scenarios through production
    scenarios.json                fixed scenario sequence
    report.py                     reads saved measurements
    test/
    output/                       measurements, graphs and saved comparisons

classroom/
  classroom.md
  automation.py
  control.py
  tuya/
  test/

backend/
  convex/

ui/
  web/
  dashboard/
    server/
    client/
    terminal/
    desktop/
```

Stage tests stay with that stage. Hardware tests stay in Jetson. Do not create a root test folder. A bounding box is an output of detection or tracking; it does not need its own folder.

Keep `node_modules`, build files and caches where their tools need them. Ignore them and exclude them from normal agent searches. Moving them for appearance adds work.

## Experiments and cleanup

Put an experiment under the smallest owner that contains the change:

- Another pose model: `pipeline/production/pose/experiment/<question>/`.
- Changes to several production stages: `pipeline/production/experiment/<question>/`.
- Passage model work: `pipeline/passage/experiment/<question>/`.
- A Jetson power or clock trial: `jetson/hardware/experiment/<question>/`.

One-off and larger experiments use the same rule. Use an existing command when it can answer the question. Do not create a script or folder without a need.

For a short experiment, one script is enough. Add a short note only when the work needs to continue in another session. Record the question, changed setting, command, result and next step.

A compatible model trial changes the model selection for that run. Save the resolved run settings with the result. Do not edit the live config or build a chain of override files. An implementation trial uses the normal callable boundary. Add a small boundary only when needed; do not add a general plugin system.

When the work ends:

- Accepted: put the code in its owner, save useful evidence, update the owner's reason and remove the experiment.
- Rejected: keep a short useful lesson and enough evidence to revisit it. Remove the rejected code and disposable output.
- Interrupted: leave a clear question, command, result and next step so another agent can continue.

Clean your own temporary files and restore any services you stopped. Labels, recordings, saved observations, selected models and baselines are durable data. Their directory name does not make them safe to delete.

## Output and data

Put generated files with the work that creates them. Examples are `jetson/benchmark/output` and `pipeline/passage/review/output`. Temporary files use that task's `output/tmp` and are removed when the command ends, including on failure.

Store each large input once. Other tools refer to it. Do not copy recordings into every comparison run.

Done: the recording archive moved to `pipeline/production/recording/data` after its production, dashboard, attendance, Passage and Jetson readers were updated and normal deployment protection covered the new path. The Jetson move preserved the same file/inode/size inventory and recording-metadata digest before services restarted; the old path is absent and the recorder now writes directly to the new path. The small laptop archive also moved with full SHA-256 preserved for both files (27,121,908 bytes total). Media, labels, source frame IDs and hashes remain owned by recording, not by the host filesystem location.

Done: root `output` is absent on the laptop and Jetson. Tracker data stays with tracking. Passage training caches, synthetic sources, benchmark evidence, saved reviews and disposable media stay with their owners. The Jetson canonical review move preserved every saved file after expired claims were cleared; its audit stayed unchanged. Device historical output moves also preserved real footage and research evidence. See the completed data tasks below for receipts and their limits.

Camera capture defaults to `pipeline/production/cameras/validation/data/dataset_recordings`. Full deployment records stay in `jetson/deploy/output`. The camera checks and all 149 Passage review checks pass. The stale help assertions were corrected to the retained `validate replay` command; the retired `profile` command stays removed.

Before moving root `output`, `tmp` or identity data:

1. Identify its owner and whether it is durable.
2. Update all readers and writers together.
3. Protect the new paths from deployment deletion.
4. Move the data and verify its saved references.
5. Remove the old path when nothing needs it.

## Full-device benchmark

### What it runs

Use the actual production engine, selected models, queues, preparation and scheduling. Use the real recorder, dashboard server, preview encoding, terminal and telemetry. Run local attendance writes and enrollment requests through their normal code.

Read the pilot's actual clock, recording and preview settings before pausing it. Keep the client process priorities. Save their values and sources with each run. Check the engine ID throughout the measured phases so another engine cannot silently replace benchmark status. Current recorder and dashboard workers do not reproduce their systemd resource limits; state that limit in the report.

Keep physical camera capture and decode active where possible. After capture, use repeatable synthetic scene content. Run the models before supplying controlled boxes and landmarks. Count the work that actually completes.

Black or flat frames can skip the darkness checks and make compression too cheap. Use moving texture. Record its extra cost. Synthetic load measures compute cost; it does not measure recognition accuracy.

Use isolated identity, attendance and recording files. Do not write synthetic students into the pilot data or operate classroom hardware.

Name every cost that is replaced, omitted or added. Local streaming does not measure Wi-Fi or Tailscale delivery. Local enrollment compute does not measure remote download or cloud subscriptions. Do not add isolated costs together and call that a complete device measurement.

Synthetic lighting must not change real camera shutter or gain. Run the production exposure calculations, but simulate their device command responses. Keep physical capture and decode. State that actual exposure-command I/O is excluded.

### Scenario sequence

Start with 20 seconds of warmup. Then run each phase for 30 seconds:

| Phase | People per camera | Faces per camera | Images per enrollment request | Viewers |
| --- | ---: | ---: | ---: | ---: |
| Quiet | 0 | 0 | 0 | 1 |
| Normal | 4 | 2 | 0 | 1 |
| Enrollment only | 0 | 0 | 8 | 1 |
| Enrollment | 4 | 2 | 8 | 1 |
| Busy | 12 | 6 | 8 | 3 |
| Overload | 30 | 20 | 12 | 3 |
| Recovery | 2 | 1 | 0 | 1 |

These are starting values. Check repeatability and useful completed work on the Jetson before saving the first baseline. Save the scenario identity so later runs cannot silently use a different workload. Short runs check the benchmark itself; they are not the baseline.

Physical cameras are set to 30 FPS each. Report actual capture and processed rates. Normal production conditions still decide whether a stage runs. Do not force idle work just to make a counter nonzero. A requested busy-stage workload must show that the stage completed work.

### Useful measurements

Start resource sampling at 100 ms. Record actual sample times and gaps. Record stage start and end times at their own boundaries. Reduce measurement overhead when it affects the workload.

Report:

- Total CPU load, CPU work by process, total GPU load, memory, clocks, power and temperature.
- Stage elapsed time, thread CPU time, queue wait and overlap where available.
- Capture rate, processed rate, frame age, stale frames and dropped work for each camera.
- Requested and completed face, PAD, enrollment and Passage work.
- Recording rate, written pairs, dropped pairs, gaps and stop reasons.
- Preview rate, delivered frames, bytes and delivery gaps for one to three viewers.
- Actual source files, model artifacts, effective settings, scenario and service state.

Show the timeline and phase results. An average alone hides stalls. GPU load is a device total; it does not prove an exact GPU percentage for each stage. Overlapping stage times cannot be added to get total device time.

A report must identify missing work, unknown measurements and incomplete runs. It must not call a run complete because the process exited normally. A killed run keeps enough state for one recovery command.

Check the recorder's selected free-space reserve before pausing the pilot. Read written frame rates from the saved timing index; the recorder's selected rate is a target. Refuse a new run when an earlier interrupted run still needs recovery. An enrollment request that finishes in a later phase does not prove that the earlier phase could sustain it.

After a valid full-load baseline, test secondary settings through the same runner. Vary one useful setting at a time, then check the combined choice. Compare preview rate, size, JPEG quality, recording load and enrollment progress while the full pipeline runs. Choose limits from the measured tradeoff.

Keep Passage accuracy replay separate. It answers whether the model is correct. The device benchmark answers what the appliance costs.

## Useful tools, fewer commands

Worker view: provide the information and action needed to do a real job. Manager view: combine jobs that use the same code or data. Do not add a tool just to fill a catalog.

| Job | Tool or interface |
| --- | --- |
| Find the current settings and running state | Owner config, status and selected logs |
| Change or try a model | One model selection, the stage builder and existing input/output boundary |
| Run a new implementation trial | Owner-local experiment using production calls and the same benchmark |
| Measure the Jetson | One run command, setting trials, report and comparison |
| Recover an interrupted measurement | One saved-state recovery command |
| Investigate a recording | One catalog with source times, frame evidence and clear missing coverage |
| Review or train Passage | Existing review, label, synthetic generation, training and evaluation tools |
| Add a UI, backend or classroom feature | Existing owner APIs and normal package tools |
| Finish work | Git, useful owner notes and cleanup of the worker's files |

Use normal tools such as Git, rg, pytest, pnpm, FFmpeg and NVIDIA profilers. Do not wrap all their options in new commands. Keep model builders, time conversion, source hashing and SSH quoting internal unless repeated work needs a public command.

Combine the older recorded-load and isolated-stage tools after the new runner preserves their useful work. Remove their duplicate pipeline loops and misleading summed-cost planner. Keep narrow diagnosis only where it answers a distinct question.

Commands return facts an agent can use. Save structured results for measurements. On failure, name the failed step, evidence and next valid action. Reports read saved results; they do not rerun models just to display a graph.

## Tests and deployment

Review tests while changing each owner. Keep a test only when it catches a useful failure. Prefer a few direct behavior or integration checks over many repeated assertions.

Keep checks for difficult geometry, numerical behavior, buffer release, causal state, source-bound evidence, interrupted writes, retained attendance and service recovery. A small unit test can be the clearest way to check one of these failures. Do not replace it with a large mocked end-to-end test.

Remove tests that repeat filenames, selected defaults, source text, command lists, pixel layout or retired behavior. Combine cases that check one rule. Run the changed owner's tests first. Broader checks are needed when imports, packaging or shared interfaces change.

Normal deployment reads the selected config, prepares its artifacts, updates the affected code and services, and reports actual running state. It does not require shadow modes, research qualification or a fixed benchmark score. Keep checks for working hardware, compatible artifacts, protected data and honest measurement claims.

## Owner documents

Keep documents few, short and current. Explain decisions beside their owner. Do not create another map or model inventory that repeats the folders and config.

`pipeline.md` covers every active stage: cameras, preparation, detection, tracking, pose, face crops, PAD, identity and enrollment, Passage, presence and attendance, recording, preview, scheduling, status and telemetry. These are sections, not required folders.

For each stage, use:

- **Current:** what runs, what it receives and what it returns.
- **Why:** why we chose it and the accepted tradeoff.
- **Measured cost:** the saved run, device, workload and limits. Write `not measured` when needed.
- **Other attempts:** relevant tested alternatives, observed result and reason for rejection.
- **Next:** one useful open question, if there is one.

Do not invent a reason or comparison result. Keep untested ideas separate from tested failures. Historical results are historical. Link detailed evidence instead of copying several score tables.

`passage.md` owns model development and review. Real recordings and labels are evaluation evidence, never training or threshold-calibration data. Reproduce real failures with new synthetic cases before model work.

`jetson.md` owns physical setup, services, deployment, the device benchmark and recovery. `classroom.md` owns room behavior and device limits. UI and backend notes cover their actual APIs and operations. `AGENTS.md` keeps only costly, actionable working facts.

## Recording and attendance work

Keep the existing paired video, frame samples, timing index and session manifest. They serve different purposes. Keep the attendance journal so observations survive footage deletion. Keep catalog and calendar caches as disposable derived data.

Remaining work:

- Complete shared recording settings. Capture publication, recorder, benchmark and reports must show the same effective policy.
- Move saved data only after its readers and deployment protection are ready.
- Done: review backfill and attendance recovery reuse a parsed timing index instead of scanning all rows for every sample.
- Done: `attendance/store.py:read_attendance_day` owns evidence rules and footage links. The HTTP route calls it.
- Done: reproduced the manual-correction/finalization race. Recorder finalization could overwrite an operator label stored in an active manifest. Manual passage identity now has one durable row per event in the attendance journal and is applied when recording, attendance and calendar evidence is read. New edits are not copied into video manifests.
- Done: audited the current Jetson archive before the change; it had no manifests with `manual_identity_labels`, so there were no existing repeated corrections to reconcile.
- Done: attendance and recording day boundaries now use the campus `Asia/Phnom_Penh` day explicitly. Python uses UTC+07:00, SQLite calendar grouping uses the same fixed offset, and the browser uses the IANA site timezone instead of the viewer timezone. The boundary check includes a Los Angeles client still on the previous date.
- Keep optional research recording separate from ordinary deployment. Reuse the writer and frame input rather than adding another recording service.

Do not split files just to match a drawing. Separate code only where it removes repeated work or prevents a real failure. Do not add a metadata server, another catalog database or another config chain.

Preserve the meaning of visible now, observed inside earlier, outside-only observation, confirmed crossing, manual identity and unknown coverage. A Passage event does not identify a student. A face observation does not prove an earlier arrival. Old recordings with missing facts remain unknown; today's config must not fill those gaps.

## Next work

### 1. Complete benchmark evidence and address the measured limits

- [ ] Continue the measured normal-scene bottleneck investigation. The complete-payload diagnostic has physical camera delivery/unique images near 30 FPS throughout, while prepared/processed rates fall to about 18 normal, 11.2 busy and 5.8 overload. The old report mislabeled prepared rates as capture; the corrected reader separates all four rates and keeps missing telemetry unknown. Use CPU/stage evidence to isolate tracking, face geometry and input-preparation scheduling before changing behavior. Controlled-output construction is small; detailed tracing adds roughly 8% cost.
- [x] Check enrollment progress with live faces. The complete-payload diagnostic covered all requested phases and finished 60/60 images using production admission. Waiting cameras still take priority; no benchmark-only work forcing or relaxed report rule was used. The fixed-duration reference must retain that coverage and show freshness.
- [x] Reproduce installed recorder and remote resource settings. `service-policy-check02` verified live CPU, memory and scheduling properties, both clients exited with code 0, and all five services restored. `jetson/receipts/benchmark-client-policy-20261007.json` records the result. Engine systemd controls remain an explicit omission.
- [ ] Repeat the fixed scenario and compare with `fixed-scenario-reference03`. Its first complete run and all source/model/config records are saved. Start by checking disk headroom: free space was about 24.33 GiB after copying/removing synthetic videos, close to the 24-GiB reserve. A fixed run writes roughly 400 MB including metadata. Preserve/offload unselected historical models or evidence with hash checks before retrying; keep all real footage and the reserve. The report-only rate fix is committed at `c4287dc`; account for that postprocessing source change, while keeping measured engine/config/model/scenario bytes unchanged. Accept a reference only after coverage and repeatability checks.

Start in `jetson/benchmark/run.py`, `report.py` and the saved run. Read `pipeline/pipeline.md` before changing `engine.py`, `gpu_queue.py` or a stage. The benchmark must use production code. A runtime problem is not a reason to copy its loop into the benchmark.

### 2. Choose secondary rates from evidence

- [ ] Run full-pipeline trials for one to three viewers, preview rate, size and JPEG quality. Save delivered rate/gaps, bytes, CPU/GPU load and camera freshness.
- [ ] Measure recording and enrollment tradeoffs in that same workload. Secondary work may reduce its frame rate; it must remain useful.
- [ ] Select useful settings in the production config. Remove unnecessary device override chains after accounting for their effective values and consumers.

Use the existing runner and report reader. Add a small setting-trial command only if it removes repeated work. Do not create another benchmark engine or a planner that adds isolated costs.

### 3. Remove the old benchmark machinery — complete

- [x] Inventory the old named-recording wrapper, stage runner, summed-cost planner, workload gates and tests. Only the replaced commands and their own tests called them.
- [x] Keep recorded-video inference through `dev.ps1 validate replay` and tracker comparison with tracking. Device stage traces and real startup batch measurements remain in the shared production path. Removed the old `profile` and `capacity` commands and their files.
- [x] Keep behavior checks for real execution before replacement outputs, measurement honesty, camera stalls, recording timing, service restoration and interrupted-run recovery. Removed about 6,400 lines of replaced code, settings and tests.

Git keeps retired code. New model-specific investigations belong in the changed owner's `experiment/<question>/`. Use the full-device runner for appliance cost. Recorded replay measures perception; it does not include every service or establish full-device capacity.

### 4. Finish recording, attendance and data ownership

- [x] Reuse one parsed timing index for sample lookup. Review backfill, attendance recovery and viewer caching use `pipeline/production/recording/timing.py`; exact source-time/frame behavior is preserved. Checked with 143 recording tests.
- [x] Put attendance evidence rules and footage resolution behind one attendance query owner. `ui/dashboard/server/server.py` calls `pipeline/production/attendance/store.py:read_attendance_day`. Checked with 24 attendance and remote-server tests.
- [x] Reproduced and fixed the manual-correction/finalization race. One journal correction keyed by passage event survives recorder finalization and footage deletion for confirmed passages; unconfirmed labels remain review-only. The current Jetson archive had no existing correction manifests. Recording, attendance and remote-server checks pass: 162 tests.
- [x] Python, SQLite and browser site-day behavior now agree on `Asia/Phnom_Penh`. A cross-timezone test verifies the browser selects the campus day while a Los Angeles client is still on the previous date. Recording, attendance and remote-server checks pass: 163 tests; dashboard typecheck and all 64 tests pass.
- [x] Move the recording archive with all readers, writers and deployment protection. Jetson before/after inventory and metadata digests matched, the old path is absent, recorder and remote services run from the new path, and the laptop copy kept both file SHA-256 values unchanged.
- [x] Finish root `output` ownership on both machines. No active reader still used those old paths. Device file moves checked before/after SHA-256, with collision checks before removing duplicate copies. Historical camera footage, model comparisons, stage trials, Passage evidence and device profiles now stay with their owners. Seven research links were preserved; six point to already-unavailable retained footage. A first move stopped at these links after verifying earlier files; the continuation receipt journals 1,665 later files/links and about 2.09 GB. Do not describe that partial receipt count as the full original tree count. Device `tmp` is absent; laptop `tmp` is empty.
- [x] Move the Jetson canonical reviews after checkpointing and deploying their readers. `6f5f9cc` updates all 248 benchmark observation paths without changing other label fields. The 149 review tests pass. After the audit removed six expired claim files, all 1,255 files / 271,545,124 bytes passed the before/after content check at `pipeline/passage/review/data/reviews`; tree digest `3b4101e3145a77addc74baf0c315303caef1873f420aa80b17063a1d92ab01e2`. The old root is absent. The unchanged audit has 260 sessions, zero invalid sessions and 12 already-incomplete sessions. Do not invent missing reviews or alter labels to make that audit complete.
- [x] Keep derived review navigation caches in `pipeline/passage/review/output/review_cache`, away from saved observations. Custom review roots keep their existing local cache behavior.
- [x] Move two historical device profile sets under `jetson/benchmark/output/{workload_profiles,historical_clock_profiles}`. Verified all 545 file contents; 141 large text files are gzip-compressed and passed a decompressed SHA-256 check. Move receipts remain beside those sets. These are old recorded-inference diagnostics, not full-device baselines.
- [x] Preserve the unused AdaFace MS1MV2 source on the laptop under `pipeline/production/recognition/models` before removing its retired device copy. SHA-256 matched; selected WebFace source and engine remain intact. Copied three failed synthetic runs to laptop benchmark output and verified all 75 files before removing only their synthetic camera videos from the device.
- [x] Remove seven duplicate expanded RTMLib ONNX files only after matching their SHA-256 to entries in retained ZIP archives. Reclaimed 242,464,254 bytes. The retired archives remain under `pipeline/production/output/human_stack/models/rtmlib`; selected production artifacts are untouched. The device receipt is `jetson/deploy/output/retired-model-duplicates-20261007.json`.
- [ ] Simplify changed-owner tests and update short notes. Keep dashboard behavior and attendance meaning.

This is substantial implementation work. Read **Recording and attendance work** above for agreed decisions. Do not add a metadata service, another database, another config chain or copied correction files.

### 5. Finish the integrated overhaul

- [ ] Review remaining owner notes and obsolete commands/settings. Keep each decision with one owner.
- [ ] Run relevant integration checks and a final deployment/file check. Restore intended services and remove only your temporary work.
- [ ] Commit and push coherent results. Update this file after each completed work item.
- [ ] Remove this plan only when remaining work is complete and current decisions are in their owners.

Keep Python unless profiling shows a clear benefit from C++ or Rust. Compare the total runtime benefit with build and interface cost. Do not choose a language change from guesswork.

## Later work

- Dashboard redesign.
- Persistent room occupancy from Passage, missed-event recovery and extra access rules.
- Implement the agreed simple classroom rule: visible inside presence counts, including unknown and stationary people. After ten empty minutes, send lights-off and explicit AC-off. On return, turn on lights only. Do not infer AC state.
- Alternative streaming codecs or deeper scheduler changes after the full-load benchmark shows a need.
- Reassess distinct old model and tracker alternatives only when a useful comparison calls for them.
