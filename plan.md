# Repo overhaul plan

Updated 2026-10-07. This is our one working plan. Keep it until the overhaul is complete. Then put current decisions in their owner documents and remove this file.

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
- Fixed the first deployment after the moves. The selected model sources were compared byte for byte before removing their duplicate old copies.
- The integrated project check passed. The last full deploy matched all 497 expected files. All five Jetson services were active. A health snapshot showed about 30.5 FPS per camera. This was a quiet live check, not a full-load benchmark.
- All 248 saved Passage sessions passed the source and label audit after their tools moved. Saved labels and observations remain intact.

In progress:

- One benchmark runner that uses the production engine and real clients.
- Time graphs, executed-work counts, saved-run comparison and recovery after an interrupted benchmark.
- The first short Jetson run restored the pilot services. It exposed incomplete preview, recording and enrollment work. It is a failed coverage check, not a performance baseline.
- Review the remaining recording and attendance code, settings, tests and output paths.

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

The recording archive still uses `output/automatic_recordings`. Move it only after all writers, readers and deployment exclusions support the new recording-owned path. Preserve media, labels, source frame IDs and hashes. The host does not determine ownership.

Before moving root `output`, `tmp` or identity data:

1. Identify its owner and whether it is durable.
2. Update all readers and writers together.
3. Protect the new paths from deployment deletion.
4. Move the data and verify its saved references.
5. Remove the old path when nothing needs it.

## Full-device benchmark

### What it runs

Use the actual production engine, selected models, queues, preparation and scheduling. Use the real recorder, dashboard server, preview encoding, terminal and telemetry. Run local attendance writes and enrollment requests through their normal code.

Keep physical camera capture and decode active where possible. After capture, use repeatable synthetic scene content. Run the models before supplying controlled boxes and landmarks. Count the work that actually completes.

Black or flat frames can skip the darkness checks and make compression too cheap. Use moving texture. Record its extra cost. Synthetic load measures compute cost; it does not measure recognition accuracy.

Use isolated identity, attendance and recording files. Do not write synthetic students into the pilot data or operate classroom hardware.

Name every cost that is replaced, omitted or added. Local streaming does not measure Wi-Fi or Tailscale delivery. Local enrollment compute does not measure remote download or cloud subscriptions. Do not add isolated costs together and call that a complete device measurement.

### Scenario sequence

Start with 20 seconds of warmup. Then run each phase for 30 seconds:

| Phase | People per camera | Faces per camera | Images per enrollment request | Viewers |
| --- | ---: | ---: | ---: | ---: |
| Quiet | 0 | 0 | 0 | 1 |
| Normal | 4 | 2 | 0 | 1 |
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
- Reuse a parsed timing index for time lookup instead of scanning all rows for every lookup.
- Give attendance one public query function for evidence rules and footage links. The HTTP route should call it; it should not own those rules.
- Reproduce the possible manual-correction/finalization race. If confirmed, keep one durable correction per event in the attendance journal and apply it when reading. Do not copy new edits into several video manifests.
- Check existing repeated corrections for conflicts before moving them.
- Use one site-day definition in Python, SQLite and the browser. Check a client in a different timezone.
- Keep optional research recording separate from ordinary deployment. Reuse the writer and frame input rather than adding another recording service.

Do not split files just to match a drawing. Separate code only where it removes repeated work or prevents a real failure. Do not add a metadata server, another catalog database or another config chain.

Preserve the meaning of visible now, observed inside earlier, outside-only observation, confirmed crossing, manual identity and unknown coverage. A Passage event does not identify a student. A face observation does not prove an earlier arrival. Old recordings with missing facts remain unknown; today's config must not fill those gaps.

## Remaining order of work

1. Fix the benchmark coverage gaps and confirm pilot recovery.
2. Save a repeatable Jetson baseline with useful completed work and time graphs.
3. Compare secondary settings under that full load. Choose changes from evidence.
4. Combine old benchmark commands and remove code and tests that the new runner replaces.
5. Finish recording and attendance simplification, data paths and owner notes.
6. Check integrated code and deployed files. Restore intended services. Commit and push the completed changes.
7. Remove temporary code and output. Retire this plan only when its remaining work is complete.

Keep Python unless profiling shows a clear benefit from C++ or Rust. Compare the total runtime benefit with build and interface cost. Do not choose a language change from guesswork.

## Later work

- Dashboard redesign.
- Persistent room occupancy from Passage, missed-event recovery and extra access rules.
- Implement the agreed simple classroom rule: visible inside presence counts, including unknown and stationary people. After ten empty minutes, send lights-off and explicit AC-off. On return, turn on lights only. Do not infer AC state.
- Alternative streaming codecs or deeper scheduler changes after the full-load benchmark shows a need.
- Reassess distinct old model and tracker alternatives only when a useful comparison calls for them.
