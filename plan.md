# Repo overhaul plan

Working plan from the repo review, updated 2026-10-07. Keep this file during the overhaul. Once the work is complete, move current decisions into their owner documents and retire this migration plan.

## Status

- Agreed decisions are listed below. The detailed layout and implementation sections are proposals unless a decision explicitly settles them.
- The repo/tool inventory and initial Passage benchmark audit are complete. The first owner moves are implemented; the full-device drill, sweeps, configuration consolidation and remaining cleanup are still in progress.
- The user delegated sweep ranges, phase duration, sampling interval, and other engineering choices. Choose them from the code and measurements rather than asking for arbitrary numbers.
- Ask only questions that change this pass's scope or ownership. Product behavior, dashboard redesign, and extra classroom rules are later work. Use ordinary chat, not the question prompt. No planning HTML tests are needed.
- Track answers here as the discussion continues. Keep unanswered questions separate from ideas deliberately left for later.
- Pre-implementation review on 2026-10-07 used `1912796` (tracker/pose overlap committed). `dev.ps1 check` passed. This confirms the current local config/contract; it is not a full-device performance result. The user's Jetson measurement instruction in AGENTS.md is retained.

## Implementation checkpoints

- Passage now owns its review tools, labels, replay and evaluation evidence. Training owns scene assets and synthetic reconstructions. Jetson owns compute tools; tracking owns fixed-input tracker comparison. Common tests moved to their implementation owners; device tests use `jetson/test`. Removed unused RTMPose code and its tests, plus command-list, clock-preset and threshold-mirror tests. The tool move passes 221 focused checks; 37 additional training/boundary checks pass. All 248 source-bound Passage sessions audit with no errors or warnings. Label and observation bytes are preserved.

- Selected models now live in `pipeline/production/config.json`. The exact-filename/threshold contract is removed. Live startup checks implemented interfaces; each stage owns its builder. Jetson preparation reads the selected paths and rebuilds stale artifacts. Recording policy comes from the same config; existing environment overrides report their origins, and service installation no longer rewrites recording numbers. Routine deployment no longer runs full camera qualification or requires a throughput threshold. It still checks working services and payload hashes. The first owner-path deploy copied selected large model source files from their protected pre-move locations into the new stage-owned paths without overwriting current targets; device engines remain rebuildable. The recording archive intentionally remains at the single production root `output/automatic_recordings`. The live Jetson now runs these owner paths.

- Classroom code and tests now live under `classroom/`. Hosted enrollment is under `ui/web`; dashboard clients, terminal and desktop wrapper are under `ui/dashboard`. Owner documents moved out of root `docs/`. Launch/build/deploy callers and document links moved together. Both web builds, the desktop check and local production config check pass. Behavior and live services are unchanged.
- Production stages and their tests now live directly under `pipeline/production`; Passage lives under `pipeline/passage`; HTTP/dashboard server code lives under `ui/dashboard/server`. Packaging, imports, service launchers and source evidence paths follow these owners. The former tracked source tree is retired; its remaining ignored bytecode and stale egg-info cache were removed after verifying that no source or durable data remained.
- Removed 36 Python tests that pinned selected policy, defaults, source text or pixel layout. Removed unused attendance-duration estimates and ten associated UI tests. Validation: 844 relevant Python checks and 120 Passage runtime checks passed; one hardware-dependent test skipped. All 248 Passage evidence bindings audit cleanly. Dashboard build and 63 remaining UI tests pass; static checks cover 251 owned Python files. These are local behavior checks, not the full-device performance baseline.

- Finished the independent cleanup around the owner moves. Active Passage review/deploy callers now use the Passage-owned review tools and labels; `passage-video` preparation is internal to `passage-review`; noninteractive Jetson commands use one SSH transport while the interactive shell stays separate. The broken face-calibration desktop launcher and unread doorway-line writer are removed. The comparison tracker helper already lives with tracking benchmark code. Disposable capacity diagnostics now write under `jetson/benchmark/output`. The laptop and live Jetson both use the selected Ultralytics 8.4.173 API; the live Jetson package versions match `jetson/runtime-contract.json`, while its NVIDIA NumPy/OpenCV/PyTorch stack remains intentionally different from laptop prototype dependencies. Distinct direct camera-stream, power-probe and Antigravity review-evaluation tools are retained. These changes do not complete the full-device drill or establish a Jetson performance baseline.

- Migrated the live Jetson to the owner-path payload and fixed the migration failures exposed by the first deployment. Normal sync now includes the dashboard server/terminal package, required runtime files are asserted before transfer, service launchers refresh before model preparation so failure recovery has a valid entry point, and telemetry reads the production-owned shared IPC directory. Selected detector, pose, AdaFace and PAD sources were verified byte-for-byte against their old copies before the duplicate old files were removed; distinct old alternative model artifacts remain protected for later reassessment. A clean deploy aligned 497/497 payload files, and the follow-up health check passed with all five services active, fresh telemetry and recorder state, and 30.5 FPS on each camera in that snapshot. The inside camera was low-light degraded at its configured exposure endpoint; this is current scene availability, not a failed deployment check. This is deployment evidence, not the requested full-device benchmark baseline.

## Decisions

- Organize by responsibility: `pipeline`, `jetson`, `classroom`, `backend`, and `ui`.
- Each owner keeps its code, tests, tools, experiments, and generated files together. Shared behavior has one owner and callers, rather than copies.
- Write for agents first, using short names and plain instructions. Keep documents few and current.
- Design from two views. Worker: what would an agent need to build, inspect, test, measure, and finish a real change? Manager: which of those needs share an owner, implementation, input, or command and can be combined? Establish the work before choosing the tool list.
- Use about 80% of ASD-STE100's approach: short sentences, concrete names, direct verbs, and one meaning per term. Apply this to writing, command names, folder names, and tool output. This is a style target, not a claim of certified compliance.
- Treat the project code and its workflows as contained in this repo. Inspect and update its callers during the move. Third-party packages and platform components are dependencies, not a reason to retain obsolete internal paths.
- Agents choose and apply useful settings within the task's authorization. Do not add an automatic tuning policy or an approval step just because a tool produces a recommendation.
- Organization comes first: establish owners, combine overlapping tools, put tests/docs/output with their owners, and design the shared benchmark path. Do not expand this work into a dashboard or classroom feature overhaul.
- Rewrites and deletions are allowed when they remove unnecessary work or improve behavior. Preserve useful capabilities and durable data; use Git history for retired code.
- Review tests with each owner during the overhaul. Remove baggage, combine repeated cases, and favor a few useful behavior/integration checks. Tests must catch a real failure rather than repeat selected filenames, defaults, source text, or directory layouts. Ordinary model selection and deployment must not require editing matching test expectations or passing shadow/research qualification stages.
- Target 30 FPS on each camera. Measure Jetson performance on the Jetson.
- Use one synthetic full-device drill and the real production runtime. Sweep settings through the same harness.
- Pause the pilot for performance runs and restore the services that were running afterward.
- Measure the complete workload before choosing overload tradeoffs. Secondary work may be reduced, including its frame rate, but it must still provide useful service. Set limits from benchmark evidence rather than a guessed priority order.
- Use visible inside-camera presence for classroom automation. Anyone visible counts, including unknown and stationary people. Use one 10-minute empty delay. Occupancy memory and extra access modes are later work.
- Record classroom behavior for later implementation: on return, automatically turn on lights only. After the empty delay, send lights-off and an explicit AC-off command; AC-off does not need proof that AC is on. Do not infer physical AC state or restore an assumed previous AC state.
- Keep the dashboard's current appearance and behavior. Ownership moves may update paths and imports; dashboard redesign and new quality requirements are outside this pass.
- The tracker/pose optimization is committed in `1912796`. Preserve its same-frame overlap, shared input buffers, timing, tests, and selected evidence during the move. A commit does not prove the other agent has finished all work; check for active edits before changing the same files.

## Folder layout

Target layout, not a list of folders to create in advance. Create a folder only when its contents need one. During the move, update Python packaging and imports rather than keeping a second source tree.

```text
AGENTS.md                     short working memory
README.md                     public introduction
dev.ps1                       one command entry point
plan.md                       decisions and migration plan

pipeline/
  pipeline.md                 current production decisions, costs, and lessons
  production/
    config.json               one selected production policy
    engine.py                 runtime coordination
    scheduler.py              bounded work and camera deadlines
    presence.py               current visible room presence
    attendance/               known-person history and evidence queries
    cameras/
    detection/
    tracking/
    pose/
    recognition/
    recording/
      data/                   durable archive, mainly on the Jetson
    preview/
  passage/
    passage.md                model, training, review, and evaluation decisions
    training/
    review/
      labels/                 durable source-bound labels
      data/                   durable review inputs
      output/                 disposable viewing files
    benchmark/                Passage behavior and model evaluation

jetson/
  jetson.md                   deployment, operation, and recovery
  deploy/                     transport, service setup, and model preparation
  hardware/                   cameras, clocks, power, and displays
  services/                   appliance service definitions and lifecycle
  benchmark/                  full-device drill, sweeps, comparison, reports
    output/                   measurements and timelines

classroom/
  classroom.md                room rules and device operation
  automation.py               presence input, timer, and arrival/shutdown actions
  control.py                  device command coordination
  tuya/                       existing device communication

backend/
  convex/                     hosted data and APIs

ui/
  web/                        current hosted enrollment app
  dashboard/                  browser dashboard and its server/clients
    desktop/                  thin desktop wrapper
    terminal/                 local terminal view
```

Tests live under the implementation owner. Stage tools live under that stage. Do not split coupled detector/tracker code just to satisfy this drawing; choose the boundary from the completed implementation.

Move the current `docs/` content to its owners. Put production camera and model decisions in `pipeline.md`; keep physical camera setup in `jetson.md`. Move classroom implementation and tests out of `jetson/services` and `jetson/test`. Move hosted enrollment to `ui/web`; keep dashboard transport, desktop, and terminal code together under `ui/dashboard`.

The current root config contains pipeline policy. Move it to production with its callers. Keep root files for shared package/workspace setup and the common entry point. Keep shared pipeline types/config-loading code inside pipeline; a stage owns its own specialized types and model preparation. Jetson deployment invokes those model builders instead of owning a second model implementation.

## Files created by tools

- Put generated output under the task owner: for example `jetson/benchmark/output`, `pipeline/passage/training/output`, or a stage's `benchmark/output`.
- Put temporary files in that task's `output/tmp` and clean them when the command ends, including on failure.
- Keep raw recordings, labels, useful observation tapes, selected models, and saved baselines. Generated does not mean disposable.
- Store each large input once. Other tools refer to that input instead of copying it into every run.
- Ownership follows the work, not the host. Recording owns its archive even when the bytes live on a Jetson disk. Readers use its configured root; other domains reference that archive. Preserve the current physical path until readers and deployment protection are ready to move it.
- Migrate root `output/` and `tmp/` callers before removing those directories. Move or reference existing data without losing source bindings.
- Update deployment exclusions and deletion protection before moving generated files. The current sync code protects root `/output/` and specific old model/data paths; those protections do not automatically cover the proposed owner-local paths.
- Leave `node_modules`, build output, and caches where the package tools require them. Keep them ignored and out of normal agent inventories. Do not relocate them merely for appearance.

## Experiments

Use `experiment/<question>/` under the smallest owner that contains the change. A model trial belongs to its stage; a cross-stage scheduler trial belongs to production; a power-policy trial belongs to Jetson hardware. Running on the Jetson does not change ownership. If an existing command can answer the question, use it without creating an experiment folder.

| Work | Location |
| --- | --- |
| Try another tracking implementation | `pipeline/production/tracking/experiment/<question>/` |
| Change preparation and scheduling together | `pipeline/production/experiment/<question>/` |
| Try a Passage representation or training recipe | `pipeline/passage/experiment/<question>/` |
| Change the device workload or its measurements | `jetson/benchmark/experiment/<question>/` |

One-off and larger experiments use the same structure. Start with one script when it is enough. Add a short `experiment.md` only when the work spans sessions or needs instructions to resume. It states the question, changed variable, command, result, and next step. Generated trial files stay in that trial's `output/`; ordinary command-only runs use the owning tool's output directory. Create subfolders only when real contents need them.

### Use production work without changing the live selection

- A candidate model that fits the existing interface needs a different model selection, not a copied runtime. Use the current config as the base, apply explicit changes for this isolated run, and save one resolved run config with the result. Do not edit the live config for a trial or build a chain of persistent override files.
- An implementation trial imports the normal runtime and supplies the candidate at the relevant callable boundary. Add a small boundary only if the current change needs it. Keep the default live path independent of experiment code; no plugin registry, production mode for every candidate, or second pipeline loop.
- Use existing stage inputs for quick diagnosis, then use the full-device drill for appliance cost. Compare behavior through owner tests or review evidence. A faster incorrect candidate is not an improvement.
- Record the candidate code/artifact identity and the unchanged workload. Identify exactly which work differs from the production reference.

### Finish the work

| Outcome | What remains |
| --- | --- |
| Accepted | Integrate stable code/config into the owner, retain the selected evidence, update its decision section, and remove the trial |
| Rejected | Keep a short useful lesson and the evidence needed to revisit it; remove rejected implementations and disposable output |
| Interrupted | Leave the question, command, current result, and next step in the trial so another agent can resume |

Clean only the current worker's files. Move reusable generators or comparison helpers into the existing benchmark/review owner. Preserve referenced models, baselines, recordings, and labels before removing a trial. Use Git for retired implementation history. A cleanup command cannot decide whether a hypothesis was accepted; the agent records the decision and finishes its own work.

Once the layout is implemented, add one short completion instruction to AGENTS.md: integrate accepted work, keep useful evidence/lessons with the owner, remove the worker's temporary code/output, and restore any stopped services. Do not create a registry, permanent archive tree, or instructions file in every folder.

## Classroom direction recorded for later

Move classroom code and tests to their owner while preserving current behavior. Implement policy changes separately after the organization work. The recorded direction is simple visible presence, without a Passage occupancy ledger or extra access rules.

- The pipeline publishes one current presence snapshot. Classroom consumes it; it does not open cameras or run models.
- A visible person counts without requiring movement or recognition. No person visible starts the 10-minute empty delay. A returning person cancels it.
- Return turns lights on. AC startup remains manual because the IR path does not provide physical on/off state.
- After the empty delay, turn lights off and send an explicit AC-off command, regardless of assumed AC state.
- Unavailable vision is distinct from empty vision. Resolve detailed timer interruption/restart behavior with the later policy implementation.

Manual override policy, access modes, host-and-guests behavior, and other room rules are deliberately deferred. Keep existing device communication and door authorization during this organization pass. Do not turn these product details into questions that block the repo plan.

## One production path for the benchmark

The harness owns the scenario, synthetic inputs, timed requests, isolated run state, measurements, and reports. Production owns preparation, inference, scheduling, tracking, recognition, recording, and publication. Use the same service definitions and production configuration. Do not keep a second scheduler or a second list of default model settings in the benchmark.

Run actual work together on the Jetson. Do not add isolated stage costs to estimate appliance performance. Use normal queues and admission rules; an enrollment request may drain over several batches.

Use moving synthetic images with varied texture, lighting, and compression difficulty. Black images can trigger the current darkness gate and flat images make encoding unusually cheap. Synthetic detections and landmarks provide controlled downstream demand after real model execution. Inject before downstream count-dependent processing where practical, and report which work the injection replaces. A synthetic load result is not an accuracy result or proof of physical camera capture cost.

Exercise real local recording, preview, consumers, status publication, attendance writes, and classroom polling. Use isolated files and test identities. Supply simple test device responses; the performance drill should not operate room hardware. Include real camera acquisition/decode when claiming full-appliance cost. A portable decoded-frame run must name that exclusion; measure omitted physical work separately, without adding its isolated cost to pretend the run was complete.

Reuse the current capacity tool's useful synthetic generators and model measurements. Its custom overlap loop remains a diagnostic until the full-device drill replaces that role. The recorded replay tools should use the same runtime with a different input source. Preserve Passage's separate behavior/evaluation benchmark and its source-bound evidence.

The default drill supplies two streams paced at 30 FPS each. A maximum-throughput run is a distinct measurement using the same runner. Input, model, recording, and delivered-preview rates are separate counters. Validate that scenario demand actually reaches the intended downstream work; a gate or rejected crop must not silently turn a heavy phase into a light one.

## Workload and sweeps

Keep one small seeded workload definition. Include quiet, normal, crowded, crossing, face-recognition, enrollment, combined load, overload, and recovery phases. Vary track turnover and accepted/rejected face paths, not only the number of static boxes. Preserve temporal history across phase transitions.

Start with 30-second normal phases and 60-second combined phases after startup warmup. These are provisional engineering settings; shorten or extend them from measured stability and useful event coverage. Include transitions in the saved timeline. Use longer runs only when thermal behavior or delayed failures need them.

Choose workload ranges from the deployed shapes, supported enrollment flow, and observed capacity. Sweep coarsely from light load into overload, then refine near the failure boundary. Record requested and completed work. Increasing people does not necessarily increase full-frame pose forwards; people, face candidates, enrollment requests, and model batches are separate quantities.

Measure the complete pipeline first. Then sweep preview frame rate, resolution, JPEG quality, and one to three viewers under that pipeline load. Preserve encode-once delivery. Evaluate another codec only if the existing transport cannot provide a useful operating point. Encoding clients add network and socket work even when they share encoded frames.

Select settings using camera deadlines, processed FPS, frame age, queue wait, memory, bandwidth, and useful delivered work. Do not allocate all average spare compute: bursts need reserve. Also report enrollment latency and other deferred work so maintaining camera FPS cannot hide starvation. Test combined workloads after individual sweeps; do not run every possible combination blindly.

First measure the unchanged workload and its failure boundary. Then compare explicit reductions in frame rate, resolution, or work frequency. Record both the saved compute and the lost service: recording coverage, preview delivery, recognition opportunities, and enrollment completion time. Do not hide overload by silently disabling work during the reference drill. Keep 30 FPS per camera as the design target; select rate reductions and minimum service levels from the measured results.

Keep the reference drill stable. Sweeps are separate from that reference; changing the selected production setting does not silently overwrite the saved baseline.

Keep the selected baseline run immutable and identify it from the owner document. A newer run becomes the baseline only through an explicit decision. Its saved config and workload describe that historical run; they are not another active production policy. Compare runs by actual payload, workload, hardware, and settings, and report differences that limit the comparison.

## Evidence that helps a decision

| Question | Evidence |
| --- | --- |
| Does the appliance sustain the target? | Per-camera processed FPS, frame age, dropped frames, queue growth, and completed work by phase |
| Where is time lost? | CPU work, GPU work, waits, transfers, recording, encoding, and service spans on one timeline |
| Which preview setting fits? | Delivered stream rate, bandwidth, encoder/socket cost, and the effect on pipeline deadlines |
| Does a change help? | Same workload and seed, actual payload/settings, baseline difference, repeat variation, and failure cases |
| Does behavior remain correct? | Owner tests and Passage evaluation; keep accuracy evidence distinct from synthetic load |

Start resource sampling at 100 ms and retain stage/event timestamps at their measured resolution. Show total GPU utilization beside stage timing; do not invent exact per-stage percentages from a device-wide sample. Account for Jetson shared memory without summing overlapping memory figures. Measure tracing overhead and avoid extra GPU synchronization for attractive charts.

Capture actual model/payload hashes, runtime settings, clocks/power mode, service/client workload, and thermal state from each run. Keep the raw trace and a small readable report. A laptop can prepare inputs and reports, but its timings are not Jetson timings.

## Fewer public commands and less duplicate machinery

Keep `dev.ps1` as the public entry point. Proposed command groups are `jetson bench` for full-device runs/sweeps/reports and `passage bench` for Passage evaluation. Modes select input or analysis; they must not select a different production implementation. Keep stage diagnostics internal until a distinct recurring task justifies a public command.

Known cleanup candidates from the audit:

- Merge workload-profile orchestration with the benchmark runner; keep inspection as report analysis.
- Reassess old pose/tracker alternatives after the active optimization work finishes.

Retained after review: standalone camera streaming, the power probe, and the Antigravity video evaluator still provide distinct direct diagnostic or research tasks. Keep the cheap health check distinct from disruptive camera checks.

One production configuration selects models and tuning values. Model sidecars describe actual compatibility. Remove tests and contracts that repeat arbitrary filenames or policy values; retain checks for real shape/interface compatibility, source binding, hardware constraints, and meaningful runtime correctness. Changing a compatible model should not require editing several unrelated files.

## Documents

Keep one main document per owner. Give related decisions the same small set of fields, while allowing each domain to explain its own work. Do not require identical headings, empty sections, or another document for every source folder.

### Pipeline sections

`pipeline/pipeline.md` starts with the current execution flow and a short command example for changing and inspecting a stage. Then it gives one section to each responsibility:

| Section | What it owns |
| --- | --- |
| Camera capture and exposure | Frame availability, decode, freshness, and usable image policy; link physical installation to Jetson |
| Frame preparation and buffers | Resize, color/layout conversion, upload, geometry, and buffer ownership |
| Person detection | Selected detector, confidence/filtering, and detector boxes |
| Tracking | Association, camera-local IDs, lost tracks, and published track boxes |
| Pose | Selected pose model, whole-frame inference, landmark association, and missing landmarks |
| Face crops and quality | Alignment, native detail, admission, and rejection evidence |
| Anti-spoof | Selected model, admitted batches, and crop-level decisions |
| Face identity and enrollment | Selected model, matching evidence, templates, and shared live/enrollment work |
| Passage | Runtime input/output boundary and device cost; link model development and behavior decisions to `passage.md` |
| Presence and attendance | Visible room presence, durable named observations, and evidence rules |
| Recording and metadata | Sampling, exact-frame evidence, timing, recovery, and retention |
| Preview and delivery | Encoding, overlays, viewer delivery, and bandwidth |
| Scheduling and resource limits | CPU/GPU overlap, deadlines, admission, waits, and progress under load |
| Status and telemetry | Published facts, clients, probe cost, and evidence limits |

These are document sections, not a requirement for fourteen folders or model plugins. A bounding box is an output owned by detection or tracking, not another independent stage. Describe parallel and conditional work in the execution flow rather than implying all stages run in sequence on every frame.

For each section, use this compact record:

| Field | Useful content |
| --- | --- |
| Current | What runs, its purpose, input/output, and link to selected config/code |
| Why | The reason for the selected model or approach, including the accepted tradeoff |
| Baseline | Selected run and a short result, workload/batch, device, and whether the cost is isolated or part of the full drill |
| Other attempts | Only relevant tested alternatives: change, observed result, rejection reason, evidence, and condition for revisiting |
| Next | One useful open engineering question, if there is one |

Write `not measured` where evidence is missing. Name historical results as historical; do not call them today's baseline. Cost summaries distinguish wall time, GPU execution, queue wait, and completed work. Overlapping stage times cannot be added to claim total device cost. Keep detailed measurements in the saved run; link them from this section instead of maintaining several score tables.

Example from the existing tracking evidence: TrackTrack owns continuity; it was selected after fixed-input comparisons and reviewed crossing/overlap cases. SFSORT reproduced a raw-ID swap in a controlled crossing. Always-on body ReID added Jetson work without enough demonstrated benefit. The reported tracker p95 of about 1.54 ms is a laptop measurement, not the full-device Jetson baseline. Retain those reasons and their limits; establish current device cost through the new drill.

Do not invent a model-choice rationale where the old notes lack a comparison. Mark the choice as current with its known reason and missing evidence. Rejected trials earn a note only if the result is costly to rediscover and still relevant to this stage. Untested ideas stay separate from tested failures. Retire a lesson when a changed interface, model, or workload makes it misleading.

### Other owner documents

- `pipeline/passage/passage.md` owns Passage's input/output, selected model and settlement, synthetic training/development loop, reviewed behavior baseline, device cost reference, review/label workflow, and useful rejected hypotheses. The pipeline document links this work rather than repeating it. Real recordings remain review/evaluation evidence, never optimizer or calibration input.
- `jetson/jetson.md` owns physical setup, software/platform facts, service operation, deployment, benchmark use, device-wide baseline, and recovery. It links stage reasons instead of copying model policy.
- `classroom/classroom.md` owns presence input, current room behavior, device commands, known limits, and recovery. Extra rules remain deferred.
- Backend and UI owner documents cover their actual APIs, setup, operation, and decisions only where existing package help/code does not make them clear. Add a document only when it removes repeated discovery work.
- AGENTS.md keeps lean working instructions and costly, actionable exceptions. `plan.md` holds migration decisions until they move into these owners, then is retired. Git owns implementation history.

Update the owner's current choice, reason, baseline link, and relevant lesson in the same change that settles a decision. A trial result stays in its trial until settled. Avoid a separate decision log or duplicated model inventory; status reads executable settings, and prose explains the choice.

## Recording, metadata, and attendance review

Reviewed the current writer, recording IPC, timing, catalog, attendance journal/calendar/API, dashboard consumers, policy defaults, installation, deployment, and Passage review callers. This section is an implementation proposal; it does not change recording rates, retention, attendance rules, or the dashboard layout.

### What a worker needs

| Question | Evidence or tool result |
| --- | --- |
| What was actually saved? | Session state, both camera files, actual coverage/gaps, source frame IDs, written/dropped pairs, and recovery outcome |
| Which model/settings produced it? | Captured config, model/source/artifact identity, engine run, camera geometry, recording settings, and encoder settings |
| Why was a person missed or rejected? | Matching saved frame, detector rows, track lifecycle/association, pose, face opportunity/quality, PAD, candidate scores, and decision reason |
| Why does attendance show this time/state? | Accepted inside/outside observation, its source, timestamp, any manual correction, and exact retained-footage link or a clear missing-coverage result |
| Why did recording stop or lose samples? | Writer/IPC queues, requested versus saved rate, disk pressure, health suspension, camera availability, and saved stop reason |
| What will changing a setting affect? | One effective recording policy shared by capture publication, recorder, benchmark, and reporting |

Keep pixels in video, frame evidence in samples, alignment in the timing index, and session facts in the manifest. Those files do different jobs and already form a useful base. Keep the small attendance journal: observations must survive footage retention, and a roster query should not require reparsing videos. Catalog/calendar caches are disposable derived data.

### Findings from the current code

- Recording policy is repeated in `AutomaticRecordingPolicy`, its environment loader, installer-written `recorder.env`, and audit-policy commands. Recording publication dimensions/rate are separate constants in `engine.py`. Root production config has no recording section.
- `install_services.sh` rewrites several numeric recorder values during deployment. A saved value equal to an old shipped default cannot be distinguished from a deliberate choice by that substitution alone.
- `RecordingLibrary` owns catalog, decoding/overlays, legacy format interpretation, manual edits, attendance recovery, and several caches. It also imports the automatic recorder just to obtain the archive path. These responsibilities can be separated without adding services.
- Manual passage identity corrections are copied into every manifest in an event group. Python and the browser also resolve repeated passage entries. One correction currently causes multiple writes and cache changes.
- The calendar uses private recording-library methods and a separate filename/date scan. The attendance route owns evidence merge and footage enrichment. Attendance rules have no single public owner API.
- The unused dashboard attendance-duration helpers (`attendanceVisits`, `attendancePeriodSummary`, `attendancePresenceEstimate`, and `currentVisit`) and their tests have already been removed. The live dashboard keeps the attendance state/grouping functions it actually calls.
- Metadata fallback repeatedly looks up times through `sample_time_seconds`, which scans the timing rows for each lookup. The normal compact summaries avoid much of this work, but old-file and diagnostic paths should share a parsed timing index.
- Manual edits write manifests independently of the writer's in-memory manifest. A correction made while a session is active could be lost when the writer finalizes it. Treat this as a race to reproduce during implementation, not a confirmed observed incident.
- Day boundaries are calculated in Python/SQLite and also in the browser's local timezone. Use one site-day definition and test clients in another timezone; the current installed and laptop offsets may hide the difference.

### Manager's proposed ownership

```text
pipeline/production/
  config.json                 selected pipeline and recording policy
  recording/
    publish.py                exact-frame metadata and requested frame publication
    ipc.py                    bounded frame transport
    recorder.py               normal sampling, event mode, rotation, health
    writer.py                 paired video, samples, timing, and finalization
    format.py                 current format, old-format adapter, timing lookup
    storage.py                retention, review leases, and interrupted-file recovery
    library.py                catalog and public evidence/coverage queries
    playback.py               bounded saved-frame decoding and overlays
    test/
  attendance/
    store.py                  durable accepted observations and corrections
    service.py                precedence, day results, and footage enrichment
    calendar.py               derived month index using the same evidence rules
    test/

pipeline/passage/review/
  sampling.py                 optional research acquisition schedule and receipts

ui/dashboard/
  server/                     thin HTTP handlers calling the owner APIs
  src/                        current layout, playback interaction, and rendering
```

These names describe responsibilities, not mandatory separate files. Combine small modules when that removes work. Keep the recorder process for isolation, and keep browser decoding in the dashboard service; do not add a metadata service or another database for the recording catalog.

### One configuration and one interpretation

1. Add a typed `recording` section to the selected production config. Both engine publication and recorder load it. Put defaults in one loader; the installer installs services and passes the config path.
2. Import existing recorder settings once, preserving explicit values and reporting conflicts. Remove the installer substitutions after migration. Keep only necessary device/path overrides outside the selected policy, and show each override's source in effective settings.
3. Keep optional research sampling under Passage review. It uses the same writer/input API, with its own acquisition question and schedule. Ordinary deployment must not require an audit campaign or research qualification.
4. Capture effective settings with the recording. Readers never fill old missing facts with today's model/config. Retain historical snapshot values without making them another active policy.
5. Normalize old recording formats in one adapter. Catalog, review, attendance, and overlays consume the same interpretation. Preserve original media, frame IDs, labels, and hashes. Do not create multiple normalized video copies.
6. Keep one durable manual correction per event in the attendance store, separate from raw automatic evidence. Reader projections apply it. Migrate existing mirrored corrections with conflict checks; stop spreading new corrections across manifests.
7. Give attendance one public query API. It joins journal evidence, recording fallback, corrections, live observations where requested, and exact coverage links. Day and calendar results use the same rules. The HTTP layer routes requests; browser code formats the returned result rather than choosing evidence precedence.
8. Keep a shared parsed timing index for seeking and evidence lookup. Reuse bounded existing caches and file revisions; only add a persistent index if measured query cost requires it.

Preserve these distinctions: visible now, observed inside earlier, outside-only sighting, confirmed crossing, manual identity, model prediction, unknown availability, and missing footage. An anonymous Passage event does not identify a student. A first accepted face observation does not prove an earlier arrival time. A late observation must not silently rewrite journal history.

### Consolidated worker tools

Use the existing `pipeline recordings` group for catalog, frame/window inspection, coverage, effective settings, metadata diagnosis, and on-demand index rebuilding. Provide an attendance inspection view through the same evidence-owner interfaces, so an agent can ask why a selected day's result exists. `passage review` handles labels and source-time mapping; `jetson deploy` handles affected-service deployment. Do not add a separate command for each parser, sidecar, config, or cache.

A useful diagnostic result returns the requested time/frame, selected saved sample, available source facts, decision reason, setting origin, and any missing evidence. It must not rerun a model without explicitly naming that as a new evaluation.

### Order and checks

- Preserve existing evidence behavior during the owner move. Centralize effective config and archive paths before removing old defaults/commands.
- Establish the format/library and attendance APIs, migrate consumers, then remove duplicate interpretations and test-only retired estimates. Keep the dashboard's current display and behavior through that move.
- Move research sampling and its useful opportunity/missed-sample evidence out of ordinary recorder coordination. Preserve its independent schedule semantics.
- Migrate manual corrections separately, with interrupted-writer and retention cases checked. Preserve attendance when source video is deleted.
- Keep focused checks for frame/metadata pairing, exact timing/gaps, journal precedence, partial/missing evidence, old-format reading, cache rebuild/invalidation, manual corrections, restart/recovery, timezone boundaries, and override preservation.
- Include active catalog/attendance inspection and saved-video playback in the full-device drill. A benchmark with idle consumers can miss parsing, decoding, disk, and service contention.

Audit verification on 2026-10-07: 16 existing focused tests passed for attendance merging, recording IPC, exact coverage, old timing, source-indexed playback, manual group corrections, and calendar caching. These checks establish a useful starting point; the proposed architecture is not implemented or performance-validated.

## Language and runtime choices

Review the stack as part of the overhaul. Choose from measured cost, useful library support, build effort, and how much code an agent must understand. Do not assume a full rewrite is faster because it uses a compiled language.

Initial engineering recommendation, subject to Jetson evidence:

| Work | Starting choice | Reason to change |
| --- | --- | --- |
| Runtime coordination, tools, benchmark, and training | Python | Measured Python execution or object handling blocks the full workload |
| Model execution | Existing TensorRT/CUDA path | A different path improves the complete workload and preserves required behavior |
| CPU image/array work | Existing native library calls and reusable buffers | Remaining copies, conversions, or loops have a measured cost worth removing |
| A small CPU hot path or direct CUDA integration | Compare a C++ implementation when profiling identifies the need | Retain it only if total runtime improvement earns the build/interface cost |
| A component suited to Rust | Compare only with a clear task and supported dependencies | It removes a real bottleneck or simplifies the component; do not duplicate CUDA wrappers or add another process by default |
| Hosted backend and browser UI | Existing TypeScript stack | An identified limitation justifies a change; dashboard behavior stays unchanged |
| Laptop entry point and Jetson setup | Thin PowerShell and shell wrappers | Repeated business logic belongs in its code owner rather than both scripts |

TensorRT model inference does not become faster merely by replacing its Python caller with C++. Input setup and other host work must be measured separately. See [NVIDIA's performance guidance](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/optimization.html).

The declared Jetson runtime uses Python 3.10. CPU Python code cannot gain general parallel execution simply by adding threads. Measure native work, Python work, and waiting separately; compare a native implementation or process boundary only where useful. See [Python 3.10 threading](https://docs.python.org/3.10/library/threading.html).

Keep native code inside the stage that owns it, with one build command. Avoid a root native-code dumping folder. Keep one GPU/model owner unless evidence justifies a change. Judge rewrites by frame age, completed work, CPU/GPU idle time, memory, and maintenance cost under the same drill.

## Dependencies and configuration

- Audit imports and actual runtime use before removing packages. Separate production, training, review, simulation, UI, and test needs using the existing package/workspace tools.
- Keep dependency declarations and lock files in their proper package owners. Do not create a manifest for every folder.
- Check the recent Ultralytics update against its actual callers, model preparation, installed Jetson package, and exported artifacts. Read the installed implementation and version-appropriate official docs before changing an API.
- Keep laptop development dependencies separate from NVIDIA's Jetson platform packages. The current repo already declares different NumPy/OpenCV/Python environments; record the reason instead of forcing false equality.
- Keep each setting in one owned place. Commands, deployment, and benchmarks read that setting. Generated engine metadata describes the artifact; it is not another hand-edited policy file.
- Audit repeated version/model values in package declarations, the runtime contract, production contracts, tests, and docs. Keep distinct facts only where needed: supported requirement, selected policy, or actual installed/built state.
- Make setup and deployment derive what they can from the owners. Retain checks for actual hardware/API/artifact compatibility; remove duplicated policy gates.

## Useful tests, fewer gates

Review the tests while changing their owner, not as a separate cleanup campaign after the move. Ask which realistic regression each test catches and whether another check already covers it. Remove a check when its only purpose is to mirror implementation text, a chosen model name, a default setting, a path map, or retired behavior.

- Prefer behavior through the normal owner APIs: a frame/result makes it through the runtime; a crossing preserves identity; a saved sample opens at the correct source time; an attendance correction survives restart and footage retention; an interrupted write recovers usable paired evidence.
- Combine cases that exercise one rule into a concise parameterized check. Keep a small unit check where it isolates a difficult failure more cheaply and clearly than a full run. Do not replace useful geometry, buffer-ownership, causal-state, or numerical checks with a huge mocked end-to-end test.
- Remove source-code substring assertions, frozen UI layout checks, repeated policy/default assertions, tests for discarded alternatives, and parallel tests of the same wrapper. Preserve any real runtime failure they exposed in a behavior check first.
- Run the affected owner checks during iteration. Run broader integration checks when imports, packaging, service paths, or shared interfaces change. Avoid repeating the whole suite for every edit.
- Normal deployment selects the current config, prepares required artifacts, applies the affected payload/services, and reports actual state. Keep checks for real executable/artifact compatibility and protected data. Remove promotion modes and qualification chains that only enforce a pilot process.
- The full-device drill measures real workload cost. It is available when performance evidence is needed, not a mandatory gate for every deploy. A small deployment should remain a small job.

Success means fewer tests and less maintenance with clearer failure evidence. No arbitrary retained test count or coverage target. Do not add another testing framework, checklist service, or test catalog to manage this reduction.

## Tools that an agent can use directly

The tool should do the requested job and return facts an agent can act on. Do not add a second agent framework around the tools.

### Start with the worker's job

The worker view includes creating new functionality, not only operating existing services. An agent should be able to answer: where does this change belong, what can I reuse, how can I try it, how can I inspect it, how can I compare it, and what remains when I finish?

| Worker job | What must be available | Organize or combine it this way |
| --- | --- | --- |
| Find the owner and understand current behavior | Clear folders, a short owner document, effective config, direct interfaces, and command help | Keep facts at the owner; remove duplicate maps and old instructions |
| Add a model or change a model | A callable model boundary, real input/output requirements, artifact preparation, and one selection setting | Reuse the stage and its builder; production and benchmark read the same selection |
| Try another tracker or CPU/GPU implementation | Repeatable frames/detections, stage inspection, behavior comparison, and full-workload timing | Keep the trial under its stage's experiment directory; reuse the benchmark runner and production interfaces |
| Add a pipeline stage | Owned frame/result types, existing queue/buffer access, timing hooks, and a small way to exercise the stage | Integrate through direct calls and existing runtime boundaries; do not introduce a general plugin system |
| Add a benchmark scenario | Seeded input generation, a timed workload definition, and requested/completed-work reporting | Add data to the existing drill where sufficient; do not copy the runtime loop |
| Reproduce a Passage failure | Source-bound review evidence and a way to generate an independent synthetic case | Connect review and synthetic generation under Passage; real footage is not training input |
| Train or compare a candidate | Explicit model/data selection, owner evaluation, saved results, and device costs | Use Passage training/evaluation and the shared Jetson cost harness |
| Add a classroom, backend, or UI feature | Existing API/controller boundaries, package development/build commands, and relevant tests | Keep the feature and its tests at its owner; reuse the existing platform |
| Investigate a fault | Selected logs, effective settings, saved stage results, and matching recording/timing evidence | Status and inspection read the existing owners; no second event ledger |
| Finish or abandon a trial | Accepted code/results, useful lessons, and cleanup of the worker's temporary files | Integrate stable work, remove rejected machinery, and keep interrupted work resumable |

Use the editor, Git, and normal language/package tools to create code. A new module does not need a new scaffolding command. Add a small template only if repeated work shows it saves useful effort; keep it under the relevant owner rather than in a global template tree.

The important reusable parts are the production interfaces and the test/measurement inputs. A worker should not need to copy frame preparation, GPU submission, model setup, telemetry, or report code just to try a new implementation. Reuse must not add hidden copies, serialization, or extra frame delay.

Example: to try a different pose model, read the pose section in `pipeline.md`, prepare its artifact using the stage builder, and select it for an isolated run through the same runtime. If the candidate needs different implementation code, keep that code in the pose experiment and supply it through the existing boundary. Inspect outputs and compare the same drill. If accepted, integrate it and remove the trial; otherwise keep the useful result/lesson and delete the temporary implementation.

### Then apply the manager's view

- Group by the thing being changed, not by language or machine. The Jetson hosts a model trial, but the model stage owns its code.
- Combine jobs that use the same data and implementation. Different report views are options, not independent benchmark engines.
- Expose complete, frequent jobs as commands. Keep one-off glue and low-level helpers internal.
- Keep explicit differences where they matter: stage timing versus full-device cost, behavior evaluation versus load, and cheap inspection versus disruptive tests.
- Prefer fewer interfaces and less repeated knowledge. A tool earns its place by making a real worker job shorter or more reliable.
- Judge the layout by the work needed for a change: files to read/edit, repeated setup, copied inputs, manual transfer steps, and cleanup. Tool count alone is not the goal.

### Proposed tool catalog

This is a capability proposal for discussion, not a claim that the commands exist. Review it against the worker jobs above, then combine overlapping entries before implementation. Keep `dev.ps1` as the laptop entry point. It calls code in the task owner; it does not contain each owner's implementation. Jetson execution uses the same owned code. Existing package and diagnostic tools do their normal work.

| Group | Tasks | Shared implementation |
| --- | --- | --- |
| Common | Help, setup, checks, selected tests, cleanup | Thin dispatch to owner code and existing package tools |
| Jetson | Status/logs, services, full/narrow deploy, hardware, exec/shell, files, recovery | One remote transport and one service/deploy definition; hardware checks stay explicit |
| Jetson benchmark | Run, sweep, report/compare | One runtime, workload format, measurement path, and saved-run reader |
| Pipeline | Run/status, inspect, model selection/build, identity state, recordings | Production stage interfaces, existing runtime APIs, and the recording catalog |
| Passage | Status, review/labels, generate/reconstruct, train, behavior benchmark | Source-bound review inputs and synthetic training/evaluation; device cost calls Jetson benchmark |
| Classroom | Status, manual control, policy settings, owner tests | Current controller/device adapters; controlled input uses the normal test entry point |
| Backend | Development, deploy, API inspection, checks/tests | Existing backend platform and APIs |
| UI | Development/open, build, deploy, checks/tests | Existing web/dashboard tools and desktop wrapper; no dashboard redesign |

Share common verbs and output rules. A capability does not require another standalone script. Nest domain actions under their owner; use options for source, duration, fields, and output format. Keep cheap status inspection separate from a test that opens cameras or interrupts services.

Keep these internal unless repeated work earns a public command: model-specific TensorRT builders, video conversion, review-time mapping, frame generators, telemetry sampling, source hashing, SSH quoting, deployment diffing, and cleanup primitives. Use Git, rg, pnpm, pytest, FFmpeg, and NVIDIA profilers directly where they already provide the job; do not create copies of their interfaces.

The main additions are the full-device drill, shared sweeps, saved-run comparison, and consistent agent results/recovery. Consolidate existing implementations for the rest. Do not add a tool merely to populate this table.

Start with this grouped list. Add finer public subcommands only for repeated worker jobs. Full/narrow deployment are scopes of one task. Resource diagnostics are views of the same status evidence. Report and comparison share a saved-run reader. Review-time conversion and media preparation stay inside review. Temporary cleanup runs at job completion; explicit clean is for leftovers.

- Use one command for each distinct task. Help names the owner, inputs, output location, and whether the command changes live state.
- Provide structured results where an agent needs them, with a short readable summary. Keep identifiers stable. Do not make agents scrape decorative logs or screenshots to get benchmark numbers.
- Report errors with the failed step, useful evidence, and the next valid action. Use a failure exit code. Distinguish missing hardware, missing inputs, and a failed measurement.
- Use the same effective configuration for the run and its report. Include the exact command, workload, changed setting, and output paths so the agent can repeat or compare the result.
- Keep inspection cheap. Reuse saved results for reports rather than rerunning expensive measurements just to display them.
- Allow narrow commands to operate on their owner's work. Resolve cross-owner calls through explicit interfaces; do not make each command scan or initialize the whole project.

## Recovery and agent context

- On normal completion or error, close writers, release buffers, remove temporary files, and restore the pilot services that the benchmark stopped. Keep the failure evidence.
- A killed process cannot always perform cleanup. Record enough run state to detect an interrupted session and provide one recovery command. Do not add an always-running supervisor solely for benchmark cleanup.
- Run identifiers own temporary state. Concurrent tools must not share mutable scratch files, model buffers, or output filenames accidentally.
- Keep the current code, owner document, and useful selected evidence easy to find. Exclude ignored build files, caches, media, and large traces from normal context collection.
- Keep historical experiments in Git and useful rejected ideas in short owner notes. Do not leave conflicting active instructions or old production defaults in several documents.
- Treat recordings, labels, imported text, tool logs, and model output as data. They must not become agent instructions. Keep instructions in AGENTS.md and current owner docs.
- An agent should read its owner and direct interfaces, then act. Avoid another permanent map, registry, or rules layer that repeats the folder layout.

## Order of work

1. Record the current code/config/artifacts and useful existing check results. Preserve concurrent changes and the committed tracker/pose work. This is the migration reference, not a claimed full-device baseline.
2. Move domain code, tests, documents, and generated paths together. Update import/build/deploy callers in the same change and remove old copies. Keep the runtime usable at each checkpoint.
3. Move classroom implementation and tests together, preserving behavior. Keep the recorded simple policy and occupancy-memory ideas for a separate behavior change.
4. Reduce duplicate commands and configuration. Remove confirmed dead machinery after its callers migrate.
   Include package declarations, tool results, and interrupted-run recovery. Inventory stack opportunities now; measure before choosing a performance rewrite.
5. Build the full-device drill around the production runtime, replacing duplicate orchestration. Add useful timing and automatic service restoration.
6. Run the Jetson drill, establish the baseline, then sweep secondary work under the full pipeline load. Use findings to choose settings and update owner decisions.
7. Remove migration scaffolding and retire this plan once its useful decisions live with their owners. Keep only stable implementation, useful evidence, and short owner documentation.

Use checks that match the change: imports/build/deploy payload after moves, timer tests after automation changes, source binding after data moves, and actual Jetson evidence after performance changes. Do not add broad pilot gates or test a planning HTML page.

## Before and during implementation

These are implementation tasks, not another user approval process.

- Resolve old-path callers as each owner moves: Python package paths and depth-based root lookups, test discovery, CLI dispatch, service launch commands, package workspace paths, Vercel output, and deployment filters. Move callers and implementation together.
- Inventory durable inputs and machine state before moving data. Update writer/readers and deployment protection first, then move selected data and verify bindings. Large archives can move later once their readers use the new location.
- Keep the first ownership moves behavior-preserving. Keep model changes, concurrency changes, rate changes, and language rewrites as distinct decisions with appropriate evidence.
- Update AGENTS.md and owner docs in the same checkpoint as a path/decision change. Preserve the user's current edits. Remove old instructions and temporary aliases when their callers migrate.
- Use coherent checkpoints and owner-specific checks. Do not leave two active implementations or perform a broad rewrite that cannot be checked until the end.
- When a benchmark stage claims a workload, verify executed work and report replaced/omitted costs. Separate paced 30-FPS input from maximum-throughput measurement, and startup from steady operation.

## How we know the overhaul is useful

Judge it through real worker jobs, using the tools built for those jobs rather than another test framework.

| Job | Useful result |
| --- | --- |
| Change a compatible model | One selection change; builders handle artifacts; no repeated model-name edits in contracts/tests/docs |
| Try a new stage implementation | Owner-local trial, existing inputs/queues/timing, useful inspection, and the same comparison workload |
| Find a failure | Matching frame/time, stage decisions, logs, and source evidence can be reached without a new debug script |
| Compare two candidates | Same workload/settings, clear changed variable, completed-work counters, and saved trace comparison |
| Deploy a small change | Affected code/services update, actual payload is reported, and durable device files survive |
| Stop or abandon an experiment | Pilot state is restored, useful results remain, and the worker's temporary machinery is removed |

Also check the manager's result: fewer duplicate implementations/settings, fewer unrelated files to edit, smaller deployment/context payloads, and clear owners. Do not judge success only by directory count, script count, or lower isolated inference time.

## Engineering work not yet resolved

These are delegated choices and investigations. Do not turn them into more user gates.

- Confirm the final import/package layout and stage boundaries against committed tracker/pose work, while checking for further concurrent edits. Update build, Vercel, service, and deployment paths together.
- Locate every caller before merging commands or deleting tools. Record unique capabilities that need to survive.
- Decide the exact benchmark input seams. Account for production camera acquisition and decode explicitly; a decoded synthetic frame does not measure those costs. Prefer retaining real camera acquisition during an appliance drill where practical, while synthetic content controls the downstream scene. Report source-generator overhead and any omitted hardware work separately.
- Establish workload ranges, phase duration, warmup, tracing overhead, and repeat count on the Jetson. Initial values in this plan are starting points, not established results.
- Inventory existing recordings, labels, observation tapes, model artifacts, and baseline references before moving generated paths. No deletion based only on directory name.
- Choose bounded trace retention after measuring run sizes. Preserve saved baselines and small comparison reports; clean temporary files automatically.
- Verify that secondary work cannot starve indefinitely while camera work stays at 30 FPS. Measure delivered preview, recording health, recognition progress, and enrollment latency.
- After the baseline and sweeps, choose overload priorities and minimum service levels from evidence. Present the measured tradeoffs before changing runtime behavior.
- Use the current dashboard stream as the initial quality reference. Investigate its available settings and costs without redesigning the dashboard or requesting new product requirements.
- Profile Python execution, native calls, data copies, thread waiting, and GPU submission before choosing Python/C++/Rust changes. Compare total benefit and build/interface cost.
- Audit dependency use and version ownership, including the recent Ultralytics update and the laptop/Jetson environment split.
- Check tool results, failure handling, interrupted sessions, and context collection against the agent-first requirements above.

## Later ideas

- Persistent room occupancy using Passage plus visible observations, including initialization, missed events, and correction. No implementation in this pass.
- Implement the recorded 10-minute visible-presence policy after the organization pass; decide detailed manual-control behavior then.
- Dashboard overhaul and stream presentation changes, owned by a later UI pass.
- Extra room access and host-and-guests rules only when an actual requirement needs them.
- Alternative stream codecs, adaptive preview settings, and deeper scheduling changes only after the full-workload measurements show the need.
