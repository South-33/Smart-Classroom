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
- [ ] **Prove at least 30 processed FPS on each of the two physical cameras in the unchanged normal, busy and overload phases.** All requested work must complete: actual detector, pose, PAD and identity models; **96/96 enrollments**; complete useful recordings with zero dropped pairs or failed sessions; requested local viewers with zero measured client failures; restored production services. Do not omit work to increase the counter.
- [ ] After passing the physical workload, review the whole repo once more: command/help entry points, owner boundaries, unused paths, data protection, tests and docs. Run relevant tests, full `dev.ps1 verify`, full Jetson deployment/alignment and health, confirm a clean `main`, commit/push, retain the useful evidence with owners, and remove this plan.

## Open physical performance limit

Full fixed reference: [`benchmark-cleanup-reference-20261008.json`](jetson/receipts/benchmark-cleanup-reference-20261008.json), collected run `jetson/benchmark/output/cleanup-final-reference`. Normal/busy/overload processed FPS per camera: **17.65 / 11.20 / 6.09**. The complete reference finished 96/96 enrollments, 958 recording pairs, eight complete recording sessions, no recording drops and no measured client failures. It is the comparison baseline, not an acceptance result.

Current Jetson profiling: [`benchmark-primary-limit-20261008.json`](jetson/receipts/benchmark-primary-limit-20261008.json). Tracking plus same-frame pose takes a mean **30.23 / 38.87 / 66.38 ms** per two-camera batch in normal/busy/overload. **30 FPS/camera requires an average batch period at most 33.3 ms** including recognition and publication. TrackTrack association and face geometry are CPU-heavy; low total GPU percentage does not establish a GPU roofline. The shorter function profile is incomplete and adds CPU overhead. Its FPS is not a capacity result.

Latest exact-output reduction: [`benchmark-primary-exposure-20261008.json`](jetson/receipts/benchmark-primary-exposure-20261008.json), collected run `jetson/benchmark/output/primary-exposure-slices-20261008`. Isolated 30-person exposure masking CPU fell by about 21–22%; **320** outputs match. Full workload finished 96/96 enrollments, 949 written pairs, eight complete sessions, zero drops/recording failures/measured client failures, all **64** source files SHA-256 verified and services restored. Normal/busy/overload processing remained about **17.73 / 11.20 / 6.00 FPS/camera**. No overall gain was established.

**Historical FPS audit (2026-10-08):** An October 5 live receipt reports 28.5–30.5 camera FPS, but has no matching scene/model timings for a controlled comparison. Production switched from SFSORT to TrackTrack in `d0c26bd` (October 6), overlapped same-frame pose and tracking in `1912796` (October 7), and added the synthetic full-device benchmark in `1fe32f2` (October 7). A traced-versus-untraced synthetic normal-scene diagnostic measured 17.81 versus 19.41 processed FPS/camera; tracing adds measurable overhead. A later live read showed physical delivery around 30 FPS, but prepared and processed rates around 25.5–26.5 FPS, with approximately 26.5 ms active batch processing and 9.3 ms scheduler wait. **Wait is not compute.** The camera reader's single outstanding lease holds up preparation until downstream consumers release the previous image; this ownership design dates to August, not the tracker switch. The synthetic benchmark is valid for comparing *identical* runs, but does not prove a real-scene regression relative to the older live snapshot.

**Timeline and measurement overhead:** The saved benchmark report exposes nanosecond-timestamped stage calls in 1/10/50/100-ms views and caller-thread CPU time; device CPU/GPU/memory points remain at their actual timestamps. The complete first instrumented run measured 12.92 ms monitor CPU per nominal 100-ms sample. Separating device polling from full once-per-second status reduced the frequent path to 3.29 ms CPU per sample; the separate status check still averages 58.75 ms CPU once per second. Both unchanged complete runs finished all 96 enrollments, clients and recordings, preserved services and passed SHA-256 collection (64/65 files). Rates were higher in the second run, but the comparison tool rejects a throughput attribution because **the measurement method changed**. The one-second system-wide process scan costs about 32 ms; a read-only Jetson test found an `os.scandir` alternative about 21.6 ms with matching stable process identifiers. See `jetson/receipts/benchmark-timeline-20261008.json`. Loaded 30 FPS remains unproven.

**Next engineering action:** First establish whether the October 6 tracker change caused a *real* throughput regression: replay the same retained physical pixels through pre-change and current production models on the same Jetson and runtime conditions, with stage tracing disabled, recording every source/frame-work difference. Check reader lease duration and prepared-frame losses separately from engine compute. Do not attribute all deficits to TrackTrack or to the benchmark without a matched A/B. Then profile a concrete tracker/face hotspot before writing native code. Keep exact track continuity, person/pose geometry and face/PAD decisions, and require a complete Jetson run before accepting a throughput claim. The current benchmark does not justify assuming a small wrapper rewrite will close the roughly fivefold overload gap. If no proven software path can, evaluate more capable supported hardware with the same workload; none is available in this checkout. Do not force unsupported clocks or silently reduce the work.

Useful device operations:

```powershell
.\dev.ps1 jetson benchmark run --output jetson/benchmark/output/<new-run>
.\dev.ps1 jetson benchmark collect <new-run>
.\dev.ps1 benchmark compare jetson/benchmark/output/cleanup-final-reference jetson/benchmark/output/<new-run>
.\dev.ps1 jetson health
.\dev.ps1 jetson alignment
```

Use the original scenario in `jetson/benchmark/scenarios.json`: 20-second warmup, seven 30-second phases with up to 30 people / 20 faces per camera and three viewers. Actual models run before controlled output replacement, after real camera capture/decode. It measures compute, not real-scene accuracy. Cloud delivery, classroom actuation and physical exposure-command I/O are outside the scenario; do not claim those tested. Preserve the original sources and reports. `benchmark collect` may release only SHA-256-verified duplicate synthetic media on the Jetson, never real recordings. If benchmarking interrupts the pilot, restore services before continuing.

## Outside this overhaul

Dashboard redesign, expanded Passage occupancy policy and new classroom behavior remain separate future work, not reasons to change the current selected behavior during performance evaluation. Their owners describe the current boundaries. Do not add them to this plan to manufacture completion.
