# Passage

Passage detects anonymous doorway entries and exits. Start at the [research checkpoint](#research-checkpoint), then follow the loop below. `training/` owns synthetic data and fitting, `benchmark/` owns scoring and trial receipts, and `review/` owns visual truth and saved observations. The Passage root owns streaming inference.

## Research rules

- **Train, calibrate and select on synthetic data on the development laptop only.** This includes custom runners and threshold or decoder tuning. Real pixels, labels and observation tapes are for failure diagnosis and evaluation. Use them to identify what to simulate. Keep training targets and parameter choices synthetic.
- **Keep the Jetson recording and serving production.** Read its archive for research. Run accuracy replay on the laptop. Defer Jetson profiling, optimization and deployment until there is an accuracy winner worth preparing for the pilot.
- **AI visual review is the default.** Review pixels and save truth before opening baseline or challenger predictions on a blind cohort. Defer unclear intervals. Keep footage in the existing protected archive and local review cache. Keep names, appearance and cross-camera identity out of Passage.
- Change the simulator, perception, architecture, size, objective, decoder or settlement when the evidence calls for it. P065 is the control. Use the laptop compute needed for a strong test.
- Work on `main`. Check status and worktrees. Use `dev.ps1`, keep generated files in the owner's ignored `output/` and put live code trials in `experiment/<question>/`. Integrate reusable work, retire closed trials and protect labels, observations and footage.

## Goal and scoreboard

**Reach at least 99% precision and 95% recall on fresh, candidate-blind reviewed real data.** Measure the headline on preselected clock windows across at least three school days and 200 truth crossings. Review the whole usable span, including the gaps between crossings. Cover both directions and close or crowded traffic. Also check at least 100 reviewed hard-negative intervals, including footage outside the normal review filter. Report deliberately enriched stress samples separately so their mix cannot drive headline precision. Report usable and deferred time, the actual counts and the coverage limits.

**First milestone: 96% precision and 93% recall.** On the current 262-truth suite this would require at least 244 matched crossings and at most 10 false events. The final bar on that suite would require at least 249 matches and at most two false events. These counts show the size of the gap. The known suite is a regression check. Use a separate fresh cohort to confirm progress.

P065 is the production baseline. Its retained score is **229 TP / 23 FP / 33 FN, 90.87% precision / 87.40% recall**, with 10 duplicates and six wrong-direction events. The suite has 267 sessions, of which 237 count in the aggregate. See the [baseline receipt](benchmark/receipts/birth-backed-role-quantization-20261103.json).

A useful step below the milestone needs a repeatable reduction in real errors and the target gain set before evaluation. Report TP/FP/FN, precision/recall, duplicates, wrong direction, and coverage by day and failure slice. Inspect added errors and delay. Protect both directions and hard negatives. Count synthetic results, infrastructure fixes and isolated real hits as evidence for the next decision. Update the accuracy scoreboard only after independent real confirmation.

## Research checkpoint

- **Baseline:** P065. A 2026-11-08 truth-frozen native-rate diagnostic slice produced 3 TP / 1 FP / 2 FN with one duplicate across five crossings; three complete no-crossing controls were clean. One miss is a supported low-score exit, one is an entry with no destination-arrival edge, and the false event is a churn duplicate. This slice is trigger-selected diagnosis only, not headline precision evidence. [Fresh census](benchmark/receipts/fresh-trigger-diagnostic-p065-20261108.json)
- **Acquisition:** The preselected November 4-6 clock cohort had no prediction-independent footage at or above the 10 FPS evaluation floor. The existing bounded recorder audit is enabled again for weekday school-hour collection; keep the final 99%/95% claim blocked until at least three fresh school days, 200 truth crossings and 100 hard-negative intervals are reviewed. [Clock selection](benchmark/receipts/fresh-clock-cohort-20261108-selection.json) · [Capture change](benchmark/receipts/fresh-audit-capture-20261108.json)
- **Open question:** Can the preregistered anonymous source/destination confidence-mismatch relation recover supported handoff exits without recreating 9301's dense/churn false-event and duplicate debt? The larger reviewed census still makes below-threshold exits the largest known miss class; the fresh slice confirms that mechanism and also shows a separate support-missing entry that this trial is not expected to solve.
- **Active trial:** 9401 is frozen before fresh synthetic generation. It keeps 9301's guaranteed-negative supervision, FIFO, ambiguity gate, decoder, thresholds, selector and gates; the only representation change is `abs(destination_confidence - source_confidence)`, producing a 25D transition token with 464 trainable residual parameters. Fresh seeds are 2026129401/9402/9403/9404. P065 remains production. [9401 freeze](benchmark/receipts/handoff-transition-confidence-mismatch-9401-v1-freeze-20261108.json)

## Research loop

1. **Find the biggest real error source.** Start with `validate passage status`, the audited baseline report and the Jetson review queue. Use a recent blind batch to test whether the old failure mix still holds. Review false events as well as misses. Separate acquisition or missing observations, detection/tracking, feature packing, scores, and decoder or settlement. Rank by observed frequency and impact. Identify the owner that can remove the error.
2. **Build a synthetic reproduction and controls.** Reproduce the same *model-visible* failure, from visibility and source timing through detection, track churn, packing and settled events. Use procedural people and trajectories with matched no-crossing and confusable crossing cases. Vary density, movement, occlusion, cadence and unrelated activity. Use `training/reconstructions/` for reusable family specs, `validate passage render --help` and `render-busy --help` when the rendered perception path matters, and the existing runtime replay for settled-event checks.
3. **Make one strong bet.** Choose a change capable of closing a material part of the gap. Estimate how many real errors it could remove. If the simulator omits the failure or makes it too easy, fix the data first. If the representation loses distinctions, change the representation or objective. Name the decision a diagnostic will settle before running it. Reopen a failed family only with new evidence that addresses its failure.
4. **Give the bet a fair laptop run.** Keep one heavy train or benchmark job at a time. Start with a small end-to-end run through the actual launcher before spending hours. Use the measured worker defaults and `dev.ps1 passage-job` for job status. Separate synthetic train, selection and untouched holdout seeds. Use settled outcomes and broad controls. Choose a budget and stop rule appropriate to the learning curve. Let plausible improvement develop, and stop early for a demonstrated invariant failure or when the evidence rules out the intended trade. An interrupted launch is an operational result.
5. **Freeze and compare.** Before scoring real, commit the candidate hash, code/config, baseline, reviewed scope and bindings, and the minimum worthwhile gain and maximum allowed regression in event counts. A causal laptop implementation can establish accuracy. Verify parity if batch and incremental paths differ. Compare once with the same source timing and settled-event scorer. Use the observed failures to choose the next mechanism and select the new candidate on synthetic data.
6. **Decide and loop.** Confirm a winner on a separate fresh cohort with selection and truth blind to predictions. Set aside fresh days or blocks before diagnosis and only score them after the freeze. Keep results for the known and fresh cohorts separate. If a branch stalls, close it, record the mechanism and choose the next largest measured bottleneck. Report the best real score, evidence limits and next decision when handing off. Continue until the accuracy goal is met or a specific missing input prevents progress.

### What earlier attempts taught us

- **Accepted settlement change.** Birth-backed timing recovered three reviewed crossings with the same FP count. Reacquisition had looked like a new arrival under the broader rule. Inspect support ownership when the proposal already exists. [Accepted result](benchmark/receipts/birth-backed-role-quantization-20261103.json)
- **Real transfer failed.** V57 passed synthetic selection, then gained 3 TP and added 7 duplicate false events on the known suite. Its real run started before the freeze commit. Exercise repeated support and dense track churn in synthetic controls. Score settled event time and keep endpoint metadata independent of matching. [Real result](benchmark/receipts/temporal-set-exit-decoder-v2-reviewed-real-result-20261106.json) · [Scorer check](benchmark/receipts/replay-scoring-invariance-20261106.json)
- **Synthetic tradeoff.** 9301 gained +3 handoff TP only with rising false events and duplicates. Its best safe epoch gained +1 and it stopped before independent dev and real. Fresh field evidence and a distinct solution for event ownership or ambiguous input would justify revisiting this family. [9301 closeout](benchmark/receipts/handoff-transition-9301-closeout-20261107.json)
- **Timing and ambiguity.** Outside birth arrived after the supervised window in 20 of 29 synthetic P065 misses. Under dense churn, unrelated losses and births can look like handoffs. Verify timing and pair real mechanisms with synthetic controls that contain unrelated arrivals and label-independent track churn. [Timing audit](benchmark/receipts/handoff-lifecycle-timing-v1-result-20261106.json) · [Routed count](benchmark/receipts/track-routed-window-count-v1-result-20261105.json)
- **Operational failure.** 9001 started before the tracker config was staged and produced no validation or model evidence. Smoke the actual launcher with its worker paths and inputs before a long run. [Staging failure](benchmark/receipts/handoff-transition-compact-pair-relation-9001-staging-failure-20261107.json)

Search by mechanism with `rg --files pipeline/passage/benchmark/receipts | rg 'handoff|continuity'` or `rg -l -i 'reacquisition' pipeline/passage/benchmark/receipts`. Read the result or closeout first and follow its inputs only as needed. Use `git log -- pipeline/passage` for source history. The pre-cleanup tree at `6660c766` contains the retired launchers.

### Close the attempt

Record each distinct attempt in `benchmark/receipts/<mechanism>-<trial>-YYYYMMDD.json`. Keep retries and their outcomes in the same receipt when they test the same intervention. Preserve older evidence as recorded. A useful receipt answers four questions:

1. **What changed and why?** Link the real failure or evidence gap, the control and what would falsify the bet.
2. **What ran?** Bind the source revision, launcher and inputs or seeds. State which splits were opened and how to rerun the deciding check.
3. **What happened?** Give paired counts and the decisive slice or exact launch failure. Record the `decision` (`accepted`, `rejected`, `invalid`, or `interrupted`), `reason` and evaluation stage. Mark measurements that never ran as unmeasured.
4. **What changes next?** Name the lesson, what would justify revisiting it, and the next best action. Link supporting evidence and discard disposable scratch.

Commit and push one coherent decision at a time. Put the outcome and reason in the subject, then explain the decisive evidence, why it matters and what to rerun in the body. Fold together setup, launch and routine recovery edits. Preserve the pre-real freeze as a separate earlier commit so the comparison has a verifiable chronology.

### Laptop commands

~~~powershell
.\dev.ps1 validate passage status
.\dev.ps1 validate passage train --help
.\dev.ps1 validate passage bench --help
~~~

For a full comparison, snapshot the canonical manifest before new review saves can change it. Freeze the selection and bind the audited labels and source observations in the receipt. To score a subset, pass the same repeated `--session ID` arguments to all three commands, or use a snapshot with only the selected rows. Relative paths in a snapshot still resolve from the repo root.

~~~powershell
$out = 'pipeline/passage/benchmark/output'
New-Item -ItemType Directory -Force $out | Out-Null
$suite = "$out/frozen-suite.json"
Copy-Item pipeline/passage/review/labels/passage_current_real_benchmark.json $suite
.\dev.ps1 validate passage bench --manifest $suite --audit --report "$out/audit.json"
.\dev.ps1 validate passage bench --manifest $suite --report "$out/baseline.json"
.\dev.ps1 validate passage bench --manifest $suite --scene-crossing-model pipeline/passage/training/output/candidate.pt --report "$out/challenger.json"
~~~

Check `valid`, warnings, `trace_status` and eligible counts before scoring. On a new checkout, restore missing frozen observations with `dev.ps1 jetson pull <trace_dir>` using the exact repo-relative manifest path, if the Jetson still has them. Audit again after restoring. The baseline command uses the local production config. Before quoting deltas, match the manifest hash, selected sessions and per-session label hashes across both reports. Replay scores reviewed spans and omits live worker drops. Use per-session outcomes and observation, score and support diagnostics to locate failures.

## Recording review

### What the archive covers

The recorder retains ordinary background at 2 FPS and usually saves paired-contact events at 15 FPS. It has a short high-rate lookback and post-roll. Degraded capture can be slower. The normal review queue selects paired detections whose boxes reach 95% of image height within two source seconds. A person can cross without meeting that filter, and unrelated inside/outside activity can meet it. Low-rate frames, unavailable inside vision, queue drops and expired retention can all hide events. See the [recorder policy](../pipeline.md#recording-and-telemetry).

Start with recent weekdays while the short DVR window still has usable evidence, then work through the retained backlog. Alongside contact-selected positives, sample complete candidate-blind time blocks with single-camera contact, no paired contact, seated people, pass-bys, retreats and missing vision. Use `pull --session ID` for full source footage and neighboring files when a crossing spans a boundary. Use the existing blind catalog to find off-filter sessions by day.

~~~powershell
.\dev.ps1 jetson passage-review status
New-Item -ItemType Directory -Force pipeline/passage/review/output | Out-Null
.\dev.ps1 jetson passage-review catalog --date YYYY-MM-DD > pipeline/passage/review/output/catalog.json
~~~

Select headline blocks by clock before seeing activity, contact or predictions. Record what was retained, sampled, reviewed and deferred by day, actual per-camera cadence and acquisition stratum. Below 10 source FPS or with unclear provenance, use the result for diagnosis. Periodic high-rate audit capture is paused. Use the existing bounded recorder audit on school days to fill the gap left by trigger-based capture. Check its input-availability filter and account separately for intervals lost to unusable vision. Measure written cadence, usable camera time, gaps, drops and retention before expanding collection. See [recorder operations](../../jetson/jetson.md#automatic-recording).

### Review loop

1. Check `.\dev.ps1 jetson passage-review status` for the day and `inspect` for ready cached footage. Run `.\dev.ps1 jetson passage-review pull --date YYYY-MM-DD --count 6 --watch` in a background terminal. It refills the buffer as saves retire packages. Stop it when the review batch ends.
2. Open the supplied synchronized video or all chronological image pages. `inspect --session ID --format image --sheet` creates a contact sheet and returns the next-page command. Use the image path when the agent cannot play video. Check ambiguous transitions with `refine --session ID --start S --end E --inspection-fps 8` or `--crop X Y WIDTH HEIGHT`. Refine times are player seconds. A slow view cannot recover absent source frames.
3. Label and save through the normal CLI. Inspect pixels before opening any predictions or candidate-selected diagnostics. Save completed review batches and commit/push the labels with their coverage. Keep the canonical manifest and saved observations. Review media under `review/output/video_reviews/` is disposable.

### Labels and saving

**Left is outside; right is inside.** Label one traversal per person, including close or repeated crossings. Simultaneous visibility and temporary disappearance can both occur. Use `count` for inseparable groups. The burned-in **F N** is the original source frame. Enter integer `start_frame` and `end_frame`, with equal bounds for one frame or a range for uncertainty. Player time and page indexes are for navigation. Do not label skipped gaps. Fetch neighbors or defer clipped events.

Optional `tracks` links visibly verified camera-local segments using `{ref,start_frame,end_frame}`. Split at ID switches or track reuse. Leave uncertain ownership out and still label a clear traversal. This is review truth. Live routing never reads it.

~~~powershell
$json = @'
{"sessions":[{"session_id":"SESSION_ID","media":"CLIP.mp4","decisions":[
  {"truth":"entry","start_frame":120,"end_frame":150,"tracks":[
    {"ref":"T4","start_frame":100,"end_frame":135},
    {"ref":"T7","start_frame":136,"end_frame":165}
  ]}
]}]}
'@
.\dev.ps1 jetson passage-review save --decisions-json $json
~~~

Save multiple sessions together. Use `reviewed_media` to list all watched original clips in a multi-clip package. For a fully watched negative clip use `{"truth":"no_crossing","whole_clip":true}`. Otherwise label only watched absence intervals. Use `{"action":"defer","reason":"insufficient_evidence","whole_clip":true}` or explicit bounds for an unclear interval. Across a native PowerShell process boundary use `--decisions FILE` or stdin with `--decisions -` to preserve JSON quotes.

Save validates media and source-frame bounds, retains labels and anonymous source-bound observations, updates the canonical benchmark, then removes disposable review media. Failed saves preserve the footage. Use the CLI for changes to truth and review state. Frozen observations can replay perception failures when original pixels are unavailable. They cannot establish new visual truth. The recorder owns original footage and its [retention rules](../pipeline.md#recording-and-telemetry).

## Runtime and deployment

`scene_crossing.py` owns causal sampling and local track histories. `settlement.py` owns the bounded event decision path. The runtime uses anonymous camera-local IDs for continuity. Identity enrichment, when available, attaches only after settlement via the supporting endpoint tracks. The live worker is bounded and reports drops and lag. Excluded input weights can regrow when an expert is unfrozen. Verify input invariance and incremental behavior for changes that touch those contracts.

After selecting an accuracy winner, use `.\dev.ps1 jetson passage-benchmark --help` for an off-path first measurement. The existing allocation is 7 ms mean / 10 ms p95 per paired-camera update, zero Passage drops, no sustained queue growth and worker lag at most 50 ms p95 under busy validation. Optimize and verify the exact deployable payload then. If optimization changes event behavior, repeat the applicable accuracy checks. For production deployment use the [Jetson runbook](../../jetson/jetson.md). Its fixed video benchmark is a runtime diagnostic with partial labeled coverage.

