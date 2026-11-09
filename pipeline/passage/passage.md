# Passage

Passage detects anonymous doorway entries and exits. Start at the [research checkpoint](#research-checkpoint), then follow the loop below. `training/` owns synthetic data and fitting, `benchmark/` owns scoring and trial receipts, and `review/` owns visual truth and saved observations. The Passage root owns streaming inference.

## Research rules

- **Train, calibrate and select on synthetic data on the development laptop only.** This includes custom runners and threshold or decoder tuning. Real pixels, labels and observation tapes are for failure diagnosis and evaluation. Use them to identify what to simulate. Keep training targets and parameter choices synthetic.
- **Keep the Jetson recording and serving production.** Read its archive for research. Run accuracy replay on the laptop. Defer Jetson profiling, optimization and deployment until there is an accuracy winner worth preparing for the pilot.
- **AI visual review is the default.** Review pixels and save truth before opening baseline or challenger predictions on a blind cohort. Defer unclear intervals. Keep footage in the existing protected archive and local review cache. Keep names, appearance and cross-camera identity out of Passage.
- Change the simulator, perception, architecture, size, objective, decoder or settlement when the evidence calls for it. P065 is the control. Use the laptop compute needed for a strong test.
- Work on `main`. Check status and worktrees. Use `dev.ps1`, keep generated files in the owner's ignored `output/` and put live code trials in `experiment/<question>/`. Integrate reusable work, retire closed trials and protect labels, observations and footage.

## Goal and scoreboard

**Reach 99% precision and 95% recall on fresh, prediction-blind real footage.** First milestone is 96% precision and 93% recall. Measure headline accuracy on preselected clock windows. Review the complete usable span and report targeted hard negatives separately. Count missing footage and deferred intervals as coverage limits. Use independent AI visual review by default.

**P065 is still deployed.** On the current retained diagnostic suite it scores **232 TP / 24 FP / 35 FN (90.63% precision, 86.89% recall)** across 267 truth crossings in 245 aggregate sessions. A score of 249 TP and 10 FP would clear the first milestone on this suite, a gain of 17 TP and a reduction of 14 FP. The earlier **229 / 23 / 33** result used 262 truths. Compare candidate and P065 on the same frozen suite. [Current error census](benchmark/receipts/p065-current-real-error-decomposition-20261108.json) · [Earlier baseline](benchmark/receipts/birth-backed-role-quantization-20261103.json)

## Research checkpoint

- **State:** P065 remains deployed, with no qualified challenger or production change. Previous ownership, echo, early-arrival and anonymous edge-rescue trials closed after preservation, false-candidate or recovery gates failed. Read the receipts before reopening one; use `dev.ps1 passage-job` for research jobs.
- **Most useful evidence:** In 190 historical visually reviewed crossings with verified within-event track fragments, 167 have a source-to-destination track gap; 27 have at least one paired frame with no tracks on either camera. This is a track-observation gap, **not proof of optical invisibility** or a prevalence estimate for new school data. Do not treat source track IDs, gaps or neural peaks as verified physical ownership. [Handoff audit](benchmark/receipts/p065-reviewed-handoff-visibility-20261109.json)
- **Physical-information probe:** On eight *physically varied synthetic* P034 entry/no-crossing aliases, ideal anonymous projected body counts differed at a preselected timestamp under each of five simulated camera views while complete P065 inputs remained identical. In historical paired pixels, an approaching head remains visible in some trackless frames, but independent no-crossing activity also occurs on both sides. This is only evidence of a possible extra perception channel, not a camera calibration or qualified pixel model. [Projection audit](benchmark/receipts/p034-projected-body-visibility-information-20261109.json)
- **Rendered RGB gate:** Five individually rendered synthetic true-entry/no-crossing pairs retained identical P065 tracking inputs but had distinguishable anonymous image-flow patterns. However simple whole-image motion and left-edge motion vetoes failed the synthetic preservation gate: on these selected worlds, P065 emitted 4 TP / 4 FP / 1 FN; the left-edge veto would change this to 3 TP / 0 FP / 2 FN by deleting a real entry with unrelated inside movement. **Reject both vetoes**, not the potential RGB information channel. Historical pixels also show pre-track motion at a missed entry, but that cannot establish real accuracy. [Rendered RGB receipt](benchmark/receipts/p034-rendered-rgb-motion-preservation-v1-20261109.json)
- **P034 RGB source timing correction:** All five short RGB positive windows in that earlier motion-veto study ended **before** the physical partition crossing, even though the complete procedural worlds have one entry each. The procedural event gate still demonstrates that the scalar veto would delete a true event, but the corresponding short RGB windows demonstrate only *pre-crossing* image information, not visual confirmation of a transfer. The training truth is temporally phased; rendering raw, unphased actors without matching the phase can misalign physical truth by over one second. New event-centered renders must apply the same phase and verify all actors' physical plane crossings in the actual source frames. [Source-verified correction](benchmark/receipts/p034-rgb-window-physical-truth-correction-20261109.json)
- **Raw detector gaps:** In the historical, prediction-aware reviewed event intervals, untracked raw person proposals appeared in only 2 of 35 P065 misses (versus 11 of 232 correctly detected crossings). This does not support globally lowering person confidence or rescuing every raw box; the detector may be missing an optically visible person entirely. [Raw-proposal census](benchmark/receipts/p065-raw-person-handoff-census-20261109.json)
- **Pose-perception probe rejected:** Replacing the detector with a full-frame pose detector recovered a physically distinct synthetic actor that the ordinary detector missed, but lost another actor in a crowded exit. A 250 ms detector-event union added an FP with no TP recovery. Combining detections *before* one camera-local TrackTrack with fixed 0.65 IoU and pose-box priority recovered one selected true exit; on eight separately predeclared, source-verified historical synthetic scenes it instead changed **2 TP / 0 FP / 3 FN to 2 TP / 2 FP / 3 FN**, with two premature exits and no missed-crossing recovery. **Do not ship or retune either fusion** on those consumed scenes. [Source-bound comparisons](benchmark/receipts/pose-detector-pretracking-fusion-rejection-20261109.json)
- **Signed RGB motion has promise, not a deployable event head:** A fixed 3×3 spatial signed optical-flow field over six event-relative bins, without person detections, scored **5 TP / 1 FP / 0 FN** on five leave-one-physical-pair-out exit/retreat probes. Three newly rendered phase-aligned P034 entry/no-crossing pairs, all with an unrelated inside-edge sweep, produced **1 TP / 0 FP / 1 FN** on the two leave-one-out development pairs and **1 TP / 0 FP / 0 FN** on the separate reserved pair, with no holdout data used for training. The actor-specific crossing geometry was verified in every new rendered clip. This classifier currently needs an **oracle physical event timestamp** to center its window, so these are information tests, *not settled-event results or real accuracy*. [Signed-flow source-bound probe](benchmark/receipts/doorway-signed-flow-information-probe-20261109.json)
- **Causal signed-flow proposer rejected:** A source-frame-scanned optical-flow ridge head used only past camera frames at inference, with 1.2 s latency and a predeclared 250 ms physical event-time gate. On five previously consumed exit/retreat pairs, it scored **1 TP / 8 FP / 4 FN**. On three previously consumed P034 entry pairs it scored **3 TP / 0 FP / 0 FN**, but on **five genuinely new, phase-aligned physical-route/height/speed holdout pairs**, it scored **0 TP / 1 FP / 5 FN**. Training on seven of the eight now-consumed entry families did not recover the five varied paths (**3 TP / 0 FP / 5 FN** leave-one-family-out). **Reject the 3x3 flow/ridge head; do not retune its threshold on these consumed sources.** The oracle-centered RGB probe remains only an information test. [Predeclared source-bound causal rejection](benchmark/receipts/doorway-causal-flow-preservation-rejection-20261109.json)
- **Independent real capture readiness:** Before the November 10–13 frozen cohort, a read-only Jetson audit verified **all 12 November 9 marked audit recordings** were complete and sealed. Distinct source-frame cadence was about **15 FPS on both cameras** (minimum 14.9997 FPS; largest source gap 167.015 ms), with the recorder healthy and no storage pressure. The live Jetson timing module lacks the newer laptop cadence verifier, so the current exact verifier was streamed as a **read-only diagnostic**, not deployed. This confirms only November 9 capture quality; verify source cadence, missing spans and blind visual truth anew for the frozen cohort. [Source-clock preflight](benchmark/receipts/precohort-recorder-source-cadence-20261109.json)
- **Mask-supervised detector does not fix physical events:** The optional synthetic one-hot actor masks now provide validated visible-person boxes without cross-camera identities. Fine-tuning YOLO26n for 22 epochs improved person-box matching on 192 synthetic validation frames from **152 TP / 7 FP / 80 FN** to **206 TP / 54 FP / 26 FN** at the original low tracking confidence, but the person-only checkpoint drops original auxiliary COCO classes. With unchanged TrackTrack and P065 on three geometry-held-out synthetic positive/control pairs, event credit changed from **0 TP / 4 FP / 3 FN** to **0 TP / 6 FP / 3 FN**. An **idealized synthetic visible-person box oracle**, retaining original auxiliary detections, still produced **0 TP / 1 FP / 2 FN** across two paired physical sources: it missed both crossings and produced one control FP. **Reject the detector-only replacement, preserve the mask training capability, and do not tune these consumed results.** [Source-bound detector and oracle receipt](benchmark/receipts/visible-actor-detector-and-oracle-rejection-20261109.json)
- **Next decision:** Keep P065 in production. Better person localization is valuable but **not sufficient** to distinguish physical doorway transfer from nearby same-side behavior; even ideal visible boxes can still produce false events on a matched synthetic control. Design a causal, scale-robust physical-transfer interpretation using camera-local occupancy and motion, with actor-specific synthetic physical truth and newly frozen crossing/retreat/crowd controls. Preserve auxiliary detector outputs and qualify complete event timing/precision before Jetson profiling. Independently review the November 10–13 preselected clock footage as it becomes available; never open predictions before freezing truth. A challenger still needs 99% precision, 95% recall, 200 independently reviewed crossings, 102 reviewed hard-negative minutes, three attended school days and at least 10 loaded Jetson FPS per camera.
- **Find historical cases:** Run `.\.venv\Scripts\python.exe -m pipeline.passage.benchmark.handoff_visibility --report pipeline/passage/benchmark/output/p065-current-real-benchmark-20261108-retriage.json --triage` (add `--session ID` for a focused investigation). The output names reviewed source frames and existing `passage-review pull/inspect` commands. This is prediction-aware **historical** navigation, not a way to sample the unopened cohort. [Triage workflow](benchmark/receipts/p065-handoff-review-triage-workflow-20261109.json)
- **Fresh confirmation:** The November 10–13 selection is frozen and unopened. Verify it now and use the [collection path](#fresh-clock-cohort) as footage arrives. Keep those clips out of diagnosis until their confirmation result is recorded. [Cohort freeze](benchmark/receipts/fresh-school-clock-cohort-20261110-13-freeze-20261108.json)

## Research loop

1. **Find the biggest real error source.** Start with `validate passage status`, the audited baseline report and the Jetson review queue. Use a recent blind batch to test whether the old failure mix still holds. Review false events as well as misses. Separate acquisition or missing observations, detection/tracking, feature packing, scores, and decoder or settlement. Rank by observed frequency and impact. Identify the owner that can remove the error.
2. **Build a synthetic reproduction and controls.** Reproduce the same *model-visible* failure, from visibility and source timing through detection, track churn, packing and settled events. Use procedural people and trajectories with matched no-crossing and confusable crossing cases. Vary density, movement, occlusion, cadence and unrelated activity. Use `training/reconstructions/` for reusable family specs, `validate passage render --help` and `render-busy --help` when the rendered perception path matters, and the existing runtime replay for settled-event checks.
3. **Make one strong bet.** Choose a change capable of closing a material part of the gap. Estimate how many real errors it could remove. If the simulator omits the failure or makes it too easy, fix the data first. If the representation loses distinctions, change the representation or objective. Name the decision a diagnostic will settle before running it. After a failed fresh gate, run only the diagnostic needed to choose a different bet. Reopen a failed family only with evidence that addresses its failure.
4. **Give the bet a fair laptop run.** Keep one heavy train or benchmark job at a time. Start with a small end-to-end run through the actual launcher before spending hours. Use the measured worker defaults and `dev.ps1 passage-job` for job status. Separate synthetic train, selection and untouched holdout seeds. Use settled outcomes and broad controls. Choose a budget and stop rule appropriate to the learning curve. Let plausible improvement develop, and stop early for a demonstrated invariant failure or when the evidence rules out the intended trade. An interrupted launch is an operational result.
5. **Freeze and compare.** Before scoring real, commit the candidate hash, code/config, baseline, reviewed scope and bindings, and the minimum worthwhile gain and maximum allowed regression in event counts. A causal laptop implementation can establish accuracy. Verify parity if batch and incremental paths differ. Compare once with the same source timing and settled-event scorer. Use the observed failures to choose the next mechanism and select the new candidate on synthetic data.
6. **Decide and loop.** Confirm a winner on a separate fresh cohort with selection and truth blind to predictions. Set aside fresh days or blocks before diagnosis and only score them after the freeze. Keep results for the known and fresh cohorts separate. If a branch stalls, close it, record the mechanism and choose the next largest measured bottleneck. Report the best real score, evidence limits and next decision when handing off. Continue until the accuracy goal is met or a specific missing input prevents progress.

### What earlier attempts taught us

- **Independent transfer is the bottleneck.** Auxiliary relation improved the consumed synthetic fold, then failed the fresh independent check. The echo guard lost four true crossings on independent data after validation contained zero helpful-echo cases. Preflight both sides of the causal distinction before scoring a candidate. [Relation result](benchmark/receipts/auxiliary-relation-event-path-fresh-v1-result-20261108.json) · [Echo result](benchmark/receipts/helpful-echo-guard-v2-result-20261108.json)
- **Correct labels helped diagnosis but did not fix false exits.** Seven of 23 positives in the original rescue set credited the wrong person. Actor-credit v4 kept 69 correct pairs across 37 worlds. Endpoint, history and assignment models still failed their internal false-event gates. Assignment prevented repeat selection of the same person-event while leaving false crossings. Avoid further threshold or ownership variants on these consumed folds. [Bad credit](benchmark/receipts/person-pair-actor-credit-v2-result-20261108.json) · [v4 data](benchmark/receipts/person-pair-actor-credit-v4-train-result-20261108.json) · [Assignment](benchmark/receipts/person-pair-event-allocator-v1-result-20261108.json)
- **Reuse proven harness work.** `dev.ps1 validate passage-evidence --receipt PATH` checks the echo gate. `training/person_credit_gate.py` checks actor credit when a trial uses person-level labels. Batched teacher caching helps laptop fits. Targeted replay rebuilt three consumed cases with exact P065 parity in 3.419 s versus 330.886 s for the full historical census. [Replay measurement](benchmark/receipts/passage-harness-selected-replay-v1-20261108.json)

Search the receipts by mechanism and read the result first. Use the bound source revision for reproduction. `dfdb861e` contains the retired November 8 runners and `6660c766` contains the earlier runners. The ignored v4 archive under `experiment/person_pair_utility/data/` holds source-bound data. Verify its receipt hashes before reuse. Treat the v4 folds as consumed training evidence.

### Fresh clock cohort

Run `.\.venv\Scripts\python.exe -m pipeline.passage.benchmark.fresh_clock_cohort --verify`. For each selected day, use `dev.ps1 jetson passage-review catalog --date YYYY-MM-DD` to find marked audit recordings, then `pull --session ID` for full footage. Copy `validation_audit_opportunities.jsonl` from the recorder's status directory with `jetson/deploy/jetson_exec.ps1 -CaptureOutput`. Run `python -m pipeline.passage.benchmark.fresh_clock_opportunities --opportunities PATH` on the laptop to count due and missed starts. The 1,440 clock cells define scope. An audit start still needs sealed paired media and measured source cadence.

Freeze reviewed truth before opening either model's predictions. This cohort requires three confirmed attended school days, 200 crossing truths, 102 fully reviewed hard-negative minutes, and at least 10 distinct source FPS per camera. Account for missing and unusable intervals. If coverage falls short, preselect an extension before inspecting its recordings.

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

Select headline blocks by clock before seeing activity, contact or predictions. Record what was retained, sampled, reviewed and deferred by day, actual per-camera cadence and acquisition stratum. Below 10 source FPS or with unclear provenance, use the result for diagnosis. Use the selected recorder audit schedule to fill the gap left by trigger-based capture. Check its input-availability filter and account separately for intervals lost to unusable vision. Measure written cadence, usable camera time, gaps, drops and retention before expanding collection. See [recorder operations](../../jetson/jetson.md#automatic-recording).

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

