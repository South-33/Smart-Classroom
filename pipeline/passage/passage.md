# Passage

Passage detects anonymous doorway entries and exits. Start at the [research checkpoint](#research-checkpoint). Run `dev.ps1 passage-job` before starting a heavy run. `training/` owns synthetic data and fitting, `benchmark/` owns scoring and receipts, `review/` owns visual truth and saved observations, and the Passage root owns streaming inference.

## Research rules

- **Train, calibrate and select on synthetic data on the development laptop only.** This includes custom runners and threshold or decoder tuning. Real pixels, labels and observation tapes are for failure diagnosis and evaluation. Use them to identify what to simulate. Keep training targets and parameter choices synthetic.
- **Keep the Jetson recording and serving production.** Read its archive for research. Run accuracy replay on the laptop. Defer Jetson profiling, optimization and deployment until there is an accuracy winner worth preparing for the pilot.
- **AI visual review is the default.** Review pixels and save truth before opening baseline or challenger predictions on a blind cohort. Defer unclear intervals. Keep footage in the existing protected archive and local review cache. Keep names, appearance and cross-camera identity out of Passage.
- Change the simulator, perception, architecture, size, objective, decoder or settlement when the evidence calls for it. P065 is the control. Use the laptop compute needed for a strong test.
- Work on `main`. Check status and worktrees. Use `dev.ps1`, keep generated files in the owner's ignored `output/` and put live code trials in `experiment/<question>/`. Integrate reusable work, retire closed trials and protect labels, observations and footage.

## Goal and scoreboard

**Reach 99% precision and 95% recall on fresh, prediction-blind real footage.** First milestone is 96% precision and 93% recall. Measure headline accuracy on preselected clock windows. Review the complete usable span and report targeted hard negatives separately. Count missing footage and deferred intervals as coverage limits. Use independent AI visual review by default.

**P065 is still deployed.** On the current retained diagnostic suite it scores **232 TP / 24 FP / 35 FN (90.63% precision, 86.89% recall)** across 267 truth crossings in 245 aggregate sessions. A score of 249 TP and 10 FP would clear the first milestone on this suite, a gain of 17 TP and a reduction of 14 FP. The earlier **229 / 23 / 33** result used 262 truths. Compare candidate and P065 on the same frozen suite. [Current error census](benchmark/receipts/p065-current-real-error-decomposition-20261108.json) · [Earlier baseline](benchmark/receipts/birth-backed-role-quantization-20261103.json)

**Promotion requires** the 99% precision and 95% recall target, at least 200 independently reviewed real crossings, 102 fully reviewed hard-negative minutes, three confirmed attended school days, and at least 10 loaded Jetson inference FPS per camera. First establish accuracy on the laptop. Keep diagnostic and confirmation counts separate.

## Research checkpoint

**The current bottleneck is a deployable close-count multiplicity signal.** P065 still has 12 retained same-direction misses within three seconds of a correctly counted peer. Matched synthetic work now shows that the visual distinction between an additional crossing and a same-side retreat survives unfamiliar rendered scenes, but arm-independent runtime decoders still admit false controls. The older RGB-flow line passed one independent synthetic gate and then missed all three prediction-blind October entry brackets, so scene transfer remains a required guard rather than the current mechanism. [Synthetic decision](benchmark/receipts/fine-spatial-short-refractory-independent-decision-20261110.json); [October probes](benchmark/receipts/historical-real-three-entry-decision-20261110.json)

**What to attack.** On the retained real suite, **17 of 24 false events** were duplicates or wrong-direction counts. A separate audit found track gaps in 167 of 190 verified handoffs and untracked raw person proposals in only 2 of 35 misses. Some missed people remain visible in pixels. Aggregate flow on three October entries shifted left relative to 11 synthetic crossings, but it includes unrelated motion. Prioritize direction and count through occlusion and interference. [Error census](benchmark/receipts/p065-current-real-error-decomposition-20261108.json) · [Handoff audit](benchmark/receipts/p065-reviewed-handoff-visibility-20261109.json) · [Raw proposals](benchmark/receipts/p065-raw-person-handoff-census-20261109.json) · [Motion comparison](benchmark/receipts/historical-real-vs-geometry-spatial-flow-domain-20261110.json)

**Causal localization on Nov 10.** The matched cases split into two different mechanisms. In the P034 through-crossing/retreat pair, ideal projected bodies differ but the synthetic detector rows are byte-identical before TrackTrack in 4/4 fresh pairs; the final runtime tape is also exact. That pair loses information in the identity-targeted synthetic visibility/detection schedule, before Passage can recover it. Keep it as an information-bound negative and fix simulator/perception coverage rather than fitting another Passage head. [Stage localization](benchmark/receipts/p065-causal-stage-localization-20261110.json)

The close-count failure is different. Twelve retained P065 misses are same-direction truths within three seconds of a correctly counted peer. A label-independent close-body simulator, with no actor-targeted blackout, reproduced **two real exits -> one counted** in **23/24** fresh matched pairs across four lateral separations and three timing gaps. In **22/24** positives both exits still satisfy the production-shaped observable-truth gate, yet P065 decodes one primary exit and zero overflow exits. Its overflow maximum still separates all 24 positives from all 24 one-exit controls (positive **0.227-0.305**, control **0.146-0.195**, AUROC **1.0**) but stays below the installed **0.35** overflow threshold. The distinction therefore survives pixels, tracking, packing and scores, then is first erased by the absolute overflow decoder gate; settlement is later. [Close-body reproduction](benchmark/receipts/close-observability-census-v1-result-20261110.json) · [Stage localization](benchmark/receipts/p065-causal-stage-localization-20261110.json)

**Clock-corrected backbone result on Nov 11.** The earlier frozen-YOLO v2 claim was invalid because source-receipt truth timestamps were already on the sliced manifest-local clock and the probe subtracted `world_clock_start_ms` again. The corrected v3 changed only that clock contract and still ordered all **10/10** same-direction consumed pairs correctly, with no held source family losing all of its pairs. The old fresh-v1 12/12 score is diagnostic only because it used a direction frozen from invalid v2 features; its pair scores are exposed, so that source is consumed. [Clock invalidation](benchmark/receipts/backbone-transition-information-v2-clock-invalidation-20261111.json), [Corrected v3](benchmark/receipts/backbone-transition-information-v3-result-20261111.json), [Descendant audit](benchmark/receipts/backbone-transition-clock-descendants-invalidation-20261111.json)

A new source was then frozen with the corrected direction hash before rendering. On **12/12** never-scored matched pairs, every positive additional crossing ordered above its same-side-retreat control, including **6/6 entry, 6/6 exit, 6/6 close-gap, 4/4 medium-gap and 2/2 long-gap** pairs. No threshold was searched. This is valid fresh synthetic transfer evidence for the paired visual representation. [Fresh v3 freeze](benchmark/receipts/backbone-transition-fresh-holdout-v3-freeze-20261111.json), [Fresh v3 source](benchmark/receipts/backbone-transition-fresh-holdout-v3-source-20261111.json), [Fresh v3 result](benchmark/receipts/backbone-transition-fresh-holdout-v3-result-20261111.json)

**Runtime conversion is the remaining failure.** Correct clock handling improves the arm-independent global feature to **10/10** same-direction positives, but it still accepts **2/20** retreat controls. The corrected 4x6 spatial version is worse at **10/10** with **6/20** false controls. A safety threshold learned only from other source families still leaves **1/20** false controls at 10/10 recall. Centering a P065-overflow proposal on the visual verifier gives **8/10** positives with **2/10** false controls; subtracting the accepted-peer transition improves recall to **9/10** but still leaves **2/10** false controls. Do not threshold-tune this lineage further. [Corrected global runtime](benchmark/receipts/backbone-transition-runtime-style-v2-result-20261111.json), [Corrected spatial runtime](benchmark/receipts/backbone-transition-spatial-runtime-v2-result-20261111.json), [Safety calibration](benchmark/receipts/backbone-transition-runtime-calibrated-v1-result-20261111.json), [P065 proposal verifier](benchmark/receipts/backbone-overflow-proposal-v1-result-20261111.json), [Peer-relative proposal](benchmark/receipts/backbone-overflow-peer-relative-v1-result-20261111.json)

Changing the temporal representation alone did not solve that safety debt. An accepted-peer whole-burst YOLO classifier scored **7/10** positives with **10/30** hard-negative false positives; RAFT flow scored **3/10** with **10/30**; frozen Kinetics R3D-18 scored **4/10** with **11/30**; and a small temporal head trained on disjoint legacy synthetic families scored **8/10** with **11/30**. An oracle actor-mask trajectory removes the interference problem enough to recover **10/10** same-direction positives and reject all **10/10** counterflow arms, but it still accepts **5/20** same-side retreats. The runtime analogue based only on anonymous source-loss endpoints was already unsafe on broad synthetic development, so actor localization or source disappearance alone is not a candidate. [Actor-local information](benchmark/receipts/actor-mask-peer-sequence-v1-result-20261111.json); [Source-endpoint rejection](benchmark/receipts/source-endpoint-set-information-v1-result-20261111.json)

**Precision timing is useful context, not a veto.** The 15 duplicate/wrong-direction false events that can be paired to a correct TP for the same reviewed truth all have model-evidence gaps at or below **1020 ms**. But P065 also correctly counts **33** distinct same-direction truth pairs within three seconds, including **2** within 1025 ms and **4** within 1100 ms. A short refractory would therefore erase legitimate close crossings. Use timing to shape synthetic coverage and candidate windows, not to select a real-derived cutoff. [Peer-gap overlap diagnosis](benchmark/receipts/p065-peer-gap-overlap-diagnosis-20261111.json)

The simulator timing scope was then checked against the already consumed retained-real close-count slice. Those 12 misses have same-direction peer gaps from **766.5 ms to 3000 ms**; **10/12 exceed 1220 ms**, **6/12 exceed 1500 ms**, **3/12 exceed 2200 ms**, and **8/12** occur before the counted peer. The pre-frozen curriculum v2 stopped at 1220 ms, so its render was halted before a source receipt, feature extraction, training, or held-family scores existed. That reviewed-real diagnosis changes simulator scope only, not model parameters or acceptance criteria. [Scope invalidation](benchmark/receipts/temporal-peer-curriculum-v2-scope-invalidation-20261111.json)

**Current deciding bet.** `temporal-peer-curriculum-v3` is pre-frozen as 32 matched physical groups across four complete camera families, each with same-direction, retreat, and counterflow arms. Its fixed schedule spans both temporal orders from about 0.9 to 3.0 s, and its unchanged safety gate requires at least **7/8** positives and **0/16** negative false positives in every held camera family, with zero aggregate false positives. If that fails, close peer-centered whole-burst classification on this frozen-YOLO stream. The next mechanism is then a synthetic-only dense candidate-time localizer: scan around the accepted peer and learn the event-centered crossing signature that already transferred 12/12, so one physical crossing produces one localized peak while retreat/counterflow windows remain negative. [Whole burst](benchmark/receipts/backbone-peer-burst-v1-result-20261111.json); [RAFT](benchmark/receipts/raft-peer-burst-v1-result-20261111.json); [R3D](benchmark/receipts/video-peer-burst-r3d-v1-result-20261111.json); [Disjoint temporal training](benchmark/receipts/temporal-peer-sequence-v2-result-20261111.json); [V3 curriculum freeze](benchmark/receipts/temporal-peer-curriculum-v3-freeze-20261111.json)

**Current Nov 11 receipt.** The clock-corrected synthetic chain, technical dispositions, active-job state and next authorized action are bound in the [research checkpoint](benchmark/receipts/passage-research-checkpoint-20261111.json). P065 remains unchanged.`r`n`r`n**Real evidence.** The Nov 10–13 primary and Nov 16–20 backup clock cohorts are frozen. Coverage, attendance and independent visual truth are unverified. Keep their recordings blind until truth is frozen. While Jetson access is down, use historical local footage and synthetic work. Start with the [collection path](#fresh-clock-cohort) when it returns.

### What earlier attempts taught us

| Mechanism | Evidence to reuse |
| --- | --- |
| Track ownership, echo and actor credit | Label repair and assignment still admitted false exits. The scene selector lost true synthetic crossings. Orphan rescue recovered four reviewed real crossings but added one false entry and exceeded the three-second deadline. [Assignment](benchmark/receipts/person-pair-event-allocator-v1-result-20261108.json) · [Scene selector](benchmark/receipts/anonymous-event-selector-v2-result-20261109.json) · [Orphan rescue](benchmark/receipts/anonymous-neural-orphan-rescue-v2-reviewed-real-20261109.json) · [Echo](benchmark/receipts/helpful-echo-guard-v2-result-20261108.json) |
| Better boxes, silhouettes and tracklets | Idealized boxes did not rescue crossings in the old event path. Coarse occupancy and an oracle-mask tracklet head also failed family-disjoint development. A new continuity approach needs a different event distinction. [Detector and oracle](benchmark/receipts/visible-actor-detector-and-oracle-rejection-20261109.json) · [Occupancy](benchmark/receipts/anonymous-silhouette-causal-occupancy-rejection-20261109.json) · [Tracklets](benchmark/receipts/camera-local-tracklet-information-development-20261110.json) |
| RGB event timing and counts | Timestamp-centered flow separated selected pairs. The causal scorer failed fresh routes. Two-way crowd refitting passed one synthetic gate, then shared density still missed close events on new streams. [Timing correction](benchmark/receipts/p034-rgb-window-physical-truth-correction-20261109.json) · [Causal flow](benchmark/receipts/doorway-causal-flow-preservation-rejection-20261109.json) · [Crowd refit](benchmark/receipts/local-motion-two-way-crowd-refit-independent-gate-20261110.json) · [Density](benchmark/receipts/local-motion-count-stream-density-independent-gate-20261110.json) |
| Camera geometry and interference | Geometry adaptation improved synthetic transfer but still invented counts. Source diversity fit **20 / 0 / 0** on new training truths, then fell to **3 / 4 / 7** on family-held-out development. The latest flow augmentation recovered one old crossing and added a false event with no recall gain on the 10-truth reserved development set (**5 / 2 / 5 → 5 / 3 / 5**). [Independent geometry](benchmark/receipts/geometry-invariant-independent-decision-20261110.json) · [Source diversity](benchmark/receipts/viewpoint-diversity-flow-development-decision-20261110.json) · [Latest rejection](benchmark/receipts/flow-augmentation-early-stopping-development-decision-20261110.json) |

Use the [receipts](benchmark/receipts/) for exact scores, source bindings and rejected revisions. A failed family earns another fit when a diagnostic identifies a distinct, testable reason it should transfer. Keep consumed sources in development and reserve new complete physical families for the deciding comparison.

## Research loop

1. **Find the biggest real error source.** Start with `validate passage status`, the audited baseline report and the Jetson review queue. Use a recent blind batch to test whether the old failure mix still holds. Review false events as well as misses. Separate acquisition or missing observations, detection/tracking, feature packing, scores, and decoder or settlement. Rank by observed frequency and impact. Identify the owner that can remove the error.
2. **Build a synthetic reproduction and controls.** Reproduce the same *model-visible* failure, from visibility and source timing through detection, track churn, packing and settled events. Use procedural people and trajectories with matched no-crossing and confusable crossing cases. Vary density, movement, occlusion, cadence and unrelated activity. Use `training/reconstructions/` for reusable family specs, `validate passage render --help` and `render-busy --help` when the rendered perception path matters, and the existing runtime replay for settled-event checks.
3. **Make one strong bet.** Count how many reviewed errors the mechanism could touch. Compare the best fix at that stage with a different mechanism and choose a cheap test whose result would change the decision. Before a long fit, record the expected TP/FP/FN change, preservation limits and the result that would end the bet. Favor bets that can close a substantial part of the real gap. If the simulator omits the failure, fix the data first.
4. **Give the bet a fair laptop run.** Keep one heavy job at a time. Smoke-test the normal launcher, then budget enough time to settle the question. Split synthetic fit, selection and independent checks by complete physical family. Reserve deciding families before opening predictions. Compare matched positives, confusable negatives and ordinary cases on the same frames and event scorer. Use the learning curve to decide when more compute can help.
5. **Freeze and compare.** Before scoring real, commit the candidate hash, code/config, baseline, reviewed scope and bindings, and the minimum worthwhile gain and maximum allowed regression in event counts. A causal laptop implementation can establish accuracy. Verify parity if batch and incremental paths differ. Compare once with the same source timing and settled-event scorer. Use the observed failures to choose the next mechanism and select the new candidate on synthetic data.
6. **Decide and loop.** Confirm on a separate prediction-blind real cohort after freezing the candidate. Report paired real counts, independent synthetic counts and mechanism findings separately. Each cycle should improve the real comparison, resolve a question that changes the next bet, or add usable blind evidence. When the same failure recurs, stop the sweep and change the mechanism or the measurement. If a source is unavailable, advance the highest-value question the available evidence can settle.

### Reuse the research tools

- For consumed real cases, run `python -m pipeline.passage.benchmark.handoff_visibility --report pipeline/passage/benchmark/output/p065-current-real-benchmark-20261108-retriage.json --triage` in the repo environment. Use `--session ID` to narrow it. If the ignored report is missing, use the [saved case index](benchmark/receipts/p065-handoff-review-triage-workflow-20261109.json) or [rebuild the baseline](#laptop-commands). The [targeted replay](benchmark/receipts/passage-harness-selected-replay-v1-20261108.json) is faster for known cases.
- Use the [sealed RGB regrid workflow](benchmark/receipts/source-bound-spatial-regrid-workflow-20261110.json) for new spatial features on existing frames. Audit event credit with `python -m pipeline.passage.benchmark.synthetic_replay_audit --help`. Verify the actual physical crossing time in rendered source frames before counting credit.
- To check whether pretracker detections survive a historical handoff gap, use `python -m pipeline.passage.benchmark.raw_detector_handoff --help` with the scored historical report. For synthetic person-level labels, use `training/person_credit_gate.py`. For the echo evidence gate, use `dev.ps1 validate passage-evidence --receipt PATH`.

### Fresh clock cohort

Verify both frozen selections with `python -m pipeline.passage.benchmark.fresh_clock_cohort --verify` and `python -m pipeline.passage.benchmark.fresh_clock_extension --verify` in the repo environment. The [Nov 10–13 primary](benchmark/receipts/fresh-school-clock-cohort-20261110-13-freeze-20261108.json) contains 1,440 minute cells. The [Nov 16–20 backup](benchmark/receipts/fresh-school-clock-cohort-extension-20261116-20-freeze-20261110.json) contains 1,800. Keep their coverage and results separate.

Use `dev.ps1 jetson passage-review catalog --date YYYY-MM-DD` to find marked audit recordings and `pull --session ID` for footage. Copy `validation_audit_opportunities.jsonl` from the recorder status directory with `jetson/deploy/jetson_exec.ps1 -CaptureOutput`. Use `python -m pipeline.passage.benchmark.fresh_clock_opportunities --opportunities PATH` to count due and missed starts. A start needs sealed paired media and verified distinct source cadence of at least 10 FPS per camera. Confirm school attendance and account for outages and unusable time before reviewing. Preserve the preselected scope, including missing cells. If coverage falls short, preselect another extension before inspecting its footage.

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

Select headline blocks by clock before seeing activity, contact or predictions. Record what was retained, sampled, reviewed and deferred by day, actual per-camera cadence and acquisition stratum. Below 10 source FPS or with unclear provenance, use the result for diagnosis. Periodic high-rate audit capture is enabled for the declared weekday school-hour windows to fill the gap left by trigger-based capture. Check its input-availability filter and account separately for intervals lost to unusable vision. Measure written cadence, usable camera time, gaps, drops and retention before expanding collection. See [recorder operations](../../jetson/jetson.md#automatic-recording).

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

