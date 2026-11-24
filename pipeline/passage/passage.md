# Passage

Passage detects anonymous doorway entries and exits. Choose the next experiment at the [research checkpoint](#research-checkpoint). Use `dev.ps1 passage-job <action>` to check a run and `dev.ps1 validate passage-experiment` for its preflight. `training/` owns synthetic data and fitting, `benchmark/` owns scoring and receipts, `review/` owns visual truth and saved observations, and the Passage root owns streaming inference.

## Research rules

- **Use the installed cameras and existing hardware only.** Simulate measurements those cameras can provide. Prefer the smallest software change that solves the measured failure. Close any branch that needs a new device and continue with an existing-camera bet.
- **Train, calibrate and select on synthetic data on the development laptop only.** This includes custom runners and threshold or decoder tuning. Real pixels, labels and observation tapes are for failure diagnosis and evaluation. Use them to identify what to simulate. Keep training targets and parameter choices synthetic.
- **Keep the Jetson recording and serving production.** Read its archive for research. Run accuracy replay on the laptop. Defer Jetson profiling, optimization and deployment until there is an accuracy winner worth preparing for the pilot.
- **AI visual review is the default.** Review pixels and save truth before opening baseline or challenger predictions on a blind cohort. Defer unclear intervals. Keep footage in the existing protected archive and local review cache. Keep names, appearance and cross-camera identity out of Passage.
- Change the simulator, perception, architecture, size, objective, decoder or settlement when the evidence calls for it. P065 is the control. Use the laptop compute needed for a strong test.
- Work on `main`. Check status and worktrees. Use `dev.ps1`, keep generated files in the owner's ignored `output/` and put live code trials in `experiment/<question>/`. Integrate reusable work, retire closed trials and protect labels, observations and footage.

## Goal and scoreboard

**Reach 99% precision and 95% recall on fresh, prediction-blind real footage.** First milestone is 96% precision and 93% recall. Measure headline accuracy on preselected clock windows. Review the complete usable span and report targeted hard negatives separately. Count missing footage and deferred intervals as coverage limits. Use independent AI visual review by default.

**P065 is still deployed.** On the frozen Nov 8 diagnostic suite it scores **232 TP / 24 FP / 35 FN (90.63% precision, 86.89% recall)** across 267 truth crossings in 245 aggregate sessions. A score of 249 TP and 10 FP would clear the first milestone on this suite, a gain of 17 TP and a reduction of 14 FP. The earlier **229 / 23 / 33** result used 262 truths. Compare both models on the same frozen suite; later diagnostic labels are separate until scored. [Current error census](benchmark/receipts/p065-current-real-error-decomposition-20261108.json) / [Earlier baseline](benchmark/receipts/birth-backed-role-quantization-20261103.json)

**Promotion requires** the 99% precision and 95% recall target, at least 200 independently reviewed real crossings, 102 fully reviewed hard-negative minutes, three confirmed attended school days, and at least 10 loaded Jetson inference FPS per camera. First establish accuracy on the laptop. Keep diagnostic and confirmation counts separate.

## Research checkpoint

**Active bet: source diversity.** Test whether diverse camera layouts improve the unchanged compact joint model, targeting 17 duplicate/wrong-direction FP and 12 close-crossing FN in P065's reviewed errors. The [frozen plan](benchmark/receipts/joint-diverse-curriculum-v1-plan-20261125.json) has 104 new training scenes (96 matched, 8 standalone negatives; 160 events) and 40 validation scenes (60 events). All 144 specs and swept-disk checks passed. [Rendering qualification](benchmark/receipts/joint-diverse-acquisition-qualification-v1-result-20261125.json) passed three crowded matched arms. Do not regenerate or select scenes based on predictions. Acquire all 144 before fitting. Compare historical 96, new matched 96, and expanded 200 training scenes on identical validation scenes. No accuracy improvement claimed.

**Decision gate:** at least 56 TP, at most 2 FP and 4 FN, at least 34/40 exact scenes, zero standalone-negative FP and both simultaneous positive events matched within the frozen ±500 ms tolerance. If diversity fails, test physically normalized temporal or motion evidence instead of another threshold sweep. A passing fit must clear continuous-negative settlement tests and independent synthetic settled-event comparison against P065 before frozen real transfer.

**Decision evidence:** these diagnostics use consumed historical or completed training scenes, not fresh validation. Reuse `benchmark.mask_audit_evidence` for visibility/credit audits; keep privileged actor truth outside model inputs.

| Finding | Consequence |
| --- | --- |
| [Visibility](benchmark/receipts/joint-diverse-training-visibility-audit-result-20261125.json): 716/718 visible actor-camera frames have majority-credited masks (177 at 0.98 share); simultaneous pairs retain distinct instances. | Complete observation loss is unlikely to explain these cases. Counterflow conserves per-side count. Recover the retired helper with `git show dd23e53c:pipeline/passage/experiment/joint_diverse_curriculum/visibility_audit.py`. |
| [Ordered side-sequence oracle](benchmark/receipts/joint-diverse-training-side-sequence-oracle-20261125.json): privileged association gives 70 TP / 2 FP / 0 FN across 42 scenes for owned and predicted masks at ±500 ms. Median transition gap 375 ms, max 1875 ms; both FP come from the same retreat. | Camera visibility is not physical side. If diversity fails, test clipping-aware transfer state jointly with anonymous episode association, not association alone or a short opposite-event veto. [Matched return draft](benchmark/receipts/joint-return-training-draft-preflight-20261125.json): 12 unrendered training specs pass physical preflight, including eight true return pairs at 0.98–1.21 s. Qualify turning and visibility before use; reserve new layouts for independent evaluation. |
| [Historical capacity](benchmark/receipts/joint-physical-field-v1-capacity-audit-20261125.json): 122/125 compact and 126/128 spatial misses lack decoded event capacity; privileged exact directional mass still leaves 50/45 misses (compact narrow 26/40). | Low mass and wrong temporal allocation both matter; do not fit another mass multiplier. |
| [Floor projection](benchmark/receipts/joint-diverse-training-floor-projection-audit-20261125.json): near the partition, owned/predicted mask bottoms have median longitudinal errors of 1.27/1.24 m. [Upper silhouette](benchmark/receipts/joint-diverse-training-upper-silhouette-projection-audit-20261125.json): privileged height/lateral-plane projections give 0.11–0.13 m median errors on nine scenes, but both misclassify the deciding retreat's opposite-view exposure and do not improve signed-side error over camera role. | Reject single-frame projected side as sufficient transfer state. Prefer clipping-aware temporal evidence; include repeated genuine reversals. Synthetic camera assumptions only, not installed calibration. |
| [Empty-rate](benchmark/receipts/joint-physical-field-v1-empty-rate-audit-20261125.json) / [static occupied](benchmark/receipts/joint-physical-field-v1-static-occupied-audit-20261125.json): historical unbounded rates project 17–61 compact and 0–35 spatial false events per 102 empty minutes; 35/72 occupied snapshot/ensemble pairs project false events (max 311). | A passing fit needs finite motion-supported settlement and continuous synthetic empty/occupied negatives, genuine crossing gaps and moving retreats. Projections, not real replay. No arbitrary clip resets or tuning from consumed audits. |

### Resume the active experiment

From the Laptop repository root, check the lock before launching anything:

~~~powershell
.\dev.ps1 passage-job joint-diverse-acquisition-v1
.\.venv\Scripts\python.exe -m pipeline.passage.experiment.joint_diverse_curriculum.compare --prepare
~~~

`--prepare` counts source/observation checkpoints until acquisition completes, then verifies the committed comparison helper and exact manifest membership, binds five hashes and writes the comparison freeze. It never fits or overwrites a freeze; if one already exists, inspect it and use `passage-job joint-diverse-comparison-v1` instead. Actual source and mask bytes are verified during loading.

If status says `follow_existing`, inspect the existing owner's logs rather than launch another process. The latest redirected logs can be found with:

~~~powershell
$out = 'pipeline/passage/experiment/joint_diverse_curriculum/output'
$log = Get-ChildItem -LiteralPath $out -Filter 'acquisition-resume-*.stdout.log' | Sort-Object LastWriteTime -Descending | Select-Object -First 1
if ($log) {
    Get-Content -LiteralPath $log.FullName -Tail 10
    Get-Content -LiteralPath ($log.FullName.Replace('.stdout.log', '.stderr.log')) -Tail 10
}
~~~

If `read_result`, inspect the result before any further launch. Only if `ready_to_run` and no heavy owner is active, resume acquisition using the [acquisition freeze](benchmark/receipts/joint-diverse-acquisition-v1-freeze-20261125.json):

~~~powershell
$base = 'pipeline/passage/experiment/joint_diverse_curriculum'
$h = "$base/acquire.py"
$f = 'pipeline/passage/benchmark/receipts/joint-diverse-acquisition-v1-freeze-20261125.json'
$r = "$base/output/acquisition.json"
.\dev.ps1 validate passage-experiment --helper $h --receipt $f
if ($LASTEXITCODE -ne 0) { throw 'Preflight failed' }
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
$log = "$base/output/acquisition-resume-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
Start-Process -FilePath $python -ArgumentList @('-m','pipeline.passage.benchmark.scientific_run','--action','joint-diverse-acquisition-v1','--helper',$h,'--receipt',$f,'--result',$r,'--',$python,'-m','pipeline.passage.experiment.joint_diverse_curriculum.acquire','--result',$r) -WorkingDirectory (Get-Location).Path -WindowStyle Hidden -RedirectStandardOutput "$log.stdout.log" -RedirectStandardError "$log.stderr.log" -PassThru
~~~

This uses the same scientific guard as `passage-run`. The attached run stopped after 721.6 s without traceback; 17 checkpoints survived. A separate PowerShell `-File dev.ps1 ... --` launch failed argument parsing; direct guarded Python resumed successfully. Check the lock owner and stdout/stderr, not just the launcher PID. The resumed process survived the previous interruption point (verified at 1780 s with 54 checkpoints); completion is still pending. [Workflow trial](benchmark/receipts/joint-diverse-comparison-preparation-workflow-20261125.json).

After `--prepare` publishes the comparison freeze, run:

~~~powershell
$base = 'pipeline/passage/experiment/joint_diverse_curriculum'
$f = 'pipeline/passage/benchmark/receipts/joint-diverse-comparison-v1-freeze-20261125.json'
.\dev.ps1 validate passage-experiment --helper "$base/compare.py" --test "$base/test_compare.py" --receipt $f
~~~

On a passing preflight, commit and push the freeze, then launch with the same guarded runner: action `joint-diverse-comparison-v1`, helper `$base/compare.py`, receipt `$f`, result `$base/output/comparison.json`, child module `pipeline.passage.experiment.joint_diverse_curriculum.compare` (no child `--result` flag). Check status before launch. Preserve the exact `compact_control.py` bytes and completed evidence. [Measured optimization trial](benchmark/receipts/joint-diverse-feature-fastpath-workflow-20261125.json): rendering dominates the measured acquisition phases; a bit-identical faster feature extractor saves too little to justify changing a frozen dependency.

**Fresh curriculum handoff:** use active training primitives, not imports from retired trials.

- Construct owned physical paths with `training.worlds.Actor` (explicit `floor_trajectory`, supports `floor_headings`); use `training.classroom_scene.reference_classroom()` for doorway and obstacle geometry. The historical matched-path recipe is recoverable via `git show 801a7fd6:pipeline/passage/experiment/temporal_peer_curriculum/run.py` (its retired dependencies are not runtime imports).
- Build paired specs with `training.rendered_observation.build_owned_world_render_spec` and `slice_owned_world_render_spec`. Run `training.matched_curriculum_preflight.audit_groups(groups, doorway)` on group name, split, direction and arms. Freeze exact spec hashes, physical fingerprints and event truth before rendering. [Qualification](benchmark/receipts/matched-curriculum-preflight-workflow-result-20261125.json): all 160 historical events reproduced in 1.05 s. This checks exact reuse, not near-duplicates, collision, visibility or renderer fidelity; validate those separately. Standalone negatives need explicit truth contracts.
- Render with the existing Blender worker; request visible actor masks for source validation. Verify actual rendered truth and masks with `training.actor_masks.validate_visible_actor_masks`, bind source bytes before inference, and acquire predicted masks using `benchmark.mask_observations.observe`. See the source acquisition notes below. Do not use historical cache bypass for fresh data.
- Recover the fixed compact joint control at `git show 693bf721:pipeline/passage/experiment/joint_physical_field/probe.py` ([freeze](benchmark/receipts/joint-physical-field-v1-freeze-20261125.json)); retain its architecture and training recipe for the diversity comparison. Use fresh physical event targets rather than independent endpoint labels. Bind all fresh split membership and observations; do not select on real footage.

**Historical native-frame training inputs:** use `benchmark.endpoint_fragment_inputs` and `benchmark.dense_endpoint_inputs` (package prefix `pipeline.passage.`). Start from the [dense target receipt](benchmark/receipts/dense-endpoint-target-bound-v1-result-20261125.json), [endpoint ownership receipt](benchmark/receipts/mask-endpoint-ownership-bound-v1-result-20261125.json), and [observation receipt](benchmark/receipts/broad-single-mask-state-bound-v1-result-20261125.json).

- Load the dense target and endpoint ownership raw results with `read_bound_json(Path(receipt["result_path"]), receipt["result_sha256"])`. Join their rows by scene, not list position. Index `benchmark/output/mask-observations/*.npz` by SHA-256 once.
- For each scene, use the observation receipt's `cache_sha256[scene]` and endpoint receipt's `partition_sha256[scene]` with the endpoint row's `partition_path` in `frozen_observations(observation, expected_observation, partition, expected_partition)`. Discard returned groups for the track-free model.
- Use `frame_inputs(data)` for 18 geometry/shape features plus confidence, frame offsets, native timestamps and roles. Construct integer approach/departure targets separately with `frame_targets(inputs, dense_scene_row)`. `pad_camera(inputs, role)` returns mask sets, validity and timestamps; align targets by role in original frame order. Batch padding must retain validity and must not truncate observations. Hold out complete camera families, and do not feed scene identity, target data, actor credits or group membership into inference.

[Native-frame qualification](benchmark/receipts/dense-endpoint-input-workflow-result-20261125.json): 96 scenes, 17,088 frames (2,925 empty), 20,781 masks, 320 endpoint units; exact timestamp and padding parity. Simultaneous same-class multiplicity is tested in a unit fixture only. The historical reader skips current RGB/sidecar revalidation only for hash-bound evidence; use source-verifying loaders for fresh acquisition. For historical fragment diagnostics only, `pure_fragment_inputs(data, runtime_groups, endpoint_scene_row)` returns separate tracks and targets (0 no endpoint, 1 approach, 2 departure); see [fragment qualification](benchmark/receipts/endpoint-fragment-input-workflow-result-20261125.json).

### Decisive evidence and reusable sources

**Unclipped settlement closed; pivot to joint count and state.** [Actual settlement attempts](benchmark/receipts/actual-settlement-attempt-diagnostic-result-20261124.json) reproduced seven expirations among 11 historical sessions: three missing in-window destination edges (two saturated, one early), two entry motion vetoes, two capacity consumed by earlier unlabelled emissions. The [targeted synthetic development](benchmark/receipts/saturated-entry-settlement-v1-result-20261124.json) recovered both saturation witnesses without changing neural scores (2/1/4 to 4/1/2). The [fresh holdout](benchmark/receipts/saturated-entry-holdout-v1-result-20261125.json) stopped on world seven: 0/0/3 to 1/1/2, one recovered witness, one new FP in a dense retreat with zero crossings, exact score parity. Removing the cap confirmed the same false entry proposal P065 expired using an unrelated classroom population increase. Reject the unrestricted count repair; no real transfer or consumed-case tuning. The 22-world [freeze](benchmark/receipts/saturated-entry-holdout-v1-freeze-20261125.json) and full local results preserve the decision; retired helpers remain in Git at 7ec25d6d.

**Approximate jamb summary aggregation closed.** [Consumed synthetic diagnostic](benchmark/receipts/episode-state-jamb-bound-v1-result-20261125.json) reproduced the geometry-only comparison exactly. Adding continuous jamb summaries improved intact counts from 3/8 to 5/8 exact (0 FP, 6 to 4 FN), worsened runtime fragments from 1/8 to 0/8 exact (15 to 19 FP, 4 FN), and left ideal-group runtime counts at 4/8 exact, 2 FP, 4 FN. Reject another association fit on this compressed representation. The cache aggregation is approximate: overlap cannot be removed and fragment endpoints proxy pathlet times. This is not a bound on raw timestamped evidence or settled P065 accuracy.

**Pathlet timestamp coverage audit:** [96-scene result](benchmark/receipts/raw-pathlet-time-coverage-result-20261125.json) verified all three original cache digests. At historical 0.5 actor-share credit, pathlets cover 13,227/14,793 interior-window observation timestamps (89.4%); approaches 1,850/2,376 (77.9%). At strict 0.98, coverage is 12,665/14,793 (85.6%); approaches 1,670/2,376 (70.3%). Full-span coverage is lower partly because the original pathlet midpoint window is +/-3.3 s. This is timestamp overlap, not pixel equality or an event metric. Do not treat the complete-span deficit as tracking loss.

**Observation-selection control passed:** [96-scene paired diagnostic](benchmark/receipts/observation-selection-bound-v1-result-20261125.json), same geometry features and four held families, independent fixed three-seed fits per arm. Full sequence 82/96 exact, 0 FP, 15 FN; interior window 78/96, 0 FP, 19 FN; identical interior rows restricted to pathlet timestamps 71/96, 0 FP, 28 FN. Restoring non-pathlet rows recovers nine missed counts and seven exact arms, without false counts. Oracle actor grouping and peer time are diagnostic only. The gate passes; now test actual single-frame silhouettes and runtime-feasible episode grouping.

**Geometry endpoint deficit:** [capacity audit](benchmark/receipts/geometry-endpoint-capacity-result-20261125.json) decomposed all 15 missed full-observation counts into insufficient predicted approach/departure endpoints (13 narrow, 2 outside-oblique), with zero additional misses explained by the timing window. Unrestricted matching alone cannot recover them; continue local-state evidence before relaxing timing. This is an ideal-group count diagnostic, not settled P065 accuracy.

**Single-mask shape information gate passed:** [paired 12-scene diagnostic](benchmark/receipts/single-mask-state-bound-v1-result-20261125.json), same full predicted-mask observations and synthetic actor credit, four held families. Geometry 6/12 exact, 0 FP, 7 FN; four vertical silhouette bands with fill, horizontal center and spread over time 9/12 exact, 0 FP, 3 FN. Tight-pair positive recovered both exits and matched retreat recovered its legitimate exit; no tight-pair regression. These are consumed directional counts, not settled events. Tight-pair is not the original narrow-camera family. All 12 raw observation caches are bound in the receipt.

**Broader single-mask shape gate passed:** [96-scene paired result](benchmark/receipts/broad-single-mask-state-bound-v1-result-20261125.json) reproduced 82/96 geometry exact, 0 FP, 15 FN; fixed shape improved to 87/96, 0 FP, 10 FN. Narrow 12 to 15/24 exact (13 to 10 FN); outside-oblique 22 to 24/24; counterflow 24 to 29/32. No new retreat false counts. All seven frozen criteria passed. All residual missed counts lack predicted endpoints, not timing. All 96 raw mask caches verified. This is consumed synthetic ideal-group directional counting, not settled-event accuracy.

**Residual narrow-camera state:** [short-episode audit](benchmark/receipts/narrow-outside-state-residual-result-20261125.json) identifies ten outside crossing-state errors in the nine ideal-group miss scenes. Nine affect the first actor with only 7-10 predicted masks, across three matched physical groups. Outside approach errors have 7-9 observations versus 13-15 for correct approaches; one departure error has 17. This is correlation, not a length veto or causal proof. Use short visible episodes as a synthetic stress case after runtime grouping is resolved.

**Runtime whole-fragment state rejected:** [96-scene runtime comparison](benchmark/receipts/mask-runtime-group-bound-v1-result-20261125.json) reproduced every ideal count. Runtime geometry 26/96 exact, 89 FP, 19 FN; shape 14/96, 138 FP, 3 FN; audit-only mixed-actor split shape 14/96, 160 FP, 1 FN. Four of seven frozen criteria failed, including 22 new retreat false counts. Dominant actor credit covers 20,094/20,778 known rows, but the largest group per actor-role covers only 14,754/20,778; only 56/553 actor-roles have all credited rows in one group. Purity alone cannot repair fragment multiplicity. Counts are not settled events. Retain shape features as evidence, not an accuracy winner.

**Endpoint ownership bound:** [96-scene audit](benchmark/receipts/mask-endpoint-ownership-bound-v1-result-20261125.json) reproduced all prior runtime shape counts. Actor-role/predicted-label dedup reduced 138 to 39 FP but increased FN from 3 to 9, exceeding the frozen tolerance by one. Selecting true endpoint-bearing runtime fragments with unchanged predicted state yielded 0 FP, 124 FN; correcting their state yielded 0 FP, 15 FN. On audit-only pure split fragments, true endpoint ownership and state recovered all 96 scenes exactly, 0 FP/FN. Only 160/320 pure endpoint-bearing fragments had the correct original state. Duplicate capacity helps but cannot replace endpoint-local state; purity and state both matter. This is an oracle coverage bound, not a learnability or settled-event result.

**Endpoint-local fragment classifier rejected:** [held-family result](benchmark/receipts/endpoint-local-state-bound-v1-result-20261125.json) with 2,183 pure fragments and explicit no-endpoint/approach/departure targets. Geometry 32/96 exact, 27 FP, 58 FN; shape 41/96, 13 FP, 65 FN. Both fail all seven frozen criteria. Shape recognizes 104/160 endpoints of each direction class; narrow 21 FN, retreat 5 FP. Changing the objective alone does not preserve count recall. Reject this fixed local representation/fit, not all possible classifiers. Helper recoverable at f595e392 ([freeze](benchmark/receipts/endpoint-local-state-bound-v1-freeze-20261125.json)); retain indexed masks and add temporal context instead of tuning the consumed cases.

**Compact fragment context rejected:** [paired context result](benchmark/receipts/endpoint-context-bound-v1-result-20261125.json) reproduced every local shape prediction (41/96 exact, 13 FP, 65 FN). Anonymous nearby masks in fixed 500 ms bins: 31/96, 4 FP, 78 FN. Audit-only same-actor context: 59/96, 0 FP, 40 FN. Neither passed the frozen gate; ideal context improves endpoint recognition but is not sufficient in this representation. Retire fixed compact context, not all temporal context. Three-second lookahead is diagnostic. Helper recoverable at 2a2a1e2a ([freeze](benchmark/receipts/endpoint-context-bound-v1-freeze-20261125.json)). Change the observation target rather than sweeping thresholds or association settings.

**Dense endpoint target coverage passed:** [96-scene audit](benchmark/receipts/dense-endpoint-target-bound-v1-result-20261125.json) preserves all 20,781 mask observations and 320 endpoint units, with 35 duplicate positive masks sharing mass. Native mass and binary timestamp targets both recover 96/96 exact, 0 FP/FN; counting duplicate masks separately adds one FP. All 160 same-actor handoffs fit the existing timing window. Native timestamps are retained; 500 ms mass bins lose five counts, 1000 ms mass bins lose one, binary 1000 ms loses two. No native simultaneous same-class endpoints in this consumed cohort; multiplicity must be stressed independently. This is oracle target coverage, not learnability or settled-event accuracy. Result rows contain target mask indices, role, label, visible endpoint time and physical clock offsets. Recover helper at c1283f70 ([freeze](benchmark/receipts/dense-endpoint-target-bound-v1-freeze-20261125.json)).

**Independent-camera endpoint field rejected:** [held-family result](benchmark/receipts/dense-endpoint-field-v1-result-20261125.json) uses 17,088 native frames, all predicted masks, separate endpoint targets and three fixed seeds. Frame-local 20/96 exact, 5 FP, 94 FN; temporal 23/96, 2 FP, 97 FN (narrow 37 FN). Neither clears the gate. Temporal endpoint precision 87.0/89.5%, recall 58.75% for each endpoint class within 500 ms. Retrospective capacity audit: 89 of 97 temporal misses lack endpoint units; eight are additional timing shortfalls. Even oracle per-camera/channel mass rescaling leaves 29 FN (0 FP). Thus neither rounding changes nor independent-camera mass calibration alone solve this representation. Complete paired diagnostic retained despite unreachable gate. Eight fold results and 24 fitted weights are hash-bound through the result; helper recoverable at 63c2fac5 ([freeze](benchmark/receipts/dense-endpoint-field-v1-freeze-20261125.json)). No real transfer.

**Joint physical target coverage passed:** [96-scene audit](benchmark/receipts/joint-physical-target-bound-v1-result-20261125.json) verified 8,544 paired native frames, 20,781 masks and all 160 physical crossings, zero clock skew, max 56.68 ms quantization error. At target time one camera is empty for 21 events, both empty for none; 330 paired frames are both empty. No same-channel target collisions in this cohort. Use the bound raw rows' `times_ms`, `targets` (entry, exit) and `events` (original physical timestamp) for joint supervision and timing evaluation. Synthetic synchronized clocks are not evidence of real camera synchronization. Helper recoverable at c10ac35f ([freeze](benchmark/receipts/joint-physical-target-bound-v1-freeze-20261125.json)).

**Joint physical event field rejected:** [held-family result](benchmark/receipts/joint-physical-field-v1-result-20261125.json) compares compact paired masks (11/96 exact, 6 FP, 122 FN; physical-time 35 TP/9 FP/125 FN) with added 12x16 spatial occupancy (7/96, 7 FP, 126 FN; 32/9/128). Both fail the frozen gate. Oracle mass totals still leave 50/45 timestamp misses. Saved-weight audit reproduces every held decoded event and shows all eight fitted ensembles achieve 72/72 exact training scenes and 120/0/0 physical-time training events. This is severe held-family generalization failure, not insufficient training fit. Perfect in-sample scores do not establish learnability on fresh data or prove more diversity alone is sufficient. Preserve all eight fold results and 24 weights by hash; helper recoverable at 693bf721 ([freeze](benchmark/receipts/joint-physical-field-v1-freeze-20261125.json)). No real transfer.

**Shared grouping inputs:** use `benchmark.mask_state_rows` to extract every predicted mask with its stable index and unchanged 18-dimensional feature vector. `audit_credits` is separate synthetic truth; `ideal_tracks` reproduces the frozen oracle selection, and `runtime_tracks` requires an exact same-camera partition without missing/reused rows or duplicate timestamps. [Workflow qualification](benchmark/receipts/mask-state-rows-workflow-result-20261125.json) verified identical classifier inputs on six matched scenes (1,240 runtime rows versus 1,214 ideal-selected rows).

**Reusable synthetic audit evidence:** `benchmark.mask_audit_evidence.evidence(folder, expected_source, observation, expected_observation, expected_model)` verifies source and observation bytes on every read and caches manifest-indexed visibility flags plus observation-indexed actor credits. Keep this privileged evidence separate from model inputs and enforce training/validation scope at the caller. [Qualification](benchmark/receipts/mask-audit-evidence-workflow-result-20261125.json): 4,272 flags and 1,597 credits identical; warmed repeated audit reads 4.39x faster across six training scenes. Frozen acquisition/comparison dependencies unchanged.

**Indexed runtime partitions:** use `benchmark.mask_partitions.partition(data, observation_path, expected_observation, algorithm, build)` to preserve the exact mask-index partition, bound to verified observation bytes, frame metadata and the association implementation/dependencies. Read synthetic audit credit separately. [Qualification](benchmark/receipts/mask-partition-workflow-result-20261125.json) reproduced prior group statistics and track spans on three matched scenes; cache reads do not invoke association.

**Source acquisition for fresh or historical replay:**
- Curriculum source receipt: Git revision 801a7fd6, `benchmark/receipts/temporal-peer-curriculum-v3-source-20261111.json` relative to Passage. Actor-state labels and cache digests are bound in the [timestamp audit](benchmark/receipts/raw-pathlet-time-coverage-result-20261125.json); states remain synthetic audit targets, not runtime inputs.
- Original frames: `training/output/rendered-observation/`; validated actor-mask sidecars: `experiment/track_local_rgb_endpoint/output/mask-sidecars-v1/`. Use `benchmark.mask_sidecar_observations.observe_sidecar(folder, sidecar, model, expected_manifest, expected_frames, expected_model)` (package prefix `pipeline.passage.`). It verifies decoded RGB, sidecar provenance, coverage and current mask bytes. [Narrow-camera qualification](benchmark/receipts/mask-sidecar-observations-workflow-result-20261125.json).
- Embedded-mask sources use `benchmark.mask_observations.observe(folder, model, expected_source, expected_model)`. Both adapters return packed predicted masks with frame offsets, boxes and confidence; use `unpack` to recover a binary mask. Prediction rows do not contain actor labels. Old cache files remain valid historical evidence, but the updated producer hash changes their lookup keys. [Original qualification](benchmark/receipts/mask-observation-cache-workflow-result-20261125.json).

Short-gap point linking and fixed physical plane transfer are closed. [Camera-only scope](benchmark/receipts/passage-camera-only-scope-result-20261117.json).

Start with the saved historical report (not the blind confirmation suite):

~~~powershell
$report = 'pipeline/passage/benchmark/output/p065-current-real-benchmark-20261108-retriage.json'
.\.venv\Scripts\python.exe -m pipeline.passage.benchmark.failure_pool_audit --report $report
.\.venv\Scripts\python.exe -m pipeline.passage.benchmark.handoff_visibility --report $report --triage
~~~

The control report contains reviewed errors and successful controls. Within the 190 auditable handoffs, 167 had a positive track gap; only 2 of all 35 misses had an untracked raw person proposal in the reviewed interval. Neither fact proves optical invisibility. [Handoff census](benchmark/receipts/p065-reviewed-handoff-visibility-20261109.json) / [Raw proposal census](benchmark/receipts/p065-raw-person-handoff-census-20261109.json).

| Existing-camera evidence | What to carry forward |
| --- | --- |
| **17 of 24** reviewed false events were duplicates or wrong-direction counts. **12 of 35** misses were close same-direction counts. | Measure both on a matched test. Event-history filters and a pre-settlement support graph could not safely separate false siblings from legitimate close crossings. [Error census](benchmark/receipts/p065-current-real-error-decomposition-20261108.json) · [Support-graph result](benchmark/receipts/pre-settlement-graph-redundancy-v1-result-20261116.json) |
| **Jamb cue:** 12/12 exact with oracle grouping, 7/8 with runtime fragments; binary availability gates fail. [Cue](benchmark/receipts/jamb-occlusion-transfer-v1-result-20261116.json) / [Runtime](benchmark/receipts/jamb-endpoint-dedupe-v1-result-20261117.json) / [Gate rejection](benchmark/receipts/jamb-binary-support-bound-result-20261124.json). On eight consumed arms, correcting both grouping and state gives 8/8 exact, but geometry-only classification after ideal grouping gives 2 FP / 4 FN. [Factorial](benchmark/receipts/jamb-state-group-factorial-result-20261124.json) / [Geometry bound](benchmark/receipts/episode-first-geometry-bound-result-20261124.json). | Jointly preserve episode cardinality and state using a new observable cue. |
| **Short-gap point repair closed:** point-link recall improves from 47.13% to 66.67%, below the 80% gate. Supplemental bridges accept none after motion association. Ideal nonoverlapping chains gain only 6.63 coverage points within three frames and 7.19 within 15; 30 frames barely reaches 10.05. [Link test](benchmark/receipts/short-gap-point-survival-information-result-20261124.json) / [Grouping test](benchmark/receipts/point-bridge-episode-grouping-result-20261124.json) / [Topology](benchmark/receipts/fragment-topology-workflow-result-20261124.json). | Audit long interruptions, overlapping and mixed fragments instead of further short-gap tuning. These are synthetic coverage bounds, not settled-event accuracy. |
| **Matched foreground retention:** all 8 consumed positive/retreat or counterflow comparisons retain at least 95% of distinguishing silhouette pixel mass after fine-tuned segmentation. [Retention audit](benchmark/receipts/counterfactual-mask-retention-result-20261124.json). | Deprioritize segmenter coverage on this source; test structured anonymous temporal state before another ownership learner. Pixel retention is not event observability. |
| **Fixed physical gate oracle closed:** exact adjacent-frame physical position changes with visible masks, anonymous side-to-side matching, six plane offsets. None reach 12/12 exact; at 1.2m one retreat pairs with an unrelated passby and yields an extra entry. [Gate oracle](benchmark/receipts/anonymous-visible-physical-gate-oracle-result-20261124.json). | Near-door visibility and far-plane ownership trade off even with ideal local state. Do not fit another fixed plane decoder. |
| Exact synthetic ownership passed **10/10 positives and 0/30 controls**. Raw token counting falsely accepted **12/30** controls. Calibrated two-view silhouette fusion missed its first held family's recall bar at **6/8** positives and **0/16** false accepts. | Another ownership learner needs a distinct, camera-visible signal or supervision. Use cheap held-family tests before a full fit. [Ownership bound](benchmark/receipts/raw-instance-oracle-ownership-bound-v1-result-20261116.json) · [Raw tokens](benchmark/receipts/raw-instance-token-event-v2-disposition-20261116.json) · [Fusion](benchmark/receipts/calibrated-multiview-volume-v1-result-20261117.json) |
| Fine-tuned mask pathlets covered **8/8** targeted low-score synthetic exit misses, with zero pure exit-support pairs across **12** matched controls under offline credit. The candidate scorer failed held-family precision. | Reuse the coverage if a distinct decision mechanism makes the difference testable. [Pathlet transfer](benchmark/receipts/fresh-exit-mask-pathlet-transfer-v1-result-20261116.json) · [Candidate scorer](benchmark/receipts/candidate-conditioned-mask-scorer-v1-result-20261116.json) |

Recent consumed real review sheets are in local `review/output/historical-fragmentation-20261124/`; they show clipped head/shoulder observations and blank handoff intervals, including on a successful control. They are diagnostic navigation, not new truth. Retired synthetic diagnostic scripts and reports remain in local `benchmark/output/blind-diagnosis-20261124/` (jamb state/group, episode-first geometry, point survival, point bridge grouping, counterfactual mask retention and anonymous physical gate oracle). Verify the helper and source hashes against their receipts before reproducing. Use the tracked `benchmark/fragment_topology.py` and `benchmark/failure_pool_audit.py` for new audits; the earlier ad hoc census is superseded.

**Real evaluation scope.** Keep these cohorts separate. No attended-day or fresh crossing accuracy requirement is satisfied yet.

| Cohort | State |
| --- | --- |
| Nov 10-13 primary | Retention losses and a long source dropout; separate from backup. |
| Nov 16-19 confirmation | 84 cadence-eligible recordings, predictions unopened. At three sampled positions per recording, 19 lacked the classroom view and 65 showed it. Preserve the flagged recordings as coverage limits, not negatives; full visual truth and attendance remain incomplete. Eight negative recordings (six occupied classrooms, two empty classrooms with corridor pass-bys) now have bounded saved truth (23.80 labeled media minutes), reserved outside the diagnostic manifest; the first two retain the coordinator track-metadata exposure caveat. [Initial partial truth](benchmark/receipts/nov17-confirmation-partial-truth-20261125.json) / [Batch 02](benchmark/receipts/nov17-confirmation-batch02-truth-20261125.json) / [Batch 03](benchmark/receipts/nov17-confirmation-batch03-truth-20261125.json) / [Batch 04](benchmark/receipts/nov17-confirmation-batch04-truth-20261125.json) / [Batch 05](benchmark/receipts/nov17-confirmation-batch05-truth-20261125.json) / [Batch 06](benchmark/receipts/nov17-confirmation-batch06-truth-20261125.json). One 23-frame recording has inconsistent elapsed/gap clocks; retain it but defer qualified exposure pending reconciliation. [Clock inconsistency](benchmark/receipts/nov17-confirmation-source-clock-inconsistency-20261125.json) / [Geometry receipt](benchmark/receipts/fresh-school-clock-blind-geometry-preflight-20261124.json) |
| Nov 20 diagnosis | All 22 recordings reviewed; 99.66 minutes of certified negative evidence, zero confirmed crossings. P065: 0 TP / 0 FP / 0 FN, two unlabelled cleaning-interval emissions; precision and recall undefined. [Truth freeze](benchmark/receipts/nov20-blind-diagnosis-truth-freeze-20261124.json) / [Control result](benchmark/receipts/nov20-blind-diagnosis-p065-result-20261124.json) |
| Nov 23-24 diagnosis extension | 50 retained clock-selected recordings; all 150 sampled interior frames empty, not proof of full-day absence. Seven saved negative sessions (34.77 labeled media minutes); one fully deferred session. Remaining truth pending. [Additional adjudication](benchmark/receipts/nov23-24-diagnosis-extension-partial-truth-20261125.json). [Selection](benchmark/receipts/nov23-24-clock-diagnosis-extension-freeze-20261124.json) / [Geometry and partial truth](benchmark/receipts/nov23-24-diagnosis-geometry-and-initial-truth-20261124.json) |

The Nov 25 [retention renewal](benchmark/receipts/fresh-school-clock-retention-renewal-20261125.json) verified all 84 original confirmation recordings and restored three missing markers; protection now expires Dec 1 at 17:18 UTC. Renew if needed before consuming or extending confirmation. Geometry and full visual truth remain separate coverage gates.

**Retained work.** Full-model v5 stopped before deciding scores. Visual-phase draft caches (96 consumed scenes) remain, but the original source and fresh transfer were not recovered. Coarse temporal image differences worsened intact-group counts (81/96 to 62/96 exact); proxy fragmentation failed both variants. [Ablation](benchmark/receipts/visual-phase-motion-ablation-result-20261124.json). The lazy dataset memory fix and faster source-binding traversal are integrated. Retired source states are in local tags `archive/passage-research-20261117`, `archive/passage-leftovers-20261121` and `archive/worktrees-before-main-20261121`. Local experiment directories without tracked source are retained caches/logs, not runnable challengers. Check `dev.ps1 passage-job <action>` before resuming any named run.

## Research loop

1. **Find the biggest real error source.** Start with `validate passage status`, the audited baseline report and the Jetson review queue. Use a recent blind batch to test whether the old failure mix still holds. Review false events as well as misses. Separate acquisition or missing observations, detection/tracking, feature packing, scores, and decoder or settlement. Rank by observed frequency and impact. Identify the owner that can remove the error.
2. **Build a synthetic reproduction and controls.** Reproduce the same *model-visible* failure, from visibility and source timing through detection, track churn, packing and settled events. Use procedural people and trajectories with matched no-crossing and confusable crossing cases. Vary density, movement, occlusion, cadence and unrelated activity. Use `training/reconstructions/` for reusable family specs, `validate passage render --help` and `render-busy --help` when the rendered perception path matters, and the existing runtime replay for settled-event checks.
3. **Make one strong bet.** Count how many reviewed errors the mechanism could touch. Compare the best fix at that stage with a different mechanism and choose a cheap test whose result would change the decision. Before a long fit, record the expected TP/FP/FN change, preservation limits and the result that would end the bet. Favor bets that can close a substantial part of the real gap. If the simulator omits the failure, fix the data first.
4. **Give the bet a fair laptop run.** Keep one heavy job at a time. Run long Passage jobs in an attached foreground or reusable session so the scientific process does not die with a short-lived launcher; before launching, resuming or editing a named experiment, run `dev.ps1 passage-job <action>`. Its `disposition` is authoritative for orchestration, and its `experiment` block reports the canonical experiment name, inferred helper, tracked/frozen state, and helper-SHA binding. Follow an existing owner, read an already-written result, stop on `binding_drift`, freeze a `draft_unfrozen` helper before scoring, or validate and run only when it reports `ready_to_run`. Smoke-test the normal launcher, then budget enough time to settle the question. Split synthetic fit, selection and independent checks by complete physical family. Reserve deciding families before opening predictions. Check the frozen control can actually miss enough eligible positives for the target gain and that the proposed input can observe them. Compare matched positives, confusable negatives and ordinary cases on the same frames and event scorer. Use the learning curve to decide when more compute can help.
5. **Freeze and compare.** Before scoring real, commit the candidate hash, code/config, baseline, reviewed scope and bindings, and the minimum worthwhile gain and maximum allowed regression in event counts. A causal laptop implementation can establish accuracy. Verify parity if batch and incremental paths differ. Compare once with the same source timing and settled-event scorer. Use the observed failures to choose the next mechanism and select the new candidate on synthetic data.
6. **Decide and loop.** Confirm on a separate prediction-blind real cohort after freezing the candidate. Report paired real counts, independent synthetic counts and mechanism findings separately. Each cycle should improve the real comparison, resolve a question that changes the next bet, or add usable blind evidence. When the same failure recurs, stop the sweep and change the mechanism or the measurement. If a source is unavailable, advance the highest-value question the available evidence can settle.

### Reuse the research tools

- Run `python -m pipeline.passage.benchmark.failure_pool_audit --report PATH` on an already-scored historical aggregate report to compare close and non-close misses with TPs and classify recorded support scope. It verifies truth hashes and reproduced all 267 diagnostic event rows in 0.225 s. It cannot infer runtime rejection reasons from peak-relative inventories. [Qualification](benchmark/receipts/failure-pool-audit-workflow-result-20261124.json).
- Before fitting fragment repair, run `python -m pipeline.passage.benchmark.fragment_topology --help` on a hash-bound synthetic track cache and render manifest. The audit measures best possible nonoverlapping chain coverage by source-frame gap, overlap counts and uncredited rows. It reproduces all eight prior topology cases in 2.35 seconds without perception replay. This is an actor-credit feasibility bound, not event accuracy. [Qualification](benchmark/receipts/fragment-topology-workflow-result-20261124.json).
- Before repeating a mechanism, search prior decisions with `python -m pipeline.passage.benchmark.receipt_search jamb grouping --limit 10` in the repo environment. Exact-word metadata search prioritizes decisions; try alternate terms and open the returned receipt under `benchmark/receipts/` for full evidence. [Workflow qualification](benchmark/receipts/receipt-search-workflow-result-20261124.json).
- Locate retired source by exact receipt hash with `python -m pipeline.passage.benchmark.receipt_recover --receipt PATH --artifact REPO_PATH BINDING_KEY` (repeat `--artifact` as needed). It checks the working tree and reachable Git history without restoring or executing code; no match means the specified path and digest were not found. [Qualification](benchmark/receipts/receipt-recovery-workflow-result-20261125.json).
- Before a long frozen experiment stage, run `.\dev.ps1 validate passage-freeze --receipt PATH --helper PATH`. It verifies the exact `bindings.helper_sha256` bytes recorded at freeze time and fails before compute if concurrent edits, stale code, or a missing helper would execute under the wrong scientific contract.
- For resumable experiments, separate expensive cache generation from a lock-free pre-fit cache audit. Before fitting, scan the complete cache, verify world identities and source-observable target counts, hash-bind every cache row into a manifest, and only then acquire the heavy-job lock for model work. Do not hold the heavy-job lock merely to finalize already-complete cached evidence.
- For new synthetic source-adequacy gates, use `pipeline.passage.benchmark.synthetic_source_adequacy.score_p065_close_source`. Keep source construction and frozen acceptance criteria in the experiment, but reuse the shared unchanged-P065 replay, production settlement, close-miss matching and standard summaries. Its 72-world exact-parity validation is [bound here](benchmark/receipts/synthetic-source-adequacy-helper-v1-validation-20261116.json).
- For consumed real cases, run `python -m pipeline.passage.benchmark.handoff_visibility --report pipeline/passage/benchmark/output/p065-current-real-benchmark-20261108-retriage.json --triage` in the repo environment. Use `--session ID` to narrow it. If the ignored report is missing, use the [saved case index](benchmark/receipts/p065-handoff-review-triage-workflow-20261109.json) or [rebuild the baseline](#laptop-commands). The [targeted replay](benchmark/receipts/passage-harness-selected-replay-v1-20261108.json) is faster for known cases.
- Use the [sealed RGB regrid workflow](benchmark/receipts/source-bound-spatial-regrid-workflow-20261110.json) for new spatial features on existing frames. Audit event credit with `python -m pipeline.passage.benchmark.synthetic_replay_audit --help`. Verify the actual physical crossing time in rendered source frames before counting credit.
- To check whether pretracker detections survive a historical handoff gap, use `python -m pipeline.passage.benchmark.raw_detector_handoff --help` with the scored historical report. For synthetic person-level labels, use `training/person_credit_gate.py`. For the echo evidence gate, use `dev.ps1 validate passage-evidence --receipt PATH`.

### Fresh clock cohort

Verify both frozen selections with `python -m pipeline.passage.benchmark.fresh_clock_cohort --verify` and `python -m pipeline.passage.benchmark.fresh_clock_extension --verify` in the repo environment. The [Nov 10–13 primary](benchmark/receipts/fresh-school-clock-cohort-20261110-13-freeze-20261108.json) contains 1,440 minute cells. The [Nov 16–20 backup](benchmark/receipts/fresh-school-clock-cohort-extension-20261116-20-freeze-20261110.json) contains 1,800. Keep their coverage and results separate.

Use `dev.ps1 jetson passage-review catalog --date YYYY-MM-DD` to find marked audit recordings and `pull --session ID` for footage. Copy `validation_audit_opportunities.jsonl` from the recorder status directory with `jetson/deploy/jetson_exec.ps1 -CaptureOutput`. Use `python -m pipeline.passage.benchmark.fresh_clock_opportunities --opportunities PATH` to count due and missed starts. A start needs sealed paired media and verified distinct source cadence of at least 10 FPS per camera. Confirm school attendance and account for outages and unusable time before reviewing. Preserve the preselected scope, including missing cells. If coverage falls short, preselect another extension before inspecting its footage.

### Close the attempt

Record each distinct attempt in `benchmark/receipts/<mechanism>-<trial>-YYYYMMDD.json`. Keep retries and their outcomes in the same receipt when they test the same intervention. Preserve older evidence as recorded. Write new hash-bound text with LF and verify the staged bytes before publishing the hash. Use the receipt to answer four questions.

1. **What changed and why?** Link the real failure or evidence gap, the control and what would falsify the bet.
2. **What ran?** Bind the source revision, launcher and inputs or seeds. State which splits were opened and how to rerun the deciding check.
3. **What happened?** Give paired counts and the decisive slice or exact launch failure. Record the `decision` (`accepted`, `rejected`, `invalid`, or `interrupted`), `reason` and evaluation stage. Mark measurements that never ran as unmeasured.
4. **What changes next?** Name the lesson, what would justify revisiting it, and the next best action. Link supporting evidence and discard disposable scratch.

Publish changes that improve production, add a reusable research tool, preserve useful evidence, or change the next research decision. Work on `main` in this checkout. Keep synthetic setup and retries local until the deciding result. Combine only your contiguous unpublished trial commits before pushing, and retain any referenced original revisions under a local archive tag. Preserve a separate earlier freeze for real confirmation so the evaluation order stays verifiable.

### Laptop commands

~~~powershell
.\dev.ps1 validate passage status
.\dev.ps1 validate passage train --help
.\dev.ps1 validate passage bench --help
~~~

Laptop replay now prunes excluded generated-data directories before source hashing; the source-binding scope is unchanged. The 22-session Nov 20 replay completed in 25.88 seconds with exact diagnostic parity. [Workflow measurement](benchmark/receipts/source-binding-traversal-workflow-result-20261124.json).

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

For the reserved Nov 16–19 confirmation cohort, pull only IDs from the frozen clock selection. Use `inspect --session ID` for filenames, frame bounds and the expected media SHA256; verify the clip bytes against that digest without printing raw `package.json` (it contains track/contact metadata). Save through the explicit heldout route:

~~~powershell
.\dev.ps1 jetson passage-review save --decisions FILE --heldout-manifest pipeline/passage/review/labels/NEW_HELDOUT_BATCH.json
~~~

The target must already exist beside the diagnostic manifest and contain only heldout rows. Initialize a new batch with an empty `sessions` array; do not append to a manifest already hash-bound by a truth receipt. The review writer emits LF JSON; verify staged blob hashes when binding receipts. Earlier Windows-byte receipts remain valid via the [canonical JSON hash mapping](benchmark/receipts/nov17-confirmation-canonical-json-hashes-20261125.json). The save rejects incoming sessions already in the diagnostic manifest, including a second check under the local wiring lock. This is explicit routing, not a cohort-membership or prediction-access guard: verify frozen membership and do not score until candidate and truth eligibility are frozen. [Workflow qualification](benchmark/receipts/heldout-review-routing-workflow-20261125.json).

For independently adjudicated, single-clip, negative-only batches, reuse `review.blind_negative_batch` instead of writing a new verification script. After safe inspection and independent video review, pass the frozen geometry receipt, diagnostic manifest and each explicitly selected session. The helper prints bounded decisions without saving or opening predictions:

~~~powershell
$review = 'pipeline/passage/review'
$base = "$review/output/blind-20261124"
$geometry = 'pipeline/passage/benchmark/receipts/fresh-school-clock-blind-geometry-preflight-20261124.json'
$diagnostic = "$review/labels/passage_current_real_benchmark.json"
$argsForBatch = @('--review-root',$base,'--geometry',$geometry,'--diagnostic',$diagnostic,'--session','SESSION_ID')
$before = (Get-FileHash -LiteralPath $diagnostic).Hash.ToLower()
.\.venv\Scripts\python.exe -m pipeline.passage.review.blind_negative_batch @argsForBatch
~~~

Repeat `--session ID` for each selected recording. Save the printed JSON as the decisions file, initialize a separate heldout manifest and use the normal heldout save above. Run the same helper with `--manifest FILE --decisions FILE --diagnostic-sha256 $before` to verify the saved truth and print receipt-ready hashes, bounds and totals. Add the independent reviewer/selection/provenance limitations to the receipt and verify staged blob hashes before committing. This shortcut rejects positives, uncertainty, changed media, incomplete geometry extent and diagnostic overlap; it does not certify that the coordinator selected the correct cohort or avoided predictions. Preserve the independent raw review and safe inspection files. [Representative trial](benchmark/receipts/blind-negative-batch-workflow-20261125.json).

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

