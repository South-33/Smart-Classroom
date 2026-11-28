# Passage

Passage detects anonymous doorway entries and exits. Start with the selected experiment at the [research checkpoint](#research-checkpoint). Use `dev.ps1 passage-job <action>` to check a run and `dev.ps1 validate passage-experiment` for its preflight. `training/` owns synthetic data and fitting, `benchmark/` owns scoring and receipts, `review/` owns visual truth and saved observations, and the Passage root owns streaming inference.

## Research rules

- **Use the installed cameras and existing hardware only.** Simulate measurements those cameras can provide. Prefer the smallest software change that solves the measured failure. Close any branch that needs a new device and continue with an existing-camera bet.
- **Train, calibrate and select on synthetic data on the development laptop only.** This includes custom runners and threshold or decoder tuning. Real pixels, labels and observation tapes are for failure diagnosis and evaluation. Use them to identify what to simulate. Keep training targets and parameter choices synthetic.
- **Keep the Jetson recording and serving production.** Read its archive for research. Run accuracy replay on the laptop. Defer Jetson profiling, optimization and deployment until there is an accuracy winner worth preparing for the pilot.
- **AI visual review is the default.** Review pixels and save truth before opening baseline or challenger predictions on a blind cohort. Defer unclear intervals. Keep footage in the existing protected archive and local review cache. Use anonymous camera-local continuity, without names, identity embeddings or cross-camera person identification. Camera-visible shape and motion features remain available for counting.
- Change the simulator, perception, architecture, size, objective, decoder or settlement when the evidence calls for it. P065 is the control. Use the laptop compute needed for a strong test.
- Work on `main`. Check status and worktrees. Use `dev.ps1`, keep generated files in the owner's ignored `output/` and put live code trials in `experiment/<question>/`. Integrate reusable work, retire closed trials and protect labels, observations and footage.

## Goal and scoreboard

**Reach 99% precision and 95% recall on fresh, prediction-blind real footage.** First milestone is 96% precision and 93% recall. Measure headline accuracy on preselected clock windows. Review the complete usable span and report targeted hard negatives separately. Count missing footage and deferred intervals as coverage limits. Use independent AI visual review by default.

**P065 is still deployed.** On the frozen Nov 8 diagnostic suite it scores **232 TP / 24 FP / 35 FN (90.63% precision, 86.89% recall)** across 267 truth crossings in 245 aggregate sessions. A score of 249 TP and 10 FP would clear the first milestone on this suite, a gain of 17 TP and a reduction of 14 FP. The earlier **229 / 23 / 33** result used 262 truths. Compare both models on the same frozen suite; later diagnostic labels are separate until scored. [Current error census](benchmark/receipts/p065-current-real-error-decomposition-20261108.json) / [Earlier baseline](benchmark/receipts/birth-backed-role-quantization-20261103.json)

**Promotion requires** the 99% precision and 95% recall target, at least 200 independently reviewed real crossings, 102 fully reviewed hard-negative minutes, three confirmed attended school days, and at least 10 loaded Jetson inference FPS per camera. First establish accuracy on the laptop. Keep diagnostic and confirmation counts separate.

A better harness, a passed oracle and a rejected experiment are useful findings, but none is a better model. Report accuracy progress only with paired event-level results on the same frozen suite. For each bet, name the error it can recover, its falsifier, and the next actual model comparison. A negative result must change the next decision. If successive probes only restate the same ambiguity, change the measurement or model instead of adding another bound or tool. You may replace any software component and take a substantial laptop compute bet when the evidence supports it.

## Research checkpoint

### Current state: physical-time mixed-cadence pipeline & next bets

**Latest decisions (all synthetic; real benchmark unopened, P065 unchanged):**

- **8-FPS frame-step evolution closed:** [long-evolution-mixed-cadence-v1](benchmark/receipts/long-evolution-mixed-cadence-v1-result-20261127.json) ran 60,000 evaluations (300 gen x 100 mutants per arm) from the 8-FPS clean checkpoint (`weighted ES` vs. `best-mutant`) and found no development winner (`15 FPS dev` plateaued at `1/0/13`–`4/0/10` with 3 standalone-negative FPs vs. P065 `8/4/6`). Zero-order noise on frame-index convolutions could not bridge the 8 FPS (125 ms) vs. 15 FPS (66.7 ms) temporal dilation mismatch; `long_evolution.py` was retired. The earlier [40,000-variant P065 search](benchmark/receipts/outcome-reward-scale-result-20261127.json) reached `22/1/6` vs. P065 `14/0/14` on an 8 FPS stress scope but failed its standalone-negative gate (`1` negative FP) and 500 ms timing (`7/16/21` vs. `5/9/23`).
- **Physical-time causal taps (`v60`, 419k params) cleared mixed-cadence dev (`v17`):** Replacing frame-index taps with physical-time millisecond interpolation (`physical_time_linear_v1`), excluding the tracker-association leak (`person.0.weight [58:68]`), and training with AdamW + pairwise peak-margin loss + synchronized co-occurring exit worlds reached **58 TP / 0 FP / 28 FN** (`neg_fp=0`, `57/57` runtime replay parity) on `long-v2` dev vs. P065 **46 / 8 / 40** (`+12 TP`, `-8 FP`) ([v17 dev result](benchmark/receipts/physical-time-mixed-cadence-v17-result-20261128.json)).
- **Unseen 15 FPS final test (`v17-final`) missed canonical recall by 1 TP:** On 15/20 scenes (26 truths) of `long-v2/final-plan.json`, `v17-composed` scored **20 TP / 0 FP / 6 FN** canonical (`6/6` return TP, `0` negative FP) vs. P065 **21 / 0 / 5**, while beating P065 on 500 ms timing (**18 / 2 / 8** vs. **14 / 7 / 12**) and catching **13/13 (100%)** unseen exits (`+2 TP / 0 FP` on staggered 2-person exit pairs). All 3 canonical misses vs. P065 were co-occurring 15 FPS entries suppressed by `peak_negative_scenes_only=False` on Arm 1 ([v17 final result](benchmark/receipts/physical-time-mixed-cadence-v17-final-result-20261128.json)).
- **Expanded `long-v3` split & `v18` result:** Folded the 15 consumed 15 FPS scenes into `long-v3` (`211` source scenes: `147` fit [`121 @ 8 FPS` + `26 @ 15 FPS`] + `64` dev [`40 @ 8 FPS` + `24 @ 15 FPS`, `98` truths]; P065 dev baseline **56 TP / 8 FP / 42 FN**) and generated a fresh unopened 20-scene / 28-truth 15 FPS final plan (`outcome_reward/output/long-v3/final-plan.json`). [physical-time-mixed-cadence-v18](benchmark/receipts/physical-time-mixed-cadence-v18-result-20261128.json) (all 3 arms with `peak_negative_scenes_only=True` + symmetric co-occurring entry/exit + synchronized bilateral deep retreats) reached **59 TP / 0 FP / 39 FN** composed (`neg_fp=0`, 8 FPS `36/0/24`, 15 FPS `23/0/15`), beating P065 globally by `+3 TP / -8 FP` but trailing by 2 TP on 15 FPS (`23` vs. `25`) because later-epoch 15 FPS entry negative peaks rose to `0.55–0.84`.

**Ready next (when resuming training):** No training job is active; `long-v3/final-plan.json` and the real benchmark remain unopened. Two concrete next bets on `long-v3` dev:

1. **ES post-training on top of a strong physical-time checkpoint** ([arXiv:2509.24372](https://arxiv.org/html/2509.24372v3), Algorithm 2): now that physical-time taps solve the 8/15 FPS structural dilation mismatch, test reward-weighted ES (`training/evolution.py`) directly on settled event-level TP/FP/FN + zero standalone-negative FP starting from a physical-time base checkpoint (e.g., `v17-composed` or a mixed-arm physical-time base).
2. **Mixed-arm physical-time training on `long-v3`:** pair a strong negative-suppressed entry arm with co-occurring entry/exit arms so `entry` keeps `neg_max_prob < 0.45` without suppressing co-occurring 15 FPS entries.

**Data history matters:** P065 weights were fitted synthetically, but its [direction composition](benchmark/receipts/passage-box-streams-20261005.json) used real development results. The old real suite is diagnostic, never untouched confirmation. Starting from random weights does not reset a benchmark's exposure history. The current audit verifies exact source separation, clocks, physical truth, visible masks and saved real-label/trace hashes. Shared mannequins, room templates and uncalibrated optics remain limits; root/mask consistency is not proof of natural gait or real-school accuracy.

`training/evolution.py` owns the small seeded ES update. Reuse the existing perception, supervision, causal runtime and event matcher. No separate RL framework is needed. Keep P065 as control and keep the objective hypothesis open to rejection.

#### What the paper actually does

[Paper v3: Evolution Strategies at Scale](https://arxiv.org/html/2509.24372v3), Algorithm 2 and Appendices A.1-A.2:

1. Start each generation from the same parent weights `theta`.
2. Evaluate `N` versions `theta + sigma * epsilon_i`, using Gaussian noise and deterministic outputs.
3. Normalize their rewards: `z_i = (R_i - mean(R)) / std(R)`.
4. Form the next parent: `theta_next = theta + alpha * mean(z_i * epsilon_i)`.

This combines reward-weighted noise directions; it does not simply keep the best child. The paper absorbs `1/sigma` into `alpha`. Countdown used `N=30`, `sigma=0.001`, `alpha=0.0005`; these are reference settings, not Passage defaults. Seed regeneration reduces memory. Its evidence concerns LLM tasks, not camera counting. Forward-only optimization still requires population evaluations. Appendix A.7 selects math checkpoints using evaluation scores; keep Passage's independent tests sealed instead.

#### Passage experiment brief

- **One small implementation.** Reuse PyTorch, `training.scene_crossing.evaluate` and the existing production settlement/event matcher. Use `training.runtime_replay.replay_runtime_tape` to check the prepared evaluator against complete causal runtime replay. Verify parity before using a faster cached path. Keep one trial under `experiment/outcome_reward/`; no separate RL framework, service or parallel scoring implementation is needed.
- **Reward physical events.** Author and freeze one reward from one-to-one, direction-and-time matched TP/FP/FN. Wrong direction, duplicate events, misses and close-group undercounts must cost reward. Include all truths; do not silently discard unobservable misses. Never optimize net occupancy alone: one entry and one exit are two events even when occupancy returns to zero. Test silence, duplicates, wrong directions and counterflow before a long run. Freeze reward weights, aggregation and positive/negative family balance on synthetic development inputs.
- **Use explicit controls.** Keep unchanged P065 and a conventional optimizer control. Freeze each new data, initialization, architecture or objective comparison as a distinct bet. Report examples, updates, candidate evaluations, selection overhead and actual laptop time; equal epochs do not mean equal compute. Changing optimizer and objective together does not isolate either cause. Keep training on the verified laptop device and record the actual tensor device, not just CUDA availability.
- **Keep three data roles.** Synthetic fit data supplies losses and rewards; synthetic development data chooses checkpoints, thresholds and architectures; a reserved final scope tests one frozen candidate. Keep matched arms and camera layouts together, and check physical paths and source hashes rather than names alone. Previously opened synthetic tests may become fit/development data for a new experiment only with a newly reserved final scope; never rename consumed evidence independent. Real data remains diagnosis/evaluation only. A clean initialization does not change these roles. Include ordinary traffic, retreats, occupied negatives, fragmented tracks, close crossings and counterflow. Freeze the deciding event-count gain, FP ceiling, recall floor and per-family preservation limits before opening final synthetic scores. Require improvement over P065 without extra FP, plus the frozen regression gates. Keep reward/selection curves separate from that final check. A successful synthetic candidate can advance to one frozen real comparison; real data never chooses weights or thresholds. The first real milestone remains 249 TP / at most 10 FP on the frozen 267-truth diagnostic suite, then fresh confirmation at the production bar.
- **Measure before spending days.** First reproduce P065 scoring and measure population cost and reward spread on synthetic fit data. Use the same batch and scene seeds for every member in a generation. Reuse only preparation independent of changed weights; recompute neural features, scores and proposals when their producer changes. Evaluate sequentially on the laptop if that is simplest. Choose noise/update scales and the optimized parameter set from this pilot; measure headroom before restricting the search to a small head. Commit the bounded run's wall-time, generation budget and stopping criteria in its existing freeze. Extend compute when selection curves justify it; never promise a speedup from inference-only arithmetic.
- **Make the result reproducible.** Restore every member from the same unmodified parent, including buffers, and reset causal state per scene. Preserve declared input exclusions in both perturbations and updates. A zero reward spread must produce a finite, explained no-update; it is not proof all ES scales fail. Save the parent, RNG/sampler state, generation position and input bindings so resume reproduces the same next update. Keep the best selection-qualified parent separately from the current search parent; improvement need not be monotonic. Test restoration, zero-spread handling and interrupted/resumed parity. Stop a finite evaluation when its gate is unreachable; stop optimization using its frozen budget and selection evidence, not one bad child.

**Close the bet with a model comparison.** Keep the raw result and a short decision receipt. If fit reward rises without held-family gains, investigate simulation/representation transfer; if the reward stays flat after a fair pilot, close that optimization setup. Neither outcome establishes that all camera software has reached its ceiling. Prefer the next materially different, evidence-backed intervention over another wrapper, bound or cosmetic success claim.

### Evidence to carry forward

P065 remains deployed. No challenger has qualified. The reviewed pool includes 17 duplicate/wrong-direction FP and 12 close-crossing FN; the recoverable count is unknown. Earlier bounds describe limited representations and cannot veto this objective test.

| Finding | Deciding evidence |
| --- | --- |
| Synthetic generalization remains poor | [Diversity comparison](benchmark/receipts/joint-diverse-comparison-v1-result-20261125.json): 40 scenes / 60 truths; diverse training 20 TP / 4 FP / 40 FN, expanded training 18 / 2 / 42. More source volume alone did not pass the gate. |
| Learned event sets show headroom and unsafe shortcuts | [Interval-set result](benchmark/receipts/transfer-interval-set-model-v2-result-20261126.json): 36 / 3 / 4 versus P065 18 / 1 / 22 on one consumed fold; both standalone negatives false-positive and four counterflow misses. This is synthetic diagnosis, not real improvement. |
| Counts and simple motion cannot resolve every history | [Visibility lattice](benchmark/receipts/transfer-anonymous-visibility-lattice-v1-result-20261127.json) is an abstract ambiguity bound. [Snippet direction](benchmark/receipts/transfer-snippet-direction-witness-v1-result-20261127.json) rejects wrong joins and a genuine reversal. Neither proves an accuracy ceiling for richer camera evidence. |
| Retarget/contact sweeps did not qualify natural gait | [Native clip result](benchmark/receipts/transfer-native-clip-skin-v1-result-20261127.json) preserves an exact attachment adapter but rejects the supplied floor behavior. Source qualification is separate from model qualification; stop repeating equivalent floor/offset sweeps. |

Search other decisions with `receipt_search --query MECHANISM --limit 6`. Original paths and hashes remain provenance. Retired helpers are recoverable through Git, including `archive/passage-before-cleanup-20261127`, `archive/passage-evolution-before-handoff-20261127`, and `archive/passage-before-cleanup-20261128`; do not restore whole abandoned systems to read one result. Keep bound caches, checkpoints, observations and labels. Qualify source properties the experiment actually depends on and check usage rights before production-oriented fitting. UnderPressure is noncommercial, AMASS standard terms restrict commercial training, and GroundLink rights remain unresolved in the saved evidence.

### Real evidence and restart state

`long-v3` mixed-cadence sources are prepared (`outcome_reward/output/long-v3/`) and no training job is active. Check `dev.ps1 passage-job` before launching any new run. Jetson availability does not block laptop research. Keep production P065 serving and recording.

The Nov 10-13 primary, Nov 16-19 confirmation, Nov 20 diagnosis, Nov 23-24 diagnosis extension and Nov 26 confirmation are separate scopes. Consult their freezes and individual truth receipts for eligible coverage; do not combine quiet minutes into headline accuracy. The earlier Nov 16-19 review retained three crossings and about 256.31 bounded negative minutes, without qualified promotion exposure. Nov 20 is consumed diagnosis, not confirmation.

All 14 saved Nov 26 batches now verify: 56.159 bounded media minutes, zero crossings, no attended-day or promotion-exposure credit. This adds evidence, not crossing recall. Next is zero-based chronological index 22 (`20261126_154015_c0b1d1d2`) in the [Nov 26 selection](benchmark/receipts/nov26-clock-confirmation-freeze-20261127.json); use its [geometry preflight](benchmark/receipts/nov26-confirmation-geometry-preflight-20261127.json), source readiness and normal blind review. Batch 12's previously unfinished save is [verified](benchmark/receipts/nov26-confirmation-batch12-truth-20261127.json). Keep heldout truth outside the diagnostic manifest. The six remaining sources are temporarily protected through December 4, 07:56 Bangkok time; recheck availability when resuming. After this fixed queue, diagnose the low crossing yield before expanding quiet-minute review.

### Reusable tools

Search decisions with `python -m pipeline.passage.benchmark.receipt_search --query MECHANISM --query FAILURE --limit 6`; do not read every receipt into context. `receipt_recover --receipt PATH` locates exact historical source bytes, including retired helpers. Add `--render-sources` to audit explicitly bound RGB/mask bundles. Historical paths and hashes stay unchanged.

- `benchmark.settlement_trace` reads frozen anonymous tapes, replays production proposals/settlement, and compares replays with camera-local ID remapping. `track_audit_snapshot` reuses bound masks and original audit credits. Keep privileged synthetic credit out of inference.
- `benchmark.source_clock_preflight` checks complete rendered event/settlement clocks before acquisition. `mask_scope` checks the planned mask schedule; neither substitutes for pixel-byte verification.
- Retained native skin/clip/preview adapters and `surface_intersection_cache` support exact source inspection. `cover_index` supports repeated cover scoring. Read their qualification receipts before reuse. A reusable adapter does not qualify the failed source or model.
- Other closed experiment implementations and their tests live in Git. Bound caches, checkpoints, observations and review evidence remain in their ignored owner directories. Recover only what the next measured question needs.

## Research loop

1. **Locate a recoverable real failure.** Read the audited baseline and recent reviewed evidence. Separate acquisition, perception/tracking, feature packing, model scores and settlement. Rank errors by frequency and impact; name the owner that can remove them. Empty footage does not establish crossing recall.
2. **Reproduce the failure in synthetic data.** Match the model-visible timing, visibility, track churn and settled event error. Add confusable negatives, genuine returns, close/counterflow crossings and ordinary controls. Reuse `training/reconstructions/`, `validate passage render`, `render-busy` and production replay where applicable.
3. **Choose one substantial bet.** Estimate the error pool it can affect. Compare it with a different mechanism. Freeze the control, held physical families, minimum event-count gain, allowed regressions and falsifier before selection. For the current ES bet, first test objective sensitivity on actual synthetic inputs. Use bounds only when they can settle a real uncertainty; do not stack abstract tests in place of a model comparison.
4. **Run fairly on the laptop.** One heavy job at a time. Check `dev.ps1 passage-job ACTION` before launch/resume. Read a completed result rather than rerunning it; completed rejected trials stay closed after helper retirement. For an unfinished action, follow the reported disposition and resolve binding drift before scoring. Use a supervised process with hidden windows and redirected logs. Resume at scene/arm boundaries and persist compact features. Budget enough compute to settle the question; stop a finite evaluation when its frozen gate becomes unreachable. Use the frozen optimization budget and selection curve to judge training.
5. **Compare once on frozen real evidence.** First require held-family synthetic improvement through the complete causal perception/settlement path against P065. Freeze candidate bytes, code/config, baseline, independently saved truth and eligibility before opening real predictions. Compare the same suite and scorer; include per-event outcomes and coverage limits. Consumed real results diagnose what to simulate next, never select parameters. Fresh confirmation requires a new prediction-blind scope.
6. **Close the decision.** Keep the evidence and its limits. Integrate useful code; retire rejected launchers. State what the result changes about the next bet. A modest accuracy gain can be useful, but report its exact size and distance from the milestone. Do not count tooling, cleanups, oracle passes or training fit as deployed-model improvement.

### Freeze and run a decisive test

Use existing acquisition, source-binding, scoring and review owners. Add a tool only when an observed bottleneck prevents the next test; report tool speed or integrity gains separately from accuracy. Exercise a new helper on small consumed synthetic inputs before freezing it. Do not inspect fresh validation scores during this smoke check.

Commit clean helper bytes locally, then seal an authored draft with `kind`, `date`, `helper_path`, `result_path`, `scope`, `target`, `method`, `gate`, `limits` and explicit `bindings.files`. A seal binds the helper, tests and inputs; it does not discover omitted dependencies or certify scientific interpretation.

~~~powershell
.\dev.ps1 validate passage-receipt seal --draft DRAFT.json --freeze FREEZE.json --test TEST.py
.\dev.ps1 validate passage-receipt run --freeze FREEZE.json --freeze-sha256 SEAL_SHA256
~~~

Repeat the same run command after a lost tool session to verify a completed result without relaunching it. Partial/invalid results are rejected rather than overwritten. For other launch contracts, use `passage-run` and `passage-receipt verify`. `derive --parent` can reuse unchanged bound inputs; `--legacy-parent` explicitly verifies older contracts. `record` combines the verified result with an authored decision. Use each subcommand's `--help`; keep complete contracts and measurements in receipts.

Qualify source properties needed by the hypothesis. Natural gait/contact qualification matters when conclusions depend on gait/contact. It must not become a universal prerequisite for a software measurement test. Use paired controls to detect source artifacts, state limits, and require held physical families and a settled P065 comparison before a transfer claim.

### Fresh clock cohort

Verify both frozen selections with `python -m pipeline.passage.benchmark.fresh_clock_cohort --verify` and `python -m pipeline.passage.benchmark.fresh_clock_extension --verify` in the repo environment. The [Nov 10-13 primary](benchmark/receipts/fresh-school-clock-cohort-20261110-13-freeze-20261108.json) contains 1,440 minute cells. The [Nov 16-20 backup](benchmark/receipts/fresh-school-clock-cohort-extension-20261116-20-freeze-20261110.json) contains 1,800. Keep their coverage and results separate.

Use `dev.ps1 jetson passage-review catalog --date YYYY-MM-DD` to find marked audit recordings and `pull --session ID` for footage. Copy `validation_audit_opportunities.jsonl` from the recorder status directory with `jetson/deploy/jetson_exec.ps1 -CaptureOutput`. Use `python -m pipeline.passage.benchmark.fresh_clock_opportunities --opportunities PATH` to count due and missed starts. A start needs sealed paired media and verified distinct source cadence of at least 10 FPS per camera. Confirm school attendance and account for outages and unusable time before reviewing. Preserve the preselected scope, including missing cells. If coverage falls short, preselect another extension before inspecting its footage.

### Close the attempt

Record each distinct attempt in `benchmark/receipts/<mechanism>-<trial>-YYYYMMDD.json`. Keep retries and their outcomes in the same receipt when they test the same intervention. Preserve older evidence as recorded. Write new hash-bound text with LF and verify the staged bytes before publishing the hash. Use the receipt to answer four questions.

1. **What changed and why?** Link the real failure or evidence gap, the control and what would falsify the bet.
2. **What ran?** Bind the source revision, launcher and inputs or seeds. State which splits were opened and how to rerun the deciding check.
3. **What happened?** Give paired counts and the decisive slice or exact launch failure. Record the `decision` (`accepted`, `rejected`, `invalid`, or `interrupted`), `reason` and evaluation stage. Mark measurements that never ran as unmeasured.
4. **What changes next?** Name the lesson, what would justify revisiting it, and the next best action. Link supporting evidence and discard disposable scratch.

Publish changes that improve production, add a reusable research tool, preserve useful evidence, or change the next research decision. Work on `main` in this checkout. Keep synthetic setup and retries local until the deciding result. Fold setup and retry commits into one coherent local result; retain referenced original revisions under a local archive tag. Push only when explicitly requested. Preserve a separate earlier freeze for real confirmation so the evaluation order stays verifiable.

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
   For a short tracker gap or exact-frame diagnostic, use `inspect --session ID --format image --start-frame N --end-frame N` (1-24 inclusive source frames). It returns every retained frame in chronological sheets of up to six, with media, clock, decoded-pixel and sheet digests. Rejects omitted frames and refinements; does not open predictions or decide truth. [Workflow qualification](benchmark/receipts/exact-source-frame-inspection-workflow-20261125.json).
3. Label and save through the normal CLI. Inspect pixels before opening any predictions or candidate-selected diagnostics. Save completed review batches and commit the labels with their coverage. Keep commits local unless the user requests a push. Keep the canonical manifest and saved observations. Review media under `review/output/video_reviews/` is disposable.

For the reserved Nov 16-19 confirmation cohort, pull only IDs from the frozen clock selection. Immediately before independent visual review (including cached clips), run `dev.ps1 jetson passage-review source-status --session ID [--session ID ...]` on the selected IDs. Skip unavailable original sources for canonical confirmation, record the coverage loss, and save qualified reviews promptly. This point-in-time check opens no predictions; it does not guarantee retention or replace byte-level verification during save. Before full pull, run `dev.ps1 jetson passage-review source-geometry --session ID [--session ID ...]` on preselected IDs. Inspect the returned hashed local JPEG sheets (outside left, inside right; first, middle, penultimate source frames). Keep unusable/mixed/unreadable samples as explicit deferred coverage, never negative truth; three samples cannot certify the intervening span. Keep the original clock selection. Independently review full usable spans and verify cadence and original source bytes during save. [Geometry workflow trial](benchmark/receipts/source-geometry-workflow-result-20261126.json). [Live workflow trial](benchmark/receipts/source-readiness-workflow-result-20261126.json).

For new independent confirmation, prepare unannotated media from the four original files (camera_a.mp4, camera_b.mp4, manifest.json, timing.jsonl). Use `dev.ps1 jetson exec` to obtain the remote sha256sum inventory as `remote-sha256.txt`, and `dev.ps1 jetson pull` to retrieve those files into one local source directory named by recording ID. Run `python -m pipeline.passage.review.raw_video --source <raw-session-dir> --output <review-dir> --template <bound-raw-review-manifest.json>` (template supplies prompt, schema, model and effort only). The preparer verifies source hashes, extent, clocks, lossless decoded pixels and original F headers; it keeps short sources whole, automatically splits oversized clips with overlap, and verifies cached media on repeat. Use the emitted manifest with `independent_video run` and `verify`; reconcile any overlapping review boundaries, and defer unsupported spans. The normal annotated package remains the canonical frame-mapping and save path, not the independent raw reviewer input. Do not send tracking overlays to new blind confirmation reviewers. [Workflow qualification](benchmark/receipts/raw-review-preparation-workflow-result-20261127.json).

Use `inspect --session ID` for filenames, frame bounds and the expected media SHA256; verify the clip bytes against that digest without printing raw `package.json` (it contains track/contact metadata). Save through the explicit heldout route:

~~~powershell
.\dev.ps1 jetson passage-review save --decisions FILE --heldout-manifest pipeline/passage/review/labels/NEW_HELDOUT_BATCH.json
~~~

The target must already exist beside the diagnostic manifest and contain only heldout rows. Initialize a new batch with an empty `sessions` array; do not append to a manifest already hash-bound by a truth receipt. The review writer emits LF JSON; verify staged blob hashes when binding receipts. Earlier Windows-byte receipts remain valid via the [canonical JSON hash mapping](benchmark/receipts/nov17-confirmation-canonical-json-hashes-20261125.json). The save rejects incoming sessions already in the diagnostic manifest, including a second check under the local wiring lock. This is explicit routing, not a cohort-membership or prediction-access guard: verify frozen membership and do not score until candidate and truth eligibility are frozen. [Workflow qualification](benchmark/receipts/heldout-review-routing-workflow-20261125.json).

After independent review, choose exact boundary, overlap and activity frames together and run `python -m pipeline.passage.review.raw_context --raw-dir RAW_DIR --sheet start=0,1,15,30 --sheet activity=275,285,310,340` (example frame numbers; repeat `--sheet NAME=F,F,...`, up to 12 frames per sheet). It verifies bound raw media, reuses decoded frames, preserves pixel-exact F headers and publishes context PNGs and `boundary-context.json` with row mappings. It refuses to overwrite existing evidence; use `--output` with a separate existing directory for trials. View the sheets before deciding truth. [Workflow comparison](benchmark/receipts/raw-context-workflow-20261127.json).

For the current raw, overlapping-clip negative-only workflow, write explicit coordinator source-frame decisions (omit `media` and `reviewed_media` before canonical pull) and run `raw_negative_batch` with `--preflight` instead of `--manifest HELDOUT_MANIFEST`. Only after it passes, pull the canonical package, bind its media fields, save via the explicit heldout route above, and run `python -m pipeline.passage.review.raw_negative_batch --raw-dir RAW_DIR --review-dir INDEPENDENT_DIR --geometry GEOMETRY_RECEIPT --diagnostic DIAGNOSTIC_MANIFEST --diagnostic-sha256 BEFORE_HASH --decisions DECISIONS --manifest HELDOUT_MANIFEST`. It prints receipt-ready hashes, intervals, clocks and totals; rejects gaps, overlaps, accepted unreported or unclear frames, positive reviews and changed source/truth bindings. It never saves truth or opens predictions. Add coordinator selection, activity and limitation notes and verify staged JSON bytes. [Three-batch parity trial](benchmark/receipts/raw-negative-receipt-workflow-20261127.json).

For the older single-clip negative-only workflow use `python -m pipeline.passage.review.blind_negative_batch --help`. It checks independently reviewed bounds, media/clock bindings, geometry extent and diagnostic overlap without saving or scoring. Use explicit `--end-frame SESSION_ID LAST_CERTIFIED_FRAME` when a reviewed tail is uncertain; record the deferral. After heldout save, verify with the same helper and the original diagnostic hash. Neither negative-batch helper proves cohort selection or prediction blindness; the coordinator owns those decisions. [Boundary/clock contract](benchmark/receipts/blind-negative-boundary-clock-workflow-20261125.json).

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

