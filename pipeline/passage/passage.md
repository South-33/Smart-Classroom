# Passage

Passage detects anonymous entry/exit events from the existing two-camera perception stream. It is enabled in production; named attendance and live room presence have independent owners. The development rule is **train and calibrate on synthetic data; review and benchmark on real recordings**.

The model and settlement stay identity-free. A confirmed event can carry the
camera-local source/arrival track IDs that supplied its causal support. The
runtime owner may join accepted face identity to those exact tracks after the
Passage decision. That enrichment is downstream metadata only; it is not a
Passage input, cross-camera ReID feature, score adjustment or calibration rule.

## Runtime decision rules

The model and shared `scene_crossing.py` runtime own these decisions. This section
explains their purpose; the loaded model/profile and runtime snapshot own values.
These are existing settlement choices to evaluate, not evidence of production accuracy.

| Rule | Purpose / evidence |
| --- | --- |
| Causal source-time sampling; stale camera observations excluded; bounded person/history capacity | Keep live and replay inputs comparable without using future pixels. Snapshot reports sample policy, camera age and population caps |
| Camera-local IDs route motion/lifecycle histories; names and appearance are excluded | Reuse perception without injecting identity or cross-camera ReID |
| Directional model scores pass the frozen decoder thresholds/delay and lane reuse policy | Turn temporal peaks into separate anonymous event proposals. Loaded profile owns the operating settings |
| Population/lifecycle support limits proposal counts | Avoid turning detector churn or repeated score peaks into extra people |
| Source departure and destination arrival support confirm direction; unsupported proposals defer then expire | Reject unsupported activity while bounding delay. `recent_support_decisions` reports status/reason and evidence times |
| Entry-source lateral-motion veto, bounded endpoint freshness and long-history stability | Reject corridor pass-bys and stale/reused source support. These hand rules can also cause misses and deserve separate evaluation |
| Balanced counterflow and one-for-one masked replacement handling | Preserve supported simultaneous flows when net counts alone hide them. `recent_support_edges` identifies support origin |
| Bounded FIFO worker; overflow drops oldest pending work and increments counters | Protect live camera freshness and make evidence loss explicit |

Recording acquisition's paired bottom-contact rule is independent of these model
rules. It selects high-rate footage; it does not declare entry, exit or attendance.
For a missing crossing, separate absent observations, a low model score, settlement
withholding and worker drops before changing the model. Support diagnostics are a
bounded live history; retained source observations and frozen-profile replay recover
an older decision when that history has rolled over.

## Model development

### Objective and scoreboard

Passage is a continuously improved model, not a sequence of isolated research probes. The durable loop is:

**reviewed real failure -> synthetic reproduction -> synthetic training/selection -> frozen challenger -> reviewed real comparison -> keep or reject.**

Training, epoch selection, loss weighting, thresholds and calibration use **synthetic data only**. Run ordinary synthetic fitting and candidate selection on the development laptop by default; do not take the Jetson production runtime down just to train. Use the Jetson after an accuracy candidate survives for hardware-specific runtime, latency, memory and deployment evidence. Reviewed real recordings are the external scoreboard and the source of failure mechanisms to reproduce. Real labels, saved real feature tapes and candidate predictions never enter an optimizer or tune a candidate after its real score is known.

**P065 is the current production baseline.** On the currently retained 267-session reviewed suite, the accepted runtime around P065 has 229 matched crossings, 33 misses and 23 false events across 262 truth events: **90.87% precision / 87.40% recall**. The [birth-backed timing receipt](benchmark/receipts/birth-backed-role-quantization-20261103.json) owns that comparison. The long-term production goal remains at least **99% precision / 95% recall** across several candidate-blind reviewed real days, including crowded/close crossings and hard negatives.

A new model is meaningful progress only when it improves the reviewed-real scoreboard or unlocks a clearly necessary upstream capability that immediately leads to a challenger. Synthetic AP, loss, oracle headroom and information-probe gains are supporting evidence; they are not model-quality progress by themselves.

Track the real scorecard by at least:

- overall TP / FP / FN, precision and recall;
- entry versus exit;
- dense/crowded and close/back-to-back crossings;
- duplicates and wrong direction;
- fragmentation / missing-observation cases;
- hard negatives and camera-manipulation / out-of-FOV categories;
- decision delay and Jetson worker cost for candidates that survive accuracy evaluation.

Do not hide a trade by reporting F1 alone. A candidate that gains recall by creating comparable false events, duplicates or wrong-direction events is not automatically better.

### Improvement contract

Every active iteration must have one named weak point and one intended challenger. Keep **one active Passage model experiment** unless a second job is only generating independent evidence for the same frozen question.

1. **Measure the real weakness.** Start from the frozen reviewed-real benchmark and candidate-blind new review. Rank repeated failures by product impact and frequency. Inspect pixels plus retained detector/tracker/Passage evidence. The real benchmark chooses *what to fix*, not model hyperparameters.
2. **Reproduce the mechanism synthetically.** Build or improve a deterministic procedural family that produces the same model-visible failure and matched negatives. Verify the relevant observation sequence, not only physical truth. If synthetic data cannot reproduce the real mechanism, fix the simulator/perception reconstruction before changing the model.
3. **Train a challenger.** Train/calibrate only on synthetic train/development populations. Prefer a real model change over another diagnostic: representation, supervision, capacity, event objective, or justified settlement behavior. Preserve broad synthetic controls so the target family cannot teach a shortcut.
4. **Freeze before real evaluation.** Freeze weights, thresholds, decoder behavior, source bindings, synthetic selection evidence and the exact reviewed-real manifest scope before scoring the challenger on real labels.
5. **Evaluate once on reviewed real.** Compare baseline and challenger on the same frozen manifest. The first real result is the decision result for that candidate. Do not tune thresholds, epochs, architecture, family weights or post-processing against that real result and call it the same candidate.
6. **Keep or kill.** Keep a challenger only when it makes the real system materially better and does not create an unacceptable regression. Reject it cleanly otherwise, record the causal lesson in a compact receipt, remove active experiment machinery and move to the next weak point.
7. **Confirm important gains with fresh review.** Before production promotion, add candidate-blind reviewed recordings captured/selected without seeing challenger predictions. Major promotion claims need fresh-day confirmation, not repeated optimization against the same reviewed suite.

This is an endless loop. After a promotion, the promoted model becomes the new baseline, the reviewed-real error census is recomputed, and the next largest weakness becomes the next iteration.

### What the agent should optimize for

The default work unit is a **candidate iteration**, not a diagnostic paper trail. A useful iteration should normally end with a frozen model artifact and a real baseline-versus-challenger report.

Use a diagnostic only when it answers a blocker that prevents choosing the next model change. One bounded information/coverage probe is acceptable. Do **not** chain several readout, residual, selector, threshold or ownership probes when the first result already points upstream. If a diagnostic passes, build the challenger next. If it fails, change the missing upstream representation/data mechanism instead of creating a nearby variant.

Do not count these as meaningful model progress by themselves:

- lower synthetic validation loss;
- higher synthetic AP/AUROC without a challenger;
- oracle headroom that is not expressible at runtime;
- a new helper, receipt, freeze or selector;
- another downstream residual/readout over the same insufficient observations;
- a synthetic-only gain that never reaches reviewed-real evaluation.

They are useful only when they shorten the path to a better reviewed-real model.

### Real-data boundaries

Reviewed real data has two jobs:

1. **Failure discovery:** determine which behaviors the current baseline gets wrong and what the visible/perception evidence looked like.
2. **External validation:** judge a synthetic-selected frozen challenger.

Reviewed real labels may guide *which physical mechanism to simulate*. They must not supply numeric training targets, replay batches for gradient updates, epoch selection, loss weights, thresholds or candidate-specific post-hoc rules. Do not distribution-match synthetic data to a handful of reviewed windows. Reproduce the causal mechanism, then vary it broadly.

The committed `review/labels/passage_current_real_benchmark.json` is the active evaluation manifest. Candidate-blind new review should continually expand it, especially with hard negatives and the current failure slice. Repeated use of a known real benchmark can still cause researcher overfitting even without gradient updates; therefore treat one-shot real results as decisions, and confirm important gains on fresh reviewed sessions collected after the candidate was frozen.

### Synthetic reconstruction

A synthetic family is useful only when the current baseline fails for the same observable reason as the reviewed real case. Check the full causal chain when needed:

- physical trajectory and camera visibility;
- detector boxes / confidence / pose availability;
- tracker admission, fragmentation, lifecycle and local IDs;
- person-capacity truncation and feature packing;
- model-visible temporal traces;
- model scores / proposals;
- decoder and settlement support.

Build matched positives and negatives around the mechanism. Include both directions, multiple people, close timing, unrelated activity, fragmentation and cadence variation when they can confound the target. A procedural world that merely produces the same final TP/FN label but a different observation failure is not a valid reproduction.

Retired experiments belong in Git and receipts, not in this owner. Keep only lessons that change a future decision.

### Current weakness and active iteration

The current actionable neural weakness is **sparse exit handoff gaps inside the broader crowded/close-exit and sequential-multiplicity problem**. The retained reviewed miss triage found 33 aggregate misses; 20 were below the loaded P065 threshold and exits made up 16 of those low-score misses. Fresh synthetic confirmation now isolates a causal model-visible discriminator for one important subset: true handoff exits contain anonymous outside-birth lifecycle evidence, while matched retreat negatives do not. High-score misses still include proposal/support competition, so not every miss is a neural-score problem. The [reviewed miss-mechanism receipt](benchmark/receipts/reviewed-miss-mechanism-triage-20261103.json) owns the real failure split.

Recent synthetic results narrow the next step:

- Camera-local routed temporal state contains strong multiplicity information. The fresh routed-count gate raised independent-dev 2+ AP from 0.0996 to 0.7858 over a matched P065-hidden control, local multiplicity from 0.0826 to 0.9418 and multi-crossing from 0.2565 to 0.8917. Dense-crowd 2+ AP still failed at 0.01538. [Routed-count result](benchmark/receipts/track-routed-window-count-v1-result-20261105.json).
- A structural capacity census showed that retaining 16 camera-local hypotheses instead of 8 raised dense clean-route support from 68.3% to 92.7% while preserving the exact top-8 production prefix. [Capacity result](benchmark/receipts/route-capacity16-support-census-v1-result-20261105.json).
- The matched capacity gate then rejected cap-16: on fresh synthetic dev, dense 2+ AP fell from 0.18425 at cap-8 to 0.07485 at cap-16, while local multiplicity also regressed. Expanded routed capacity is closed as the dense fix. [Capacity gate result](benchmark/receipts/track-routed-window-count-cap16-v1-result-20261105.json).
- The upstream observation check found a simulator shortcut: on the same eight dense physical worlds, the sampled no-crossing control had zero actor-camera fragmentation while crossing/turnback worlds already contained substantial local-ID churn. Temporally coherent overlapping-box merge/split bursts now feed production TrackTrack on positive and negative dense worlds; the unchanged no-crossing world gained two fragmented actor-camera pairs. [Observation reproduction](benchmark/receipts/dense-merge-split-observation-reproduction-v1-20261105.json).
- The first trained exit-only challenger on that observation process improved independent synthetic dev from 141 TP / 28 FP / 48 FN to 145 TP / 31 FP / 44 FN, but dense crowd changed from 42 TP / 21 FP / 26 FN to 43 TP / 25 FP / 25 FN. It was rejected before reviewed-real replay. The dense generator itself was still positive-heavy: six crossing patterns for two no-crossing/turnback patterns. [V2 result](benchmark/receipts/dense-merge-split-exit-challenger-v2-result-20261105.json).
- Rebalancing dense requested-crossing tasks and no-crossing/turnback controls fixed that precision regression. V3 improved independent synthetic dev from 115 TP / 22 FP / 42 FN to 119 TP / 19 FP / 38 FN, with duplicates falling from 5 to 2. Dense crowd itself did not recover another truth event: 25 TP / 19 FP / 11 FN became 25 TP / 18 FP / 11 FN, so the frozen dense-recall gate rejected V3 before reviewed-real replay. [V3 result](benchmark/receipts/dense-merge-split-exit-challenger-v3-result-20261105.json).
- Dense-only focal supervision with full P065 source preservation was too restrictive. V4 selected epoch 0 on synthetic validation; independent dev was therefore exactly P065 at 136 TP / 22 FP / 34 FN, including dense 31 TP / 19 FP / 18 FN. It was rejected without reviewed-real replay. [V4 result](benchmark/receipts/dense-merge-split-exit-challenger-v4-result-20261105.json).
- Retired-fragment memory did not recover the missing exits. V6 kept entry behavior exactly matched on paired V46/V56 independent dev, but exit changed from 53 TP / 1 FP / 31 FN to 50 TP / 1 FP / 34 FN; dense error also worsened by one. The extra stale token is therefore closed as the dense fix even though the synthetic population exercised it heavily (13,084 train, 6,620 validation and 5,813 independent-dev retired tokens). [V6 result](benchmark/receipts/dense-merge-split-exit-challenger-v6-result-20261105.json).
- Selecting V5 epochs by settled synthetic behavior instead of focal loss chose epoch 7, but the gain did not transfer to the dense target. On untouched independent dev, errors fell from 57 to 55 and precision rose from 87.32% to 89.71%, while recall fell from 76.07% to 74.85%; dense crowd lost three true events (23 TP / 11 FP / 19 FN to 20 TP / 8 FP / 22 FN). V5 was rejected before reviewed-real replay. [V5 result](benchmark/receipts/dense-merge-split-exit-challenger-v5-result-20261105.json).
- Moving camera-local temporal routing before anonymous pooling also failed to generalize on the corrected simulator. V7 selected epoch 2 after validation dense error improved from 39 to 36, but untouched independent dev left dense exactly unchanged at 23 TP / 11 FP / 18 FN and lost one TP each on local multiplicity and multi-crossing; overall changed from 118 TP / 12 FP / 44 FN to 116 TP / 12 FP / 46 FN. The cap-8 routed residual is therefore closed as the current dense fix before reviewed-real replay. [V7 result](benchmark/receipts/track-routed-temporal-v2-result-20261105.json).
- Extending the dense simulator to long sequential exit replacement made the target mechanism substantially more realistic, but a simple exit-only P065 adaptation still did not recover dense truth. V8 improved untouched independent dev overall from 145 TP / 22 FP / 41 FN to 147 TP / 19 FP / 39 FN, with better local multiplicity, multi-crossing and wrong-direction counts, but dense crowd changed from 49 TP / 14 FP / 16 FN to 48 TP / 12 FP / 17 FN. It therefore failed the frozen dense-recall gate and stopped before reviewed-real replay. [V8 result](benchmark/receipts/dense-merge-split-exit-challenger-v8-result-20261105.json).
- Geometry-only post-hoc continuity is not safe enough to bridge that churn. On 48 untouched dense independent-dev worlds, the frozen camera-local matcher recovered 83 of 165 eligible fragment births but made 49 wrong predecessor links: 62.88% precision at 50.30% coverage. Sequential turnbacks were especially ambiguous. Reject geometry-only stitching before any model or production change. [Continuity result](benchmark/receipts/camera-local-continuity-v1-result-20261105.json).
- TrackTrack's own rejected lost-route evidence is also not a safe identity bridge. Native/reference tracker outputs stayed exact on eight parity worlds, but the calibration-selected reciprocal/cost/margin gate transferred from 3 correct / 0 wrong links to only 4 correct / 3 wrong on untouched dense dev: 57.14% precision at 1.63% coverage. It made wrong links on sequential exits and a matched sequential no-crossing control. Reject the predecessor sidecar before any Passage model change and remove the diagnostic runtime plumbing. [Rejected-route result](benchmark/receipts/rejected-lost-predecessor-v1-result-20261105.json).
- The first anonymous temporal-attention run is scientifically invalid, not a promotion result. Its helper instantiated trainable query/key/value weights before applying the declared model seed. The first run selected epoch 7, while an exact-seed retry selected epoch 6 and produced an apparent synthetic pass, proving adapter initialization depended on ambient RNG state. The retry branch was removed and reviewed real remained unopened. [V1 invalidation](benchmark/receipts/anonymous-temporal-attention-v1-invalidation-20261106.json).
- Correctly seeded anonymous temporal attention did not recover the missing dense exits. V2 selected epoch 2 with its exact adapter state frozen before independent dev. On untouched dev, overall changed from 149 TP / 31 FP / 37 FN to 148 TP / 25 FP / 38 FN; dense crowd changed from 46 TP / 26 FP / 19 FN to 44 TP / 20 FP / 21 FN. Dense total errors improved through false-event suppression, but recall regressed and two dense truths were lost. V2 therefore failed the frozen gate and stopped before reviewed-real replay. [V2 result](benchmark/receipts/anonymous-temporal-attention-v2-result-20261106.json).

- Replacing the whole exit decoder with an authoritative identity-free temporal-set model did not transfer. V1 selected epoch 9 after validation dense error improved, but untouched independent dev fell from 148 TP / 22 FP / 29 FN to 120 TP / 23 FP / 57 FN; dense crowd fell from 40 TP / 15 FP / 16 FN to 22 TP / 14 FP / 34 FN. The from-scratch temporal-set decoder is closed before reviewed-real replay. [Temporal-set result](benchmark/receipts/temporal-set-exit-decoder-v1-result-20261106.json).

- The P065-preserving history-set decoder is the first clean challenger to pass the frozen target gate. On untouched independent dev it improved overall from 148 TP / 30 FP / 35 FN to 151 TP / 28 FP / 32 FN, while dense crowd improved from 46 TP / 22 FP / 16 FN to 47 TP / 20 FP / 15 FN. Local multiplicity and multi-crossing each gained one TP without extra FP; duplicates rose only from 11 to the allowed 12 and wrong-direction stayed 5. The candidate is authorized for runtime integration, not reviewed-real replay yet. [Temporal-set V2 result](benchmark/receipts/temporal-set-exit-decoder-v2-result-20261106.json).

- Runtime integration preserved the selected V2 function exactly. The V57 checkpoint loads through the production runtime, matches the frozen synthetic branch at 0.0 max batch-logit error, and matches 144-step incremental inference within 1.20e-6 while keeping a bounded 32-step anonymous history. All 77 scene-crossing unit tests pass. The exact candidate, owner sources, selected-state hash and reviewed-real manifest are frozen before real scoring. [Runtime freeze](benchmark/receipts/temporal-set-exit-decoder-v2-runtime-freeze-20261106.json).

- V57's direct reviewed-real run began **before** its reviewed-real decision gate was durably committed, so it was already unsuitable as promotion evidence. A later evaluator audit found a second problem: adding endpoint metadata had caused replay scoring to use support-edge times instead of the settled Passage event time. Restoring settled-time scoring reproduces P065 exactly at 229 TP / 23 FP / 33 FN / 10 duplicates / 6 wrong-direction. Rescoring V57's already-saved emitted events, without rerunning the candidate, gives 229 / 24 / 33 / 12 / 5. V57 therefore has no real recall gain, adds one false event and two duplicates, and remains rejected and consumed. [Scoring invariance](benchmark/receipts/replay-scoring-invariance-20261106.json).

- The corrected synthetic scorer still reproduces the useful failure mechanism. On stronger label-independent merge/split churn, frozen V57 recovered one additional dense sequential exit but added two false events and two duplicates, while matched sequential no-crossing and turnback controls did not worsen. The current observer arm showed no TP gain and four extra duplicate false events. This isolates the remaining architectural question: can anonymous history expose a genuinely new crossing without letting persistent history re-arm another peak? [Churn reproduction](benchmark/receipts/history-duplicate-churn-reproduction-v1-result-20261106.json).

- Selective supervision alone did not make absolute history safe. A 20,544-parameter challenger froze the entire P065 decoder and trained only the anonymous history queries/projection, freeing supervision only around 58 observable synthetic P065-missed exits. On untouched independent dev it recovered 11 truths overall and seven dense truths, but FP rose 31 to 59 and duplicates 7 to 21; dense changed 93 TP / 28 FP / 33 FN to 100 / 48 / 26, and sequential exits changed 52 / 7 / 12 with 0 duplicates to 55 / 10 / 9 with 2 duplicates. It is rejected before reviewed real. The failure means the next change must alter how history is represented, not merely narrow which timesteps can train the same absolute-history adapter. [Selective-history result](benchmark/receipts/history-set-selective-preservation-v1-result-20261106.json).

- Fresh sparse-handoff confirmation reproduced the P065 exit weakness without negative leakage: at 600 ms, 7 of 32 positive worlds were below threshold; at 1200 ms, 22 of 32 were below threshold; matched negative controls produced zero exit events. Anonymous lifecycle evidence cleanly separates the mechanism: true handoff positives contain outside births, while the matched retreat negatives contain none. [Handoff reproduction](benchmark/receipts/subject-handoff-gap-reproduction-v1-result-20261106.json) [Handoff confirmation](benchmark/receipts/subject-handoff-gap-confirmation-v2-result-20261106.json).

- Direct lifecycle injection is closed. The linear lifecycle-edge adapter selected epoch 0 with no handoff TP gain. The stronger 3,168-parameter causal lifecycle-pair residual also selected epoch 0: frozen validation stayed exactly P065 at 179 TP / 28 FP / 40 FN on broad worlds and 7 TP / 0 FP / 9 FN on handoff-gap positives, including 5 TP on the 600 ms arm and 2 TP on the 1200 ms arm. All 48 positive training handoff worlds contained outside births and all 48 matched negative worlds contained none, so the signal exists; count-only post-logit injection is the wrong representation. Independent dev and reviewed real remained unopened. [Lifecycle-edge result](benchmark/receipts/lifecycle-edge-exit-adapter-v1-result-20261106.json) [Lifecycle-pair result](benchmark/receipts/lifecycle-pair-residual-v1-result-20261106.json).

- Moving the full anonymous endpoint descriptor upstream also failed. The 22,272-parameter lifecycle scene-fusion challenger encoded all 24 birth/loss descriptor channels causally and fused them with P065's current 96D exit scene frame before the frozen P065 temporal decoder. On fresh frozen validation it again selected epoch 0: broad stayed exactly 179 TP / 19 FP / 45 FN with 7 duplicates / 5 wrong-direction, and handoff positives stayed 9 TP / 0 FP / 7 FN, including 7/8 TP at 600 ms and 2/8 TP at 1200 ms. Training contained 17 free observable handoff misses, every one of 48 positive handoff worlds had outside births, and all 48 matched negatives had none. Independent dev and reviewed real remained unopened. This closes both post-logit lifecycle injection and generic scene-conditioned lifecycle fusion. [Lifecycle scene-fusion result](benchmark/receipts/lifecycle-scene-fusion-v1-result-20261106.json).

- The causal timing audit found a training-contract mismatch, not an absent discriminator. On the already-frozen 64 positive confirmation arms, the audit reproduced P065's exact 7 misses at 600 ms and 22 misses at 1200 ms. The failed lifecycle challengers freed supervision only from truth+475 to truth+925 ms, yet the packed outside birth arrived after +925 ms in 20/29 P065 misses: 6/7 at 600 ms and 14/22 at 1200 ms. Across both arms, late-birth worlds missed 20/30 (66.7%) versus 9/34 (26.5%) when the birth arrived in time. The existing anonymous causal-support target naturally moves as late as about +1.5 s while remaining inside the 3 s support horizon. [Handoff lifecycle timing](benchmark/receipts/handoff-lifecycle-timing-v1-result-20261106.json).

- The one-shot handoff-transition residual proved the late lifecycle signal can move runtime decisions, but its current descriptor is not selective enough. The frozen selector chose epoch 3: broad improved 179 TP / 23 FP / 45 FN to 180 / 23 / 44 with duplicates and wrong-direction unchanged, but handoff stayed 9 TP / 0 FP / 7 FN, so the validation gate failed and independent dev remained unopened. Later unselected states exposed the useful tradeoff rather than a dead path: epoch 9 reached 13 handoff TP and 185 broad TP, but broad FP rose 23 to 24 and duplicates 9 to 10; epoch 10 then rose to 31 FP and 14 duplicates. The transition token currently keeps confidence, association quality, normalized horizontal velocity, height velocity and age, but discards the anonymous endpoint position, size and observed-span already present in the causal endpoint snapshots. The next challenger should keep one-shot consumption and causal-support timing while restoring that geometry so it can distinguish true boundary handoffs from broad birth/loss churn. [Transition result](benchmark/receipts/handoff-transition-residual-v1-result-20261106.json).

The geometry-aware one-shot V2 is rejected before a trained epoch completed. Its validation population was generated and epoch-0 P065 scoring completed, but a bounded invariant probe exposed a contract violation in the frozen implementation: all pending inside-loss capacity shared one age, so each newer loss rejuvenated older unmatched capacity. Repeated renewal kept evidence as old as 8.7 s eligible despite the declared 3 s horizon. This exact candidate is unsafe to promote regardless of later metric potential; train/validation/model seeds are consumed, independent dev and reviewed real stayed unopened, and P065 remains production. [Geometry V2 result](benchmark/receipts/handoff-transition-geometry-v2-result-20261106.json).

- The age-refresh violation is stronger than a narrow holdout concern: losses at 0, 2.8, 5.6 and 8.4 s followed by a birth at 8.7 s matched all 0.5 normalized capacity even though only the newest 0.125 remained inside the 3 s horizon. The next challenger must keep pending anonymous batches age-separated and consume them once; do not add another feature-only residual around the rejuvenating pool. [Age-refresh probe](benchmark/receipts/handoff-transition-age-refresh-v1-result-20261106.json).

The age-separated FIFO fixed the stale-renewal invariant and proved that the handoff signal is learnable, but the first fresh run is rejected before independent dev. Epoch 4 was the best safe observed state: broad improved 184 TP / 22 FP / 42 FN to 185 / 22 / 41 with duplicates and wrong-direction unchanged, but handoff stayed 8 TP / 0 FP and therefore missed the +2 validation gate. Epochs 5 and 6 moved handoff to 10 and 11 TP respectively while broad FP rose to 24 then 26 and duplicates to 10 then 11. Epoch 7 then recovered all 16 handoff truths, with the weaker arm reaching 8 TP, but broad FP rose to 31 and duplicates to 15. The run was intentionally stopped after epoch 7 because safety was degrading monotonically while the selector remained epoch 4; independent dev and reviewed real stayed unopened. [FIFO result](benchmark/receipts/handoff-transition-age-fifo-v1-result-20261106.json).

**Active iteration:** keep the age-separated FIFO, frozen P065, 384 trainable parameters, decoder, thresholds and positive handoff supervision unchanged. Change only the negative training distribution: add a dedicated fresh-seed exit-direction decoy shard where one inside person retires while an unrelated outside person appears within the eligible handoff window. Give these no-truth worlds explicit negative event supervision plus no-increase preservation. The goal is to keep the epoch-5/6 recall signal while removing the exact unrelated loss+birth shortcut that broad preservation alone did not suppress.

- A training-contract audit exposed the likely selectivity gap if FIFO learns recall but adds false events. The 7301 broad train split contains only two exit-direction `edge_linger_pair_negative` worlds and two reverse-direction counterparts, while `archive_failure` and `reverse_edge_negative` are outside the selective trainer's target families. They receive full P065-preservation KL but zero explicit event supervision; at the fixed 0.25 preservation weight this is a weaker negative signal than target-family controls, which receive negative focal supervision plus no-increase preservation. If FIFO fails only on FP/duplicates, the next fresh-seed challenger should keep the same FIFO and model size but add a dedicated decoy-handoff shard with explicit negative supervision rather than add capacity or more geometry. [Decoy supervision audit](benchmark/receipts/handoff-decoy-supervision-audit-v1-result-20261106.json).

- A deterministic representation probe also confirms the next upstream issue if decoy supervision is still not selective enough. Two different same-tick anonymous inside-loss sets, `cx={0.2,0.8}` and `cx={0.4,0.6}`, produce bit-identical current lifecycle tensors because count and every descriptor mean are equal. Their mean absolute x-dispersion differs 0.30 versus 0.10. This proves the current within-tick mean pool can erase multiplicity geometry before the age-separated FIFO sees it. Do not change the active 7401-family protocol for this finding; if that challenger fails, prefer a fresh-seed anonymous dispersion representation over more residual capacity or another supervision retune. [Same-tick pooling alias probe](benchmark/receipts/handoff-same-tick-pooling-alias-v1-result-20261107.json).

- The aliasing mechanism is frequent on the exact FIFO source channel, not a corner case. A diagnostic read of the already-consumed 7201 broad split found same-role/same-kind multiplicity in 100/262 worlds. Multi-edge inside-loss buckets appeared in 93 worlds, including 76/80 dense-crowd worlds; 2,331 inside-loss buckets had multiple endpoints and every one had nonzero x-dispersion, with as many as 10 endpoints collapsed to one mean descriptor. This historical split is diagnostic evidence only and is not used to select or retune the active 7401-family candidate. [Same-tick pooling prevalence](benchmark/receipts/handoff-same-tick-pooling-prevalence-v1-result-20261107.json).

- The active decoy family does not cover that multiplicity directly. A debug-only 16-world observed-lifecycle probe of the frozen `edge_linger_pair_negative` builder produced zero same-role/same-kind multi-edge buckets after detector/tracker simulation. The 7401-family run therefore remains a valid test of simple loss-to-birth negative supervision, but if it still loses selectivity, increasing pair-decoy volume is the wrong next move; use fresh seeds and preserve anonymous within-tick spread instead. [Decoy multiplicity coverage](benchmark/receipts/handoff-decoy-multiplicity-coverage-v1-result-20261107.json).

- A smaller zero-parameter representation change now precedes full dispersion if 7401 still fails. The FIFO already knows each same-tick source batch count, but partial consumption throws that origin count away: a clean one-person loss and one member consumed from a four-loss batch can produce identical current transition tokens. Retaining the original anonymous batch count and multiplying the residual by `min(1, matched_count / source_batch_count)` leaves all 16 debug sparse-handoff positive transitions and all 17 pair-decoy transitions at gate 1.0, while attenuating 49/384 transitions on the consumed 7201 broad split; 48/49 are dense-crowd. It adds zero trainable parameters and no identity state. On the historical broad probe, 43/49 attenuated transitions fall in negative exit-label windows and 6/49 in positive dense-exit windows. P065 misses 48/241 exit truths there, and only 2/48 missed truths have an attenuated transition in the following 3 s, so observed recall exposure is small but nonzero and fresh recall gates remain mandatory. If 7401 fails on FP/duplicates, test this gate first with fresh seeds; move to richer within-tick dispersion only if that remains insufficient. [FIFO ambiguity gate probe](benchmark/receipts/handoff-fifo-ambiguity-gate-v1-result-20261107.json).

- Runtime step parity is a separate promotion requirement for this residual family. The frozen experiment helper overrides sequence `forward()` only; inherited `SceneCrossingDirectionalModel.forward_step()` ignores lifecycle input, so loading these weights directly into the current live model would execute plain P065. A bounded prototype that wraps P065 step state with the same FIFO state reproduced active, nonzero-residual sequence logits within 1.43e-6 max absolute error, below the repository's existing 1e-5 directional parity tolerance. The other runtime delta is also bounded: a live-style 40D lifecycle geometry pack matched the experiment pack exactly across 4,228 debug frames, and P065 stayed bit-exact when given arbitrary 40D lifecycle input because it ignores that channel. The shared blocker is now integrated behind an opt-in V58 checkpoint contract: V58 batch output matches the frozen experiment model at 0.0 max error, active streaming remains within 1.43e-6, all 85 scene-crossing owner tests pass, and 27 replay/training regressions pass. The default V46/P065 path remains 24D and unchanged. This is infrastructure only; no V58 checkpoint is deployed and reviewed real remains unopened pending the frozen 7401/7402 synthetic decision. [FIFO step parity probe](benchmark/receipts/handoff-fifo-step-parity-probe-v1-result-20261107.json) [Lifecycle geometry runtime parity](benchmark/receipts/handoff-lifecycle-geometry-runtime-parity-v1-result-20261107.json) [V58 runtime integration](benchmark/receipts/handoff-fifo-runtime-v58-integration-20261107.json).

- The frozen 7401 selector is promotion-safe but not gate-complete. This was identified before any trained epoch metric was observed: absolute broad FP/duplicate/wrong-direction counts are compared before recall, so an epoch that improves FP but gains no handoff truth can outrank an epoch that holds baseline safety and satisfies the recall gate. A passing selected state is still valid; a rejection may be conservative. Future fresh challengers should rank safety **excess over the frozen budget** first, then required recall among all zero-regression states, instead of rewarding optional safety improvements ahead of the target gain. Do not alter the active 7401 run or use consumed 7402 metrics to tune that rule. [Selection/gate consistency audit](benchmark/receipts/handoff-selection-gate-consistency-audit-v1-result-20261107.json).

- The frozen 7401 decoy-supervised run was intentionally stopped after epoch 5 and rejected before independent dev. Epochs 0-4 stayed exactly P065 at settled-event level. Epoch 5 was the first movement: broad TP improved by five, but broad FP rose 26->30, duplicates 8->11 and wrong-direction 5->6 while handoff TP stayed 10 and both dedicated decoy safety counts stayed zero. The pair-decoy supervision therefore solved the simple negative without fixing the dense residual ambiguity, and the first moving state was less selective than the earlier FIFO trajectory. Do not add more decoy capacity or retune this consumed split. The next fresh challenger is the zero-parameter partial-consumption ambiguity gate with baseline-budget-consistent selection. [7401 early stop](benchmark/receipts/handoff-transition-decoy-fifo-v1-early-stop-20261107.json).

- The ambiguity-gated FIFO protocol is frozen before train/validation generation. It keeps the 7401 FIFO, 20D token, 3 s horizon, pair-decoy supervision, decoder, thresholds and 384 trainable parameters unchanged. Each FIFO age slot additionally retains its original anonymous source-batch count, and only the learned exit residual is scaled by `min(1, matched_count/source_batch_count)`. Direct smoke keeps clean one-person, full-batch and debug handoff/decoy transitions at gate 1.0 while one-of-four partial consumption is 0.25. Epoch selection ranks safety-budget excess before required handoff/arm recall, preventing optional safety improvements from hiding a gate-feasible recall state. The 7501 family was retired after a duplicate process entered generation. The 7601 split then exposed and fixed a simulator contract bug: camera randomization erased the required same-ID reacquisition in a tracker-churn world. A 120-world mechanism probe had zero observation-contract failures after the family-local camera fix, so retry-seed resampling was removed; 7601 and the probed 7701 family are retired. The first 7801 launch then failed before any build-progress row because its isolated Jetson directory had lost the qualified `jupedsim` research overlay. Production restored cleanly and no model training or scoring occurred, but 7801 is conservatively retired. Future launch scripts must verify `jupedsim` and the frozen helper before stopping production. The unchanged model protocol is rebound to verified-unused seeds 2026128101/8102/8103/8104. [Ambiguity-gate freeze](benchmark/receipts/handoff-transition-ambiguity-gate-v1-freeze-20261107.json) [7501 retirement](benchmark/receipts/handoff-transition-ambiguity-gate-seed-retirement-20261107.json) [7601 build failure](benchmark/receipts/handoff-transition-ambiguity-gate-7601-build-failure-20261107.json) [7801 environment failure](benchmark/receipts/handoff-transition-ambiguity-gate-7801-env-failure-20261107.json).

- The fresh 8101 ambiguity-gated run was intentionally stopped after epoch 5 and rejected before independent dev. Epochs 0-3 were settled-event identical to P065. Epoch 4 was safe and gained one broad TP but no handoff truth. Epoch 5 was the first handoff movement: +1 handoff TP with at least +1 in each dedicated gap arm, but broad FP rose by five, duplicates by two, dense-crowd errors by three and local-multiplicity errors by one. The pair-decoy shard stayed clean. The deterministic partial-consumption gate therefore attenuates some dense ambiguity but does not make the mean-pooled lifecycle token selective enough. The 8103 independent-dev split and reviewed real remained unopened; production restored after the stop. The next representation step is anonymous within-tick dispersion, not more decoys or more residual capacity. [8101 early stop](benchmark/receipts/handoff-transition-ambiguity-gate-8101-early-stop-20261107.json).

- A consumed-synthetic diagnostic now identifies the smallest useful dispersion signal instead of guessing. On the historical 7201 broad split, one scalar averaging per-bucket mean absolute deviation for normalized horizontal velocity, vertical size change, horizontal position, height and observed span separates multi-loss positive exit contexts from negatives with AUC 0.7062, better than horizontal position alone (0.5824), motion-only mean MAD (0.6947) or five-component max MAD (0.6697). Positive contexts have higher spread on average, so dispersion is learned evidence rather than a hard suppression gate. [Within-tick dispersion diagnostic](benchmark/receipts/handoff-within-tick-dispersion-diagnostic-v1-result-20261107.json).

- The fresh 8201 dispersion FIFO is frozen before any train/validation generation. It keeps the 8101 3 s age-separated FIFO, partial-consumption attenuation, supervision, decoder, thresholds, hidden width and safety-budget-first selector. The only learned-input change is one anonymous source-loss batch-dispersion scalar; the transition token grows 20D -> 21D and trainable parameters 384 -> 400. The freeze reproduces the known mean-pooling collision at zero old-feature delta while separating the two batches by 0.04, is permutation-invariant, keeps epoch 0 exactly P065, preserves one-of-four attenuation at 0.25, and keeps clean sparse-handoff/decoy paths at gate 1 with zero dispersion. Fresh seeds are 2026128201/8202/8203/8204; independent dev stays unopened unless validation reaches +2 handoff TP, +1 in each arm and zero safety/family regressions. [Dispersion FIFO freeze](benchmark/receipts/handoff-transition-dispersion-fifo-v1-freeze-20261107.json).

- The fresh 8201 dispersion FIFO is rejected before independent dev. Epochs 0-4 stayed settled-event identical to P065. Epoch 5 was the first movement: broad TP improved by three, but handoff TP did not move, broad FP rose 26->27, duplicates 9->10 and dense-crowd error increased by one; the dedicated decoy shard remained clean. The one-scalar dispersion summary therefore adds information but does not make the FIFO selective enough at the first decision boundary. Train/validation/model seeds are consumed; 8203 independent dev and reviewed real remain unopened. Do not retune dispersion components, thresholds, horizon, decoy volume or capacity on consumed validation. [8201 early stop](benchmark/receipts/handoff-transition-dispersion-fifo-8201-early-stop-20261107.json).

- The frozen 8301 full-batch gate was launched but retired during train-broad generation after 64/262 worlds, before validation generation or any model training. A deterministic counterexample also showed that its aggregate `matched_count/source_batch_count == 1` test was not logically equivalent to fully consuming every touched original FIFO batch. Production was restored, the whole 8301 seed family is retired, and no partially generated 8301 data may be reused for selection. [8301 retirement](benchmark/receipts/handoff-transition-full-batch-fifo-8301-superseded-20261107.json).

- A bounded historical diagnostic identified FIFO ordering itself as a larger remaining information loss. On the consumed 7201 broad train split, newest-first anonymous consumption changes 336/384 transition tokens. Across five repeated world-group foldings, event-window AUC rises from 0.80443 to 0.82407 and the stricter observable-exit-within-3-s AUC rises from 0.56867 to 0.60577, with lower split variance. This adds no parameters, identity or cross-camera correspondence; it changes only which age-separated anonymous source capacity a birth consumes. [Newest-first diagnostic](benchmark/receipts/handoff-newest-first-fifo-diagnostic-v1-result-20261107.json).

- The frozen 8401 newest-first candidate failed during the first train-world build when a dataset worker could not resolve the relative default `pipeline/tracking/tracktrack.yaml` path, even though the main-process freeze preflight had already read and hashed that file. No build-progress row, new dataset cache, validation generation or model training occurred. Production restored automatically. The full 8401 seed family is retired conservatively; the model idea itself remains untested. The shared trainer now resolves its default tracker config from the repository root so worker cwd cannot change the input. [8401 staging failure](benchmark/receipts/handoff-transition-newest-fifo-8401-staging-failure-20261107.json).

- The fresh 8501 newest-first run was intentionally stopped after epoch 4 and rejected before independent dev. Epochs 0-2 were settled-event identical to P065. Epoch 3 recovered +1 handoff TP and cleared each timing-arm minimum, but immediately added one broad FP and one dense-crowd family error; epoch 4 kept the same +1 handoff gain and safety debt while broad TP gain rose to +2. The safety-first selector therefore still preferred exact P065 epoch 0. Independent dev and reviewed real remained unopened; production was restored after the stop. [8501 early stop](benchmark/receipts/handoff-transition-newest-fifo-8501-early-stop-20261107.json).

- The broad-only 1.5 s recency fallback is closed before a fresh run. Although it removed only negative transitions on consumed broad data, a separate technical clean handoff-gap probe found 7/16 valid newest-first transitions at 1.55-1.90 s source age. A 1.5 s pending horizon would therefore delete target evidence. Do not shorten retention from that diagnostic. [Recency closure](benchmark/receipts/handoff-newest-first-recency-1500-closure-20261107.json).

- **Active fresh iteration:** keep the 8501 newest-first 3 s state, one-shot consumption, dispersion token, fractional ambiguity gate, supervision, decoder, thresholds and safety-first selector. Append six deterministic anonymous source-loss to destination-birth absolute mismatch channels (cx, cy, height, normalized horizontal velocity, vertical size velocity and observed span), growing the transition token from 21D to 27D and trainable parameters from 400 to 496. On consumed historical broad data, the same group-held-out readout rises from 0.60078 AUC on the raw token to 0.64382 with the pair relations, with improvement on all five fold salts. Fresh seeds are 2026128801/8802/8803/8804; independent dev remains unopened unless validation reaches +2 handoff TP, +1 per timing arm and zero protected regressions. The delayed long-gap decoy and 2 s recency ideas remain unlaunched reserves; do not combine them with this test. [Pair-relation diagnostic](benchmark/receipts/handoff-newest-first-pair-relation-diagnostic-v1-result-20261107.json).


- The next move is now failure-mode gated **before any 8801 training metric is observed**. If 8801 shows at least +1 handoff TP and simultaneous safety debt, the only eligible fallback is fresh 8901 guaranteed-negative transition supervision: keep the exact 8801 runtime/model and add exit-negative focal supervision only at active transition ticks more than 3 s from every physical exit truth. Historical implementation replay adds 100 such ticks, 87 in dense crowd, with zero positive-label conflicts and only a 0.42% increase in exit supervision mask mass. If 8801 is recall-flat or safety-clean but below the recall gate, 8901 is ineligible; reserve fresh 9001/9002/9003/9004 for the compact 24D pair token using only |?cx|, |?height| and |?vh|. That trio reaches 0.64905 group-held-out AUC on consumed historical data versus 0.64375 for all six relations, while reducing the residual from 496 to 448 trainable parameters. If 8801 passes, retire both fallbacks unused. [8901 launch gate](benchmark/receipts/handoff-transition-guaranteed-negative-supervision-launch-condition-20261107.json) [Compact relation ablation](benchmark/receipts/handoff-pair-relation-compact-ablation-v1-result-20261107.json) [9001 preregistration](benchmark/receipts/handoff-transition-compact-pair-relation-preregister-20261107.json).

- **8801 is rejected before independent dev and the preregistered 9001 path is selected.** Epochs 0-3 remained event-level identical to P065. Epoch 4 was the first movement, but it added one broad FP, one broad duplicate and one dense-crowd family error while gaining zero handoff TP, zero TP in either timing arm and zero broad TP. Safety-budget excess was max 1 / sum 3, so the frozen selector still preferred epoch 0. Because no observed moving epoch had handoff recall gain, supervision-only 8901 is ineligible. Production was restored and health passed after the stop; 8803 and reviewed real remain unopened. Freeze the already-preregistered compact 24D three-relation 9001 challenger next without changing its feature set, seeds, thresholds, horizon, supervision or gates. [8801 early stop](benchmark/receipts/handoff-transition-pair-relation-8801-early-stop-20261107.json).

- The first 9001 launch is a **staging failure, not model evidence**, and its whole seed family is retired conservatively. The frozen compact source/device preflight passed, but the first attempt failed before any build-progress row because the research tree was still being materialized and `pipeline/tracking/tracktrack.yaml` was absent. After the complete tree became available, the automatic same-seed retry reached 64/262 train-broad worlds before being intentionally stopped. No complete dataset cache, validation generation or model training occurred; 9003 and reviewed real remained unopened. Production was restored and health passed. Retry the exact same 24D/448-parameter intervention with preregistered 9101/9102/9103/9104 seeds; change no runtime state, feature set, supervision, horizon, thresholds, decoder, selector or gates. [9001 staging failure](benchmark/receipts/handoff-transition-compact-pair-relation-9001-staging-failure-20261107.json) [9101 retry preregistration](benchmark/receipts/handoff-transition-compact-pair-relation-r1-preregister-20261107.json).

- **9301 is rejected at the preregistered epoch-7 validation stop; P065 remains production.** The deterministic recovery reproduced epochs 1-5 with zero train/dev loss error, then evaluated epochs 6-7 with the unchanged frozen selector. Epoch 4 remained the best zero-safety state at only +1 handoff TP and no timing-arm gain. Epoch 6 reached +3 handoff TP, at least +1 in each timing arm and +3 broad TP, but safety excess rose to max 2 / sum 6; epoch 7 kept +3 handoff TP and +1 minimum timing-arm gain while safety excess worsened to max 4 / sum 10. This exactly meets the precommitted stop condition: no zero-safety state improved beyond +1 handoff TP, and every later learned epoch added protected safety debt. Independent dev and reviewed real stayed unopened. 9401 was not launched in this session. [9301 freeze](benchmark/receipts/handoff-transition-compact-guaranteed-negative-r1-v1-freeze-20261107.json) [recovery result](benchmark/receipts/handoff-transition-9301-recovery-stage1-result-20261107.json) [early-stop rejection](benchmark/receipts/handoff-transition-compact-guaranteed-negative-9301-early-stop-20261107.json) [closeout](benchmark/receipts/handoff-transition-9301-closeout-20261107.json).

- **9101 is intentionally stopped after epoch 5 and rejected before independent dev.** Epochs 0-3 stayed event-level identical to P065 while validation loss improved. Epoch 4 was the strongest safe state: +1 handoff TP, at least +1 in each timing arm and +1 broad TP with zero protected regressions, but it remained one handoff truth below the frozen +2 gate. Epoch 5 reached +2 handoff TP and +2 broad TP, but broad FP rose 25->26, duplicates 8->9 and dense-crowd error increased by one. The safety-first selector therefore retained epoch 4. This is exactly the precommitted recall-plus-safety-debt branch: retire 9101/9102/9104, leave 9103 and reviewed real unopened, and test fresh 9301 with the exact compact runtime plus only guaranteed-negative transition supervision. Production restored after the guarded stop. [9101 early stop](benchmark/receipts/handoff-transition-compact-pair-relation-9101-early-stop-20261107.json) [post-9101 decision tree](benchmark/receipts/handoff-transition-post-9101-decision-tree-20261107.json).

The recently rejected full-replacement world selector is closed: its synthetic replacement expert contained useful worlds, but the frozen zero-FP selector recovered only 1 of 9 helpful validation worlds and stopped before independent dev. Do not tune that consumed split or build another selector over the same pooled evidence. [Selector result](benchmark/receipts/burst-full-replacement-utility-selector-v1-result-20261105.json).

### Candidate promotion

A challenger reaches reviewed-real evaluation only after synthetic selection is complete and frozen. Use:

```powershell
.\dev.ps1 validate passage status
.\dev.ps1 validate passage bench --audit
.\dev.ps1 validate passage bench
.\dev.ps1 validate passage bench --scene-crossing-model PATH_TO_CANDIDATE
.\dev.ps1 validate passage train --help
.\dev.ps1 jetson passage-benchmark --help
```

`bench` uses the selected production model unless a candidate model is supplied. Compare baseline and challenger on one frozen manifest. An empty manifest is not a perfect score. Score only explicitly reviewed spans. Additional predictions matching an already matched event are duplicates; predictions in unlabeled spans are not invented false positives.

A candidate that wins the reviewed-real comparison still needs candidate-blind fresh-session confirmation before production promotion. Once accuracy is credible, verify the exact payload on the Jetson. The development allocation is **7 ms mean / 10 ms p95 per paired-camera Passage update**, with zero Passage drops, no sustained queue growth and at most 50 ms worker lag p95 under busy validation. Do not reject an accuracy improvement for an unmeasured performance assumption; measure it on the Jetson.

### Retained lessons

Keep these constraints because rediscovering them is expensive:

- P065 remains production until a frozen synthetic-selected challenger wins on reviewed real and survives fresh-session confirmation.
- Dense/close exits are the current priority. Many downstream residual, overflow, event-lane and selector variants gained recall but also added dense false events, duplicates or wrong-direction errors. Do not repeat that family without a materially different upstream representation or objective.
- Camera-local track continuity carries useful multiplicity information before anonymous pooling. Numeric tracker IDs are routing keys only; their values are never learned features and are never linked across cameras as identity.
- Real recordings are evaluation truth and failure evidence, never training/calibration data.
- Synthetic runtime selection must include production settlement when settlement affects the candidate; decoder peaks alone can overstate usable event quality.
- Preserve intended input exclusions during optimization. Zeroed weights can regrow when an expert is unfrozen.
- Keep decisions causal and state bounded. Reuse the installed perception stream; do not introduce persistent ReID or reviewer identity as a Passage input.
- If a real miss is caused by absent observations, tracker failure, capacity truncation or settlement support, fix that owner instead of forcing the neural model to explain information it never received.

## Recording review

### Camera geometry and selection

Both cameras are mounted at head height beside the doorway. Review navigation selects recorded boxes with `bbox.y2 >= 0.95 Ã— source_frame_height`, paired within two source seconds. This is a candidate filter, not a physical rule: the doorway can permit genuine crossings outside one view, and detector failures can also prevent contact. The selected suite therefore conditions coverage on paired contact; expand candidate-blind footage outside the filter to assess those misses. An outside passby plus seated people inside does not qualify if the inside boxes never reach the bottom.

Paired contact is necessary for this selection rule, not sufficient evidence of crossing. A nearby seated person's box can also reach the bottom while an unrelated person passes outside; keep that as a useful negative control.

Entry may be visible in both cameras simultaneously. Exit more often has a brief hidden interval. Neither simultaneous visibility nor disappearance is required to label a crossing. Back-to-back people and repeated crossings are separate events.

The metadata filter keeps context around qualifying episodes and checks neighboring contact metadata at file edges. Contact elsewhere in a file cannot qualify an unrelated window. Its resolved windows go directly to the encoder; preparation must not reintroduce unpaired file-edge windows. Refresh older neighboring indexes from available metadata before treating them as unknown. Filtering does not create negative truth or prove exhaustive recall. A physical recorder file is a storage boundary, not a semantic crossing boundary. Fetch neighboring footage or defer when an event is clipped.

### Review loop

For a review/labeling request, follow this loop. Inventory and completion come from the CLI, not this document.

1. Check `.\dev.ps1 jetson passage-review status` once. Use the requested day, otherwise the oldest pending day. `inspect` lists ready cached footage; use it first.
2. Keep `.\dev.ps1 jetson passage-review pull --date YYYY-MM-DD --count 6 --watch` running in a background terminal. It refills the buffer as saves retire packages, so reviewing does not wait for each download. It exits when the day is complete and the local buffer is empty; a full buffer waits for reviews.
3. Use the returned video, image pages, or both. Video shows motion; images help compare exact frames and close details. Resolve unclear crossings, then save ready sessions together using the example below.
4. Finish one day at a time, commit/push completed labels to `main`, and report coverage. Continue only within the requested scope; stop the background pull when finished.

One package owns each review's source frames, media and saved labels. Pull and inspect return the same instructions for video and images; they are views of one task. The video packet includes the image command, and image pages include the video path. Pull joins retained windows in one encode. `inspect --session ID --format image` returns chronological paired frames, 12 per page; add `--sheet` to write those same frames as one chronological contact sheet for fast scanning. Open frames in order and follow the returned next-page command. Switching views does not create another label set or require another download.

Ready review items expose per-camera source FPS, the minimum source FPS and whether that rate clears the 10 FPS aggregate floor. Prefer aggregate-rate sessions when expanding production accuracy evidence; lower-rate sessions remain diagnostic and should not crowd out native-rate review.

Review uses the recording timing reader and the manifest's index filename, with
`timing.jsonl` as the older-session default. Video and image review share crossing
rules. The separate native-video viewer diagnostic uses those rules too; its
video-only tool requirement does not restrict normal review.

Review timing comes from the recording's saved timestamps and frame bounds.
The device's current timezone or NTP state cannot validate old footage and does
not block its review. Source binding and timing checks still apply when saving.
An owner move can update review paths only after the session ID, camera filenames,
sizes and SHA-256 hashes match. Saved findings and review provenance stay intact.

Use `refine --session ID --start S --end E --inspection-fps 8` to replay an unclear section. S/E are player seconds in the chosen media; `--media` selects another clip/refinement. Video and image inspection accept density `1|4|8`, excerpts and normalized `--crop X Y WIDTH HEIGHT` zoom. Four source frames/sec is the default for a 1 FPS video consumer, not a measured accuracy optimum; slowdown cannot recover missing source frames. Run `passage-review --help` for command options.

### Labels and saving

**Left is outside; right is inside.** Label one entry/exit per physical traversal, including close people and repeated crossings. Metadata selects footage, not crossing truth or same-person matches. Inspect pixels; use CLI packets rather than package/clock sidecars, candidate predictions or custom parsing/extraction scripts. Report missing capabilities instead of modifying the harness during labeling.

The burned-in **F N** means original source frame N: label it with integer `start_frame`/`end_frame`. Session ID identifies the original paired recording. The counter survives trimming, slowdown, zoom and image extraction; player time and image indexes are not source frames. Equal bounds mark one frame; a wider interval expresses uncertainty. Save validates media/source binding and normalizes through recorded timing, with no clock lookup or arithmetic by the agent. Sampling can skip numbers; omitted gaps stay unlabeled. Fetch neighboring footage with `pull --session ID`, or defer a clipped crossing.

Optional `tracks` contains `{ref,start_frame,end_frame}` segments visibly belonging to the crossing's person, including matched ID switches. These ownership bounds can extend before/after the crossing. A tracker can switch people without disappearing: split ownership by frame, or repeat a reference for separate portions of one person. Bare IDs are rejected because they claim a whole lifetime. Leave uncertain identity portions unassigned; a clear crossing still earns a label. Notes/details hold useful observations; `count` handles inseparable groups.

Save inline from the current PowerShell process:

```powershell
$json = @'
{"sessions":[{"session_id":"SESSION_ID","media":"CLIP.mp4","decisions":[
  {"truth":"entry","start_frame":120,"end_frame":150,"tracks":[
    {"ref":"T1","start_frame":100,"end_frame":128},
    {"ref":"T4","start_frame":130,"end_frame":155},
    {"ref":"T7","start_frame":156,"end_frame":190}
  ]},
  {"truth":"entry","start_frame":160,"end_frame":180,"tracks":[
    {"ref":"T2","start_frame":152,"end_frame":165},
    {"ref":"T4","start_frame":166,"end_frame":195}
  ]}
]}]}
'@
.\dev.ps1 jetson passage-review save --decisions-json $json
```

This example has two people entering: the first switches T4 to T7; T4 later belongs to the second person. Substitute visually verified references/bounds. Add more sessions to the same batch. Decisions inherit session `media`; override it for another clip/refinement. Cached multi-clip packages need `reviewed_media` listing every watched original clip.

For wholly watched negative media, use `{"truth":"no_crossing","whole_clip":true}`; otherwise label only watched absence intervals. Defer unclear evidence with `{"action":"defer","reason":"insufficient_evidence","whole_clip":true}`, or explicit bounds for a smaller span. Whole-clip absence requires watching the whole retained video or every image page. Never label an omitted gap.

Across a native `powershell -File` boundary, raw JSON quotes can be stripped; use `--decisions FILE` or `--decisions -` with stdin instead. Save checks frame/media/track bounds locally before contacting Jetson; use it directly rather than maintaining a separate Python checker. It retains labels and anonymous observations, updates the ledger/canonical benchmark, then deletes disposable review pixels. Failed saves preserve footage. Do not update ledgers manually. Existing timestamp/normalized labels remain readable; incorrect identity links need visual correction.

### Evidence ownership

The Jetson recorder owns original footage retention. Review saves do not delete that archive. Retention reads canonical saved review state and protects its source footage, including deferred cases; empty drafts have only their active lease. See [recording](../pipeline.md#recording-and-telemetry) for acquisition and disk priorities. Local review videos are disposable; saved labels and source-bound non-pixel observations are durable locally and on the Jetson. The single committed `passage_current_real_benchmark.json` manifest selects active evaluation evidence. Do not keep parallel label inventories or duplicate benchmark videos.

Frozen observations also retain native detector rows and camera availability when
recorded, so tracker/perception failures can be replayed when pixels are unavailable. They
preserve every tracker input to Passage; recognition must not remove
those inputs. Identity candidates and enrollment vectors remain excluded.

Aggregate claims require candidate predictions hidden before truth, candidate-blind selection provenance and at least 10 FPS source footage. Lower-rate or uncertain-provenance cases remain useful diagnostics without aggregate metrics. Audit checks binding, not the visual correctness of a label. A reviewer's same-person grouping is truth evidence, never an extra runtime identity input.

Keep current weights and useful synthetic mechanisms. Remove rejected outputs after recording their lesson; Git history owns retired results. Temporary probes belong under the changed owner's `output/tmp` directory and should be cleaned when finished.

Generated Passage data stays with its owner. Training caches and synthetic source tapes live under `training/output`; benchmark reports, device results and retained legacy experiment evidence live under `benchmark/output`; canonical reviewed observations live under `review/data` and disposable review media under `review/output`. Historical receipts may name the old root-output paths because those strings are provenance, not active storage contracts.

## Pilot operation

```powershell
.\dev.ps1 jetson deploy
.\dev.ps1 jetson health
.\dev.ps1 jetson alignment
```

Normal deployment syncs and verifies the payload, prepares required engines, starts services and checks live health. It does not require a review campaign, research qualification cycle or separate promotion step. Passage runs through one bounded worker outside the camera path. Local `status` is not live attestation; health and alignment check the Jetson. Operations belong in [the Jetson runbook](../../jetson/jetson.md), shared inference and attendance in [engineering notes](../pipeline.md).

## Fixed real-video windows

`dev.ps1 jetson benchmark video` calls existing replay on the frozen recording
selection. It keeps inclusive indexes, per-camera timestamps and hashes.
Reports contain model observations, not crossing or identity truth. Use
Recording review above to add defensible labels. Existing source-bound labels
score complete crossing intervals after mapping saved-video time to capture
time. Unreviewed spans and clipped crossings stay unscored. Passage uses the
selected production runtime; synchronous window replay does not reproduce live
queue drops. Per-track identity decisions are saved for later confirmed-name
review, but are not correct-name evidence by themselves.

Passive face collection also runs through its shared live collector, with warmup
excluded and an isolated gallery per window. The [video benchmark](../../jetson/jetson.md#video-benchmark)
owns output and timing limits. These crops do not supply identity truth or enter
Passage training.

The fixed manifest is `jetson/benchmark/data/real-recordings-20261008.json`: five
windows, 710 pairs and about 56 seconds of 960x540 video recorded at 2 or 15 FPS.
It is not original 30 FPS evidence. Crossing truth covers three source sessions;
other windows and named identities remain unscored. Expand defensible truth and
field coverage when evaluating those cases; real footage remains evaluation-only.

