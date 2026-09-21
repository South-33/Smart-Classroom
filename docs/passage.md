# Passage

This is the active Passage model-development contract. Read this file first.
Historical experiments and qualification receipts are evidence, not instructions.

## Goal

Passage answers one physical question: **did a person cross the classroom doorway?**
Drive reviewed performance toward zero false negatives and zero false positives across
synthetic stress and real installed-camera recordings. Always report denominators and
failure cases instead of treating a finite test result as proof of universal perfection.

The core learned output should stay simple: crossing versus no crossing, with a usable
probability/confidence. Entry/exit can be derived from the camera side and causal boundary
semantics when that is cleaner than asking the classifier to relearn direction.

Small bounded delay (about 1â€“3 seconds) is acceptable. A complete crossing followed by an
immediate return is two events, one entry and one exit. The final system must run comfortably on the Jetson,
but do not optimize a weak model merely to make it tiny. Accuracy and failure coverage
come first, then measure and optimize the resulting design on Jetson.

## Input boundary

Use what the production person stack already produces:

- YOLO person bounding boxes and detector confidence.
- Existing full-frame pose keypoints, confidences, and missingness.
- Existing SFSORT/local-track observations.
- Camera role and real source timing.
- Both installed cameras. Time-aligned evidence from both cameras is allowed.

Do not add a new perception model, sensor, ReID system, tracker, crop model, or hidden
identity dependency to solve Passage. Names and face embeddings are not crossing inputs.
Synthetic truth/scenario IDs are labels and diagnostics only, never runtime inputs.
Detector/pose gaps and track fragmentation are observation failures to expose and
simulate, not permission to repair tracks with actor truth. Face identity can arrive
late or be absent without changing an anonymous crossing decision; identity attachment
belongs to the existing recognition/history owner. If neither camera observes enough
evidence, report that observation limit separately from classifier errors.

Everything in the active model-development surface is mutable: model architecture, model
size, sequence policy, synthetic distributions, curriculum, training recipe, confidence
handling, and evaluation harness. The word `frozen` applies only to historical artifacts
that must remain reproducible. Never interpret an old candidate, threshold, pilot policy,
or receipt as a constraint on the next model.
Keep memory and decision latency bounded. The current 10 Hz / five-second local history
is a baseline, not a minimum track duration or a requirement to infer only at track death.
Camera context must use only observations available by the declared decision time.
If a later frame helps, make the delay explicit and measure it in evaluation and runtime.

## The loop

This is the default work loop. Do not replace it with long qualification ceremony.
**The flow and synthetic-only training boundary stay fixed; the model and harness
can change to serve them.** Do not substitute another cleanup project, a new pilot
protocol, or real-data fitting for the next experiment.

1. **Generate synthetic worlds.** Produce large independent train/evaluation populations
   from one coherent articulated world so bbox and pose describe the same body. Randomize
   geometry, body proportions, height, timing, motion, crowd interactions, perception
   failures, and camera imperfections.
2. **Train only on synthetic data.** Training, fine-tuning, post-training, learned
   calibration, and threshold fitting use generated synthetic observations only. Never
   add recorded bbox/pose sequences or real labels to a training loss. Real footage guides
   simulator design and evaluates the model; reconstruct its mechanism, not its samples.
   Start from fresh weights or a checkpoint with verified synthetic-only provenance.
3. **Regress synthetically.** Evaluate on independent seeds/worlds and named stress
   families. Keep a complete failure ledger, not only aggregate accuracy.
4. **Break it on real recordings.** Replay reviewed installed-camera data through the
   production observation path. Look for misses, false crossings, duplicate decisions,
   ambiguous confidence, delayed births, fragmentation, occlusion, crowds, unusual pose,
   and camera-specific geometry.
5. **Reconstruct the failure.** Inspect the real bbox/pose/timing sequence and build the
   smallest synthetic family that reproduces the mechanism without copying pixels or
   leaking truth into runtime features.
6. **Expand that family.** Vary the reconstructed case across plausible height, speed,
   gait, trajectory, timing, crowding, occlusion, detector/pose corruption, and both camera
   views. A fix should solve a neighborhood, not one recording.
7. **Retrain and repeat.** Keep the change when the real failure disappears and independent
   synthetic/real regressions do not worsen. Then find the next failure.

Large synthetic volume is encouraged. Use deterministic seeds, caches, and parallel
generation so compute buys coverage instead of repeatedly rebuilding identical worlds.
Scale based on coverage and learning curves: new combinations and failure neighborhoods
are useful; extra copies of easy cases are not. Repair a harness bottleneck when it blocks
the next loop, verify the repair, and return to model work in the same task.
Keep a cumulative named synthetic regression suite. New failure families join it; they do
not replace older cases. Generate separate train/evaluation seeds for each family. A real
recording used to change the simulator becomes development evidence; retain separate
reviewed real sessions for checking generalization. A held-out seed alone does not prove
coverage of a new behavior or camera geometry.

Compare candidates on the same populations and report absolute TP/FP/FN, duplicates,
direction errors, observability, and latency, including per-family and endpoint failures.
`--require-no-family-regression` is a diagnostic comparison, not production acceptance:
matching a baseline with many false events is still poor performance. Investigate material
regressions without making an old checkpoint's exact counts an architectural constraint.
Use multiple independent seeds to distinguish a tradeoff from sampling/training noise.
Keep broad FPS, gaps, and pose stress in regression even when a focused reconstruction uses
a narrower range. Change a physically invalid simulator with evidence, then rebaseline all
candidates on the corrected population; never remove valid stress just to pass a comparison.

## Real data workflow

Real installed recordings are primarily adversarial development evidence. Use them to find
what the simulator/model does not understand.

Start with:

```powershell
.\dev.ps1 validate video inspect --help
.\dev.ps1 validate passage reconstruct --help
.\dev.ps1 validate passage replay-installed --help
.\dev.ps1 validate passage evaluate-installed --help
.\dev.ps1 validate passage benchmark-installed --help
```

Inspect bbox, pose, timing, track lifecycle, model probability, and emitted event together.
For each useful failure, save enough provenance to find the exact real sequence again and
record the synthetic parameters needed to reproduce its mechanism. Do not create another
date-named experiment script for every failure. Extend an existing active generator/family
or add one compact parameterized family under `training/`.

Do not spend hours exhaustively labeling ordinary video unless that labeling answers a
specific model question. Prefer bounded targeted review, then synthesize the surrounding
variation at scale.

Use one review command at two scales:

```powershell
.\dev.ps1 validate video inspect --session <recording> --output-dir output/passage/review
.\dev.ps1 validate video inspect --session <recording> --start 12 --end 17 --center 15 --frames 24 --output-dir output/passage/review-detail
```

The first pass budgets overview/focus images. Focused review probes at about 1 FPS, keeps
quiet context sparse, and spends 2-5 FPS only on changing intervals. The image budget is a
ceiling, not a quota. Common exposure changes and duplicate decoded frames do not justify
extra images. Use `--fps 5 --frames 32` (or 7/10 FPS when needed) to override the automatic
sampling for a specific ambiguity. No sampling rate proves that an unseen event is absent.
Read the returned image paths, `index.json` frame references, and discovery `evidence.json`
with exact sampled bbox/pose/timing rows. Media seconds are not camera capture timestamps;
check source skew and the documented alignment of older independently recorded videos.
Do not turn missing detector metadata or a quiet sparse image into a negative label.

Each packet includes `review.json`. Add visually reviewed findings using its template;
leave ambiguity unreviewed and record which intervals were actually inspected. Rebuilding
the packet preserves annotations and rejects changed source bindings. Blind mode keeps
candidate metadata closed when that is needed for an independent evaluation claim.

Use `--camera inside`, `--camera outside`, or `--camera both`. For several ranges in one
request, save a small JSON list and pass `--segments <file>` to the same `inspect` command:

```json
[
  {"frame_range": [1, 15], "camera": "inside", "fps": 2},
  {"seconds": [12, 18], "camera": "both"},
  {"seconds": [18, 21], "camera": "outside", "fps": 5, "max_frames": 20}
]
```

Frame ranges are 1-based and inclusive; both-camera ranges use the inside video as their
frame reference. Image/index source frame IDs remain 0-based for decoder lookup. Omitted
camera and budget inherit command defaults; omitted FPS uses sparse adaptive sampling.
Each range produces its own labeled pages in the same packet and shares one review file.

```powershell
.\dev.ps1 validate passage reconstruct --review output/passage/review-detail/review.json --finding <case-id> --scenario exit --output output/passage/families/<case-id>.json
.\dev.ps1 validate passage evaluate-synthetic --model output/passage/model.pt --scale 0 --family-spec output/passage/families/<case-id>.json --family-count 100 --report output/passage/reconstruction-check.json
.\dev.ps1 validate passage curriculum --split regression --scale 0.001 --family-spec output/passage/families --family-count 100 --output output/passage/curriculum.json
.\dev.ps1 validate passage train --family-spec output/passage/families --family-count 100 --report output/passage/run.json --model output/passage/model.pt
```

Choose `--scenario` from the observed mechanism, not from the example above. Edit the
spec's `synthetic_family.generator`: each actor has a supported scenario, doorway `x`,
`height_m`, `start_ms`, mean `speed_m_s`, and `motion_style`. Numbers accept `[min, max]`
ranges; motion styles accept a choice list. Add actors for crowding. `fps` varies base
cadence; `cadence`, `pose`, `detector`, and `detector_artifacts` accept their existing
profile fields, including numeric ranges. Gaps model irregular cadence within a world.
Unsupported fields fail rather than silently doing nothing. Truth is recomputed from the
generated world. Real evidence stays provenance only. Use `evaluate-synthetic --scale 0`
to prove the current checkpoint fails on the reconstructed family before training on it.
Repeat `--family-spec` to retain all useful families, or point it at the family folder;
folder loading reports and skips `synthetic_family.status: rejected`. Explicitly naming
a rejected family fails, including when a dataset cache exists. Revisit its mechanism
before changing that status. Other statuses are work notes, not proof of fidelity.
Training and evaluation generate separate populations automatically. The trainer
automatically reuses datasets under `output/passage/datasets/` when source, generation
settings and split bindings match. Base curriculum observations and reconstructed-family
deltas are cached separately, so adding a new failure family does not normally regenerate
unchanged base worlds. Changing only model training does not force regeneration. Explicit
cache paths remain available; incompatible caches are rejected, never silently reused.
To preserve a regression population when family files change, reuse its embedded recipe:

```powershell
.\dev.ps1 validate passage evaluate-synthetic --model <candidate.pt> --baseline-model <baseline.pt> --dataset-from-report <previous-synthetic-report.json> --report output/passage/comparison.json
```

Add `--base-seed <new-seed>` for independent worlds from that recipe. The receipt records
whether cached observations actually match; changed generator code may rebuild them.
New reports embed exact curriculum counts. Older reports use current default counts and
say so. This command restores synthetic settings, never recorded observations or labels.
For a multi-session real regression, use `benchmark-installed --manifest <file>` rather
than inventing a new evaluation script. Keep reviewed development sessions separate from
untouched real checks, and keep legacy time-alignment diagnostics separate from valid
capture-time event metrics.

## Synthetic harness

Active code lives in `pipeline/src/smartcampus/passage/training/`:

| File | Responsibility |
| --- | --- |
| `worlds.py` | Small active API over physical/crowded world primitives. |
| `curriculum.py` | World-family composition and independent train/eval populations. |
| `failure_reconstruction.py` | Reviewed finding to runnable synthetic family and parameter variation. |
| `motion.py` | Coherent articulated body, pose, facing, gait and stress styles. |
| `synthetic.py` | Detector/pose observation generation, corruption and runtime-shaped replay. |
| `timing.py` | Active camera timing/phase API. |
| `runtime_tape.py` | Runtime-observation/lifecycle representation. |
| `train.py` | Training, prediction, event scoring and failure reporting. |
| `installed_replay.py` | Real production-stack observation extraction. |
| `installed_evaluation.py` | Model probabilities and scoring on reviewed real lifecycle windows. |

The current harness already supports one articulated body for bbox+pose, production SFSORT,
production pose matching, body-height/proportion variation, crowds, simultaneous traffic,
entry/exit, pass-by, retreat, linger, out-and-back, near-jamb/edge cases, slow movement,
sideways/backward/turning motion, wave/T-pose/crouch/jump/skip/pause/run stresses, detector
drop/duplicate/merge stress, pose dropout/corruption, and camera cadence/skew variation.
Reconstructed families expose continuous mean travel speed. Running is a procedural
stride/flight stress, not imported motion capture or validated human biomechanics.

Current high-value gaps, in order:

1. **Simulation fidelity needs real failure comparisons.** Current path templates and
   effective camera projections cannot claim to simulate every real behavior. Check the
   reconstructed bbox/pose/timing against the reviewed mechanism before generating volume.
   The agent still chooses parameters; reconstruction is not automatic 3D recovery.
2. **Both-camera learning remains unproven.** The local GRU and routed specialist classify
   camera-local windows. The context prototype adds anonymous per-camera summaries, with
   pose presence/confidence but no peer keypoint geometry. It adds no waiting beyond the
   lifecycle decision. Its failures do not rule out useful bounded joint bbox+pose evidence.
   Rerun old context experiments after the decision-time sampling fix; old tapes could use
   a peer frame up to 75 ms beyond the decision. Initial weights must prove synthetic origin.
3. **Confidence needs measured improvement.** Synthetic and reviewed-real evaluation
   report Brier score, ECE and reliability buckets for labeled windows. Use those results
   to find overconfident failures; these diagnostics do not calibrate the model by themselves.
4. `worlds.py` and `timing.py` still delegate to historical implementations for compatibility.
   When modifying one of those primitives, migrate that implementation into `training/`
   rather than adding new active code under `passage_research/`.

Check the live capability/gap handoff with:

```powershell
.\dev.ps1 validate passage status
```

## Model development

The existing small GRU is a baseline, not a sacred architecture. Scale or replace the
Passage sequence model when evidence warrants it, while keeping the input boundary above.
Avoid adding hand-written production crossing rules to patch model misses. Use failure
families and training data first.
Prefer a shared Passage model. A routed specialist is an experiment to understand a failure,
not a permanent obligation to preserve the old model everywhere else. Additional components
must earn their cost on the cumulative suite and Jetson. Do not accumulate one per case.
Compare pose/geometry/timing together in the same sequence; overlapping marginal ranges
alone do not establish fidelity. Corruption should follow plausible visibility/observation
conditions across positive and negative scenarios, not become a family-specific label cue.

Useful commands:

```powershell
.\dev.ps1 validate passage status
.\dev.ps1 validate passage reconstruct --help
.\dev.ps1 validate passage curriculum --help
.\dev.ps1 validate passage train --help
.\dev.ps1 validate passage evaluate-synthetic --help
.\dev.ps1 validate passage evidence --help
.\dev.ps1 test pipeline/src/smartcampus/passage/tests -q
```

Keep generated datasets, models, reports, failure manifests, and plots under ignored
`output/passage/`. A useful run records source revision/diff, seed, dataset/curriculum
configuration, model configuration, training configuration, model SHA, and complete
synthetic/real metrics plus failure rows.

Do not sweep dozens of architectures or thresholds without diagnosis. It is fine to run
large experiments, but every expensive experiment should answer a concrete question from a
failure or coverage gap.

## Current evidence and next experiment

The loop is usable; no synthetic-only candidate is production-qualified. Local artifacts
under `output/passage/iteration/` are ignored and may not exist in a fresh clone. Check the
receipts rather than trusting a handoff. `output/passage/development_suite.json` runs five
reviewed development sessions; they are not untouched evidence of generalization.

The low-FP reference is `shared_cumulative_film_edge025_approach0125_seed20261104.pt`.
New close-camera domain coverage uses the existing physical exit and inside-retreat paths,
with the same camera and image-bounded pose-quality distributions for both labels. It is
an exploratory domain experiment, **not** a successful joint reconstruction or measured
camera calibration. The rejected `session4-outside-wide-passby` spec remains rejected.

Three new models were trained on 1,696 synthetic worlds for 18 epochs. With the old 32-unit
GRU, the saved broad regression's false events rose from 29 to 75, so that candidate is
rejected. A controlled 64-unit shared GRU has 28,418 parameters, unchanged runtime inputs,
and no specialist/rescue component. Two training seeds use the same generated samples:

| Model | Fresh broad synthetic TP / FP / FN | Reviewed real endpoint TP / FP / FN |
| --- | --- | --- |
| Low-FP reference | 344 / 17 / 13 | 4 / 1 / 6 |
| GRU64, seed 20261104 | 352 / 33 / 5 | 9 / 3 / 1 |
| GRU64, seed 20261105 | 349 / 25 / 8 | 4 / 3 / 6 |

The shared synthetic population has 526 worlds / 357 crossings (seed 20270109); the real
suite has 89 labeled endpoints, including 10 positives. On a separate 200-world close-camera
population with 100 crossings (seed 20270110), the reference scores 20/13/80 and the two
GRU64 seeds score 100/9/0 and 100/7/0. Both keep all 70 Sep-17 negative endpoints clean.
The first seed recovers both Sep-17 exit endpoints; the second still misses the outside
start. Better synthetic selection did not predict better real transfer. **Do not select
the lucky real seed or call the wider model a stable improvement.**

Receipts/checkpoints use `shared_nearfield_domain_h64_seed20261104` and
`shared_nearfield_domain_h64_seed20261105`. The first seed's external reports use
`shared_nearfield_domain_h64_{broad_fresh,target_fresh,real}.json`; the second uses
`shared_nearfield_domain_h64_seed20261105_{broad,target,real}.json`. Exact recipes are
embedded in the training/evaluation reports; editable copies are in `nearfield_domain_specs/`.

The first negative control had 222 inside/end negatives but only two outside/start
negatives, versus 54 outside/start positives in the new positive family. Adding existing
`hall_passby` and `hall_retreat` primitives in the same camera/pose domain supplies another
252 outside/start and 319 outside/end negative training windows. These are generic physical
controls, not reinstatement of the rejected outside-wide-passby reconstruction. Sampled
paths remain strictly outside the partition; no recorded observations enter fitting.

The resulting 2,016-world GRU64 runs give 353/20/4 and 350/27/7 on the same 526-world broad
population. Both reduce false events on 200 independent hallway-control worlds to two
(from 11 for the first previous seed). Both retain 100/100 close-camera crossings, with
four and six false events. Real results are 7/4/3 and 7/2/3: the equal recall hides different
misses, and the first seed adds three FP in previously clean Sep-17 negative recordings.
This is improved synthetic coverage, not stable real acceptance. Reports/checkpoints use
`shared_nearfield_hall_h64_seed2026110{4,5}` with `_broad`, `_target`, `_controls`, `_real`
reports; specs are in `nearfield_balanced_specs/`.

Doubling the same old-geometry population to 4,032 worlds completed for both seeds.
Broad scores are 353/21/4 and 352/9/5; close-camera scores are 100/6/0 and 100/2/0;
both produce zero false events on 200 hallway controls. Real endpoints remain 7/5/3
and 6/2/4. Scaling improved synthetic performance, but did not resolve real transfer.
Receipts use `shared_nearfield_hall2x_h64_seed2026110{4,5}` with the same report suffixes.

The key remaining mismatch is measurable: among the 200 hallway-control worlds, outside
pass-by starts reach at most center-x 0.689 and retreat starts at most 0.503, unlike the
reviewed far-right birth. All 11 pretraining false events are retreat ends, so this control
never demonstrated reproduction of the high-confidence false outside start. The audit is
`nearfield_hall_controls_audit.json`. Inspect joint sequence geometry as well as
`training.loss_composition.family_endpoint_label_counts`; balanced counts cannot establish
fidelity. `train --hidden-size` changes capacity without changing cached observations; its
default remains 32. `--seed` changes model initialization/training order; train/eval world
seeds currently remain fixed and separate.

New owner-provided mounting facts are in [cameras.md](cameras.md), the sole owner of
physical placement. They contradict the old corridor-facing outside axis. The active
`installed_orientation_v3` projection now uses the reported mounting directions/height
and centers the synthetic partition between the opposing lenses. Exact wall-relative
placement, vertical tilt and FOV remain uncalibrated assumptions. Per-world mount position,
height and lens spacing vary together; per-view yaw, pitch and FOV vary modestly. Explicit
family optical fields replace default draws rather than adding a second yaw perturbation.

In a controlled 12-world hallway check, all 10 observable outside starts now begin beyond
center-x 0.85, with zero positive labels. This repairs a concrete coverage defect; it does
not prove the complete real bbox/pose/timing sequence is reconstructed. The audit is
`installed_mount_hall_audit.json`. Reusing camera axes within body projection reduced the
same 10-world generation from 9.63 s to 2.80 s with exactly equal training/runtime samples
(`projection_optimization_audit.json`).

The current comparison trains two fresh shared GRU64 seeds on 2,016 worlds using
`installed_mount_specs/`. These retain the prior nine physical families, pose stress and
15-30 FPS, but remove camera overrides based on the disproven old outside axis. Rebaseline
old and new models on identical freshly generated geometry before interpreting differences;
old-geometry metrics remain historical evidence. Real review uses all five development
sessions. Session-4 still lacks validated A/B timing, so report endpoints, not event claims.
Do not select a lucky real seed or tune real thresholds.

| Prior evidence worth retaining | Working decision |
| --- | --- |
| Offline scoring once shared a settlement clock across worlds. Cache locking, worker propagation and timings are now covered. | Settle per stream; reuse caches for model-only changes. Old pre-fix scores need rescoring. Live settlement is unchanged. |
| Narrowing reconstruction FPS hid large inside/end errors; the labeled-window oracle separates observation/settlement limits from classifier failures. | Keep broad 15-30 FPS and the complete FP/FN ledger. Do not blame SFSORT merely because tracks fragment. |
| Near-identical inside approach/return sequences can stop inside or continue into a later crossing. | Keep both physical continuations. Add bounded destination evidence only if local observation is insufficient, not weight ping-pong or a new specialist per case. |
| A 25% training-only pose dropout improves some real endpoints but regresses synthetic FP. Aggregate context/lifecycle-age experiments still miss the reviewed paired exit. | Keep these as controls, not required architecture; more of the same context is not a demonstrated fix. |
| Pure pair-first inference covers only 189/357 synthetic events. A hard-pair rescue helps synthetically but still misses real Sep-17. | Keep local evidence available; do not promote pair rescue or turn it into identity matching. |
| The rescue prototype used future base events to suppress earlier proposals. A saved-head causal replay retains competing proposals: normal 341/26/16 versus base 339/26/18; hard 92/2/28 versus base 43/2/77. | Use `training/event_diagnostics.py` for chronological offline comparison. The flaw did not erase the synthetic gain, but production rescue semantics and real transfer remain unproven. Receipt: `prototype_pair_rescue_hard_causal.json`. |
| Compact physical offset, camera-height/FOV and visibility probes did not reproduce real source size, destination birth and handoff gap simultaneously. | Geometry remains a fidelity gap, not proof that it is the only cause. Do not force extreme camera fits or freeze model work behind an unbounded parameter search. |

## Confidence

Confidence is part of the product behavior. The model should emit a crossing probability,
and evaluation must distinguish correctness from calibration.

- High-confidence errors are especially important failure families.
- Low-confidence correct cases reveal weakly covered regions and are useful synthetic targets.
- Measure calibration on data not used to train or select the model.
- Measure reliability on real recordings, but fit calibration and thresholds only on
  synthetic development data. Confidence can be wrong on novel inputs; it is not a coverage guarantee.
- Do not tune a decision threshold on the same recording used to discover a failure.
- If abstention/delay helps, evaluate it explicitly rather than hiding uncertain cases.

## Jetson

Train/edit on the laptop. Production performance claims come from Jetson. Once a candidate
is meaningfully better on independent synthetic and real suites, measure its actual Passage
latency and whole-pipeline impact on Jetson using `dev.ps1 jetson ...`. Optimize only after
measuring the bottleneck. Do not add a second production config or a second inference owner.

## Legacy boundary

`pipeline/validation/experiments/passage_research/` contains historical research, old
candidate studies, and the Sep-18 prospective pilot/qualification machinery. It is not the
active model-development starting point. `pilot-passage` remains callable only so historical
evidence and receipts remain reproducible.

Do not create new active Passage work in that directory. Two narrow active compatibility
modules currently delegate there: `training/worlds.py` and `training/timing.py`. Migrate a
backing primitive into the active package when you need to change it.

Old candidate IDs, `frozen/` plans, prospective 30-truth targets, parity receipts, and soak
contracts describe legacy qualification attempts. They do not freeze the current model or
development loop and must not delay synthetic training/reconstruction work.
The existing `passage_current.pt` pilot records installed-data supervision in its training
provenance. Preserve it as legacy evidence; it is not a synthetic-only starting checkpoint.

## Definition of progress

The normal unit of work is a hypothesis followed by generated data, a trained checkpoint,
and a paired comparison on independent synthetic populations and reviewed real evidence.
Report absolute FP/FN and denominators, not just loss or the best aggregate score. A trained
model without that comparison is unfinished work; a rejected model can still settle a
useful question if the experiment controls and failure evidence support the conclusion.

A demonstrated simulator, labeling, causality, or performance defect is also useful work,
but its repair should enable the next model experiment. Keep diagnosis bounded, then return
to training in the same task where practical. Script counts, cleanup, and repeated sweeps
are not substitutes for that loop. Production improvement additionally requires Jetson
quality/latency evidence; a small synthetic win alone does not qualify a candidate.
