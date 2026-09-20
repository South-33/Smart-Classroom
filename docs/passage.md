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

The loop is usable; no current synthetic-only candidate is ready for production.
Local artifacts are under `output/passage/iteration/`; family specs are under
`output/passage/families/`. They are ignored generated work, not files a fresh clone
can assume exist. Do not infer a successful experiment from a handoff alone.
`output/passage/development_suite.json` runs the five reviewed development sessions with
`benchmark-installed --manifest ... --model ... --report ...`.

| Evidence | Working decision |
| --- | --- |
| Offline scoring previously shared a settlement clock across independent worlds. | Settle per stream before matching truth; earlier aggregate synthetic scores need rescoring. Live settlement was not changed. |
| Cache locking, family-worker propagation and phase timings are covered by tests. | Reuse caches for model-only changes; fix measured generation/scoring bottlenecks before throwing more GPU at them. |
| Backward near-camera exit and inside near-camera retreat families reproduce useful failure mechanisms. | Keep both in the regression suite. Improving one at the expense of another is not candidate promotion. |
| `session4-outside-wide-passby` failed to reproduce the reviewed right-edge birth; fitting required about 45 degrees of yaw. | Keep it rejected. Reinspect geometry/timing instead of treating an extreme camera fit as ordinary variation. |
| Near-camera transfer reconstructions initially kept Camera B visible well past the crossing; even perfect supervised-window labels produced duplicates. Corrected visibility improved the control. | Check physical observability and the labelled-window oracle before blaming classification. An effective visibility envelope is not a measured camera calibration. |
| Narrowing two reconstructed families to 25-30 FPS produced a relative win, but restoring the original 15-30 FPS stress gives 337/188/20 TP/FP/FN and a fresh population gives 336/185/21. | Keep the broad FPS stress. A narrow synthetic gate is not promotion evidence. |
| Exact diagnosis on the fresh 526-world population gives a supervised-window oracle of 345/4/12 event TP/FP/FN. The routed model falsely classifies 168 of 417 inside/end negative windows; fragmentation is almost equally common in the false-positive subset and the full negative set. | The dominant inside/end failure is classification/endpoint interpretation, not tracker fragmentation or event settlement. `evaluate-synthetic` now records the labelled-window oracle directly. |
| A positive continuation reconstruction, `inside_camera_approach_then_exit_left`, preserves the reviewed inside approach/return shape and then exits on the same actor. The current shared model scores 0/0/120 on 120 observable worlds while the oracle scores 120/0/0. Training it against the near-identical no-cross family recovers some continuations but creates new no-cross false events. | Keep the scenario as regression coverage. Do not solve locally ambiguous source-end evidence by weight ping-pong. A future event-level design may need destination-camera evidence or bounded delay when local evidence is insufficient. |
| Broadening Sep-17 transfer pose to image-bounded low-confidence observations drops the existing shared model to 43/2/77 on 120 worlds, proving the old positive transfer family was too easy in pose space. Training that pose domain improves reviewed-real positive recall but creates many synthetic and real false positives. | The pose-domain gap is real, but low-confidence pose must not become a family-specific label cue. Pose-quality variation has to appear across labels and preserve absolute FP counts. |
| The rebalanced shared checkpoint remains the synthetic-FP reference. On a fresh saved broad-FPS population it gives 337/29/20, versus the much older shared checkpoint's 338/194/19 on the supplied report. Its reviewed-real suite still has only 4/10 positive lifecycle endpoints. | This is the best low-FP reference, not a production model. Its remaining reviewed misses are useful targets. |
| Training-only pose modality dropout is a shared-model robustness experiment with no runtime input or parameter increase. At 25% it gives 344/31/13 on one saved broad-FPS population, 337/49/20 on the fresh saved population, and 341/38/16 on seed 20261221. The reviewed five-session suite improves to 6 TP / 1 FP / 4 FN across 89 labelled windows; Session-4 alone is 6/1/2. At 10% the real gain disappears. | Useful evidence, not promotion. Stop tuning dropout probability: 25% improves reviewed-real recall but gives back synthetic FP versus the rebalanced shared checkpoint. Preserve the deterministic training knob for future robustness experiments. |
| Reviewed settled-event scoring is only valid on sessions with a validated cross-camera clock. Sep-17's reviewed exit remains missed by both the rebalanced and 25%-dropout models; Session-4 currently has no valid A/B event aggregation. | Optimize the reviewed lifecycle evidence honestly; do not manufacture Session-4 event metrics from legacy alignment. |
| A start-only residual using bounded anonymous context over both cameras improves the current synthetic evaluation to 343/27/14 while preserving local end decisions, but on the four Sep-17 sessions with validated A/B timing it still scores 0 TP / 0 FP / 2 FN for the reviewed exit endpoints. The destination-start probability rises only from 0.013 to 0.049. | Existing aggregate peer bbox/lifecycle plus pose confidence is insufficient. Do not expand this context model blindly; any next context change must add genuinely missing existing-camera evidence such as bounded peer pose geometry. Session-4 remains unevaluable for cross-camera context until timing is validated. |

Next, keep the rebalanced shared checkpoint as the synthetic-FP reference and the 25%
pose-dropout checkpoint as evidence that a bbox/motion fallback can recover additional
reviewed Session-4 endpoints. Do not tune another dropout percentage. Diagnose the remaining
paired misses, especially Sep-17 `B:0:start`, Session-4 `B:2:start`, and the ambiguous
Session-4 `A:7:end`, and ask whether the missing information exists in bounded destination
camera evidence. If so, test one shared bounded-context/event-settlement design rather than
another endpoint specialist. Any candidate must still run the embedded broad-FPS recipes,
an untouched seed, and the reviewed real suite before Jetson work. No current checkpoint is
production-qualified.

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

Progress means at least one of these happened:

- a new synthetic failure family covers a mechanism seen in real data;
- a model was trained on materially broader/better synthetic evidence;
- independent synthetic or reviewed-real FN/FP counts improved;
- a confidence-calibration failure was measured and improved;
- a harness bottleneck was removed so the loop above becomes materially faster;
- a better candidate was measured on Jetson without unacceptable pipeline cost.

Maintaining old qualification paperwork, adding another date-named experiment script, or
rechecking an unchanged legacy receipt is not model-development progress.
