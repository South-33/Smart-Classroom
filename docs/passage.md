# Passage

Passage is SmartCampus crossing inference. The live engine currently runs an
anonymous camera-local bbox+pose pilot; active model development is synthetic-only
and may replace that pilot only after the gates below pass.

## Goal

Detect real doorway entries/exits from the existing person stack without adding a
second detector, tracker, ReID system, sensor, or hand-written crossing heuristic.
The production target remains normal 15-30 FPS camera cadence and the current
one-second start-observation horizon.

Optimize the cumulative event ledger, not one reviewed clip. A useful candidate
must add real recall without moving the same errors into false passages or another
family.

## Production boundary

The live engine uses:

- `pipeline/src/smartcampus/passage/pilot_runtime.py`
- `pipeline/src/smartcampus/passage/track_sequence.py`
- `pipeline/src/smartcampus/passage/settlement.py`
- `pipeline/src/smartcampus/passage/passage_current.pt`

Root `config.json` currently enables candidate
`pilot-film-sep17-n1p16-s917`; the tracked checkpoint SHA-256 is
`1bbac467baddcff8ef2b97d396358bb632e072dd095ca0c96ca702a33808f84e`.
That deployed checkpoint is **not** an allowed initializer for synthetic-only model
development because its provenance includes installed-data supervision.

Retired V30/V32, scene-feature, and PersonViT source files remain at their original
`pipeline/src/smartcampus/passage/` paths because frozen receipts bind those exact
paths and bytes. They are replay-only, not active architecture. Rejected camera-
context compatibility code is isolated under `pipeline/src/smartcampus/passage/legacy/`.
Do not start new model work from either historical surface.

## Active input contract

The preferred model is one shared camera-local sequence classifier. Runtime input is
the already-produced SFSORT lifecycle plus bbox, pose, detector confidence, and
causal timing features. The current direct local contract is 80 features per step.
Tracker IDs are evidence handles only; they are never numeric model features and are
never matched across cameras by Passage.

Keep these interpretation rules explicit:

- `sweep_direction` is world-space x motion, not image left/right.
- A 0.7-0.9 s `delta_seconds` gap seen in the hard Camera-B examples is target-track
  observation loss/reacquisition while camera cadence continues. It is not source
  camera dropout.
- Pose coordinates are already bbox-normalized. Removing pose or reducing the task
  to a grow/shrink heuristic discards evidence rather than solving the ambiguity.
- Camera context, identity, and future observations are not part of the active model
  hypothesis. Historical context checkpoints may still be loaded for reproduction.

## Development contract

Model fitting and model selection are synthetic-only. That includes initialization,
family weights, architecture choices, seed, epoch, threshold, calibration, and
checkpoint selection. Reviewed recordings diagnose mechanisms and test transfer;
they never choose a model setting.

The loop is:

1. Reproduce a reviewed failure mechanism in production-shaped synthetic data.
2. Audit model-free coverage and shortcut risk before training.
3. Train one bounded hypothesis.
4. Compare it on an independent fixed synthetic population with absolute TP/FP/FN
   and the complete per-family delta ledger.
5. Reject a candidate that merely trades one family for another.
6. Only after a clean synthetic win, inspect the reviewed-real development suite.
7. Run a second independent synthetic seed only for a first-seed candidate that
   survives the fixed synthetic gate.
8. Before promotion, run the full Passage tests and Jetson qualification.

Do not tune against reviewed real, even when a reviewed score looks much better.
Real development footage is mechanism evidence, not a validation set for selection.

## Current synthetic control

The fixed primary comparison population is:

`output/passage/iteration/destinationstartonly_fresh_seed20270631_candidate421_vs_contract421.json`

The strict synthetic-only checkpoint is:

`output/passage/iteration/shared_dynamic_strictevidence_h64_seed20270421.pt`

On the fixed 1,406-world population it scores **614 TP / 61 FP / 340 FN**. Keep
this population unchanged for primary candidate comparisons so improvement cannot be
manufactured by moving the test distribution.

The strongest recall-oriented candidate so far is:

`output/passage/iteration/shared_dynamic_additive_destination_h64_seed20270421.pt`

It scores **641 TP / 92 FP / 313 FN**, or +27 TP, +31 FP, -27 FN versus strict.
The recall gain is real, especially on destination exits, but the precision cost is
too large for promotion. The dominant new false-positive families are near-camera
pass-bys, entry-with-pass-bys, and pass-by-only traffic.

The evaluator must retain `event_delta` and every `family_delta`, including gains,
regressions, and missing families. Aggregate F1 alone is insufficient.

The cleaned checkpoint-independent audit for this same population is
`output/passage/iteration/fixed1406_local_model_free_audit_seed20270631.json`.
It contains only local lifecycle/model-input diagnostics; rejected camera-context
separability probes are deliberately excluded.

## Reviewed-real development evidence

The reviewed manifest is `output/passage/development_suite.json`. It currently
contains 89 lifecycle endpoints across five reviewed development sessions.

| Checkpoint | TP | FP | FN | TN | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| strict | 3 | 1 | 7 | 78 | 0.30 | 0.4286 |
| additive destination | 5 | 4 | 5 | 75 | 0.50 | 0.5263 |

The additive model recovers the hard Session-4 Camera-B exit-1 destination start
(`B:0:start`) and another missed exit, while the adjacent reviewed pass-by
(`B:1:start`) remains strongly negative. It also creates additional reviewed false
positives, matching the synthetic precision problem. This evidence explains the
failure family; it does not select additive for promotion.

The hard Camera-B true start and adjacent pass-by both move strongly right-to-left,
can contain long target-track observation holes, and can be clipped near an image
edge. Their local evidence genuinely overlaps. The true start tends to grow while
the pass-by shrinks, but existing models and synthetic families do not turn that
contrast into a stable broad separator.

## What the recent experiments established

Observation loss is a real nuisance but not the main missing discriminator.
Production-shaped detector loss/reacquisition exists in the synthetic generator and
should remain regression coverage. Additional gap-focused training repeatedly
reduced some pass-by errors while reopening exit misses or retreat false positives.

Representative fixed-population results:

| Candidate | TP | FP | FN | Decision |
| --- | ---: | ---: | ---: | --- |
| strict | 614 | 61 | 340 | control |
| additive destination | 641 | 92 | 313 | useful recall mechanism, not promotable |
| paired destination/return | 605 | 59 | 349 | rejected |
| additive gap-stress | 642 | 91 | 312 | negligible broad gain; family swaps |
| additive targeted-gap | 620 | 83 | 334 | rejected |
| additive in-place gap-stress | 632 | 86 | 322 | rejected |
| additive gap-consistency | 604 | 61 | 350 | rejected |

The gap-consistency result is especially useful: making the classifier invariant to
synthetically removed observations preserved strict FP but lost ten TP. Stop gap
variants unless a genuinely different mechanism appears.

Model-free nearest-neighbor audits also show meaningful overlap between positive and
negative local input neighborhoods after timing ablation. This is evidence against a
simple timing, pose-shape, or gap-count shortcut. The active synthetic audit therefore
stays local-only and checkpoint-independent; context-derived separation is not a
promotion signal.

## Closed search space

Do not resume these branches without new evidence that changes their mechanism:

| Closed branch | Why it is closed |
| --- | --- |
| Fragmentation/gap weight tuning | Repeated precision/recall swaps; gap nuisance is already represented. |
| Target-camera or both-camera context | Historical context variants failed broad keep gates; synthetic context can expose generator/scene fingerprints. Compatibility code is legacy-only. |
| Routed specialists/adapters/blends | No zero-regression synthetic epoch; broad families reopened. |
| Paired-return second seeds | First seed failed the fixed gate and collapsed the target reviewed start. |
| Pose removal, `bbox_motion`, pose dropout | Discards useful normalized pose evidence and did not pass cumulative synthetic gates. |
| Class-weight, epoch, threshold, or family-weight sweeps | Prior sweeps moved FP/FN rather than solving the representation problem. |
| Extreme yaw or broad camera-pitch sweeps | Geometry probes did not jointly reproduce source size, destination birth, and handoff gaps; unbounded camera fitting is not evidence. |
| Old V2/V3 Session-4 twins | Generator-specific nuisance cues remained; do not recycle them as if they were a new mechanism. |

Historical controls may remain loadable for reproducibility, but normal training help
does not advertise these closed knobs.

## Next model question

The main problem is now representation, not another missing nuisance toggle. True
destination crossings and hard no-cross pass-bys can occupy very similar local
bbox+pose neighborhoods. A single binary loss can learn whichever incidental cue is
easiest and then move errors elsewhere.

The next bounded hypothesis should ask whether the model needs a better latent notion
of trajectory state before the final crossing decision. One promising synthetic-only
direction is contrastive/phase supervision using the same runtime inputs:

- different observation corruptions of the same physical trajectory should encode
  similarly;
- matched crossing and pass-by trajectories with similar camera/gait/gap nuisance
  should encode differently;
- useful latent states could represent approach, committed plane traversal, and
  retreat/no-cross without adding a production heuristic.

This is a direction to test, not an architecture commitment. It earns continuation
only if one bounded experiment improves the fixed synthetic ledger without a family
swap.

## Synthetic harness

Active tools live under `pipeline/src/smartcampus/passage/training/`. Synthetic worlds
must pass through production-shaped detector observations, SFSORT, pose/lifecycle
extraction, and the same supervision semantics used by evaluation. Keep camera cadence
broad at 15-30 FPS unless a family is explicitly testing a narrower physical fact.

Useful commands:

```powershell
.\dev.ps1 validate passage status
.\dev.ps1 validate passage reconstruct --help
.\dev.ps1 validate passage curriculum --help
.\dev.ps1 validate passage audit-synthetic --help
.\dev.ps1 validate passage train --help
.\dev.ps1 validate passage evaluate-synthetic --help
.\dev.ps1 validate passage evidence --help
.\dev.ps1 test pipeline/src/smartcampus/passage/tests -q
```

Generated models, datasets, reports, and plots belong under ignored
`output/passage/`. Receipts should record source revision/diff, synthetic seeds,
dataset recipe, model/training configuration, model hash, and full failure ledgers.
Do not create another handoff document; the code, this contract, and receipts are the
working state.

## Real-data workflow

Start recorded-video diagnosis with `dev.ps1 validate video inspect`. Use saved
bbox/pose/track/event metadata to narrow the interval before opening frames. Long
exhaustive frame review is for explicit evaluation claims, not default discovery.

When a reviewed failure suggests a new synthetic family, compare the real lifecycle
feature trajectory against the synthetic envelope before training. A synthetic family
that merely shares the label or broad motion direction is not a reconstruction.

Real observations may guide plausible generator parameters and reveal missing
mechanisms. They must never be copied into training tensors, used as inherited model
weights, or used to choose a seed/epoch/threshold/checkpoint.

## Promotion gate

A model is promotion-worthy only after all of these hold:

1. Meaningful improvement on the fixed independent synthetic population, with the
   complete family ledger showing no unacceptable regression swap.
2. The same conclusion on a second independent synthetic seed chosen without real
   feedback.
3. Reviewed-real development evidence is at least consistent with the claimed
   mechanism and exposes no new unacceptable failure family.
4. Full Passage tests pass.
5. Jetson production-equivalent validation shows acceptable latency, throughput,
   memory, thermal behavior, and no upstream pipeline regression.

Calibration or decision thresholds must also be fit on synthetic development data,
not reviewed recordings.

## Legacy boundary

Versioned V30/V32, PersonViT, and scene-feature files at the Passage package root,
`pipeline/src/smartcampus/passage/legacy/`, and
`pipeline/validation/experiments/passage_research/` preserve historical replay
contracts. The versioned root files are intentionally left at their recorded paths
because frozen receipts bind both path and SHA. Do not rename them merely for style,
and do not import them into new production/model work. Frozen receipts themselves are
immutable evidence.

`dev.ps1 validate passage-history` and `dev.ps1 validate pilot-passage` exist only for
that compatibility work. They are not the starting point for active Passage model
development.

## Definition of progress

Progress means one of three things: a failure mechanism becomes materially better
reproduced, a bounded model hypothesis wins the independent synthetic ledger without
moving the error, or a branch is decisively closed so it stops consuming search time.
More sweeps, more knobs, or a better reviewed-real score alone are not progress.
