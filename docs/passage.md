# Passage

Passage is SmartCampus doorway-crossing inference. It consumes the existing person
pipeline and emits anonymous entry/exit events. It does not own identity, attendance,
or room occupancy.

## Current state

Root `config.json` currently runs `retirement_residual` in `shadow: true` with candidate
`retirement-residual-scene-cardinality-v1-s1120`. Shadow means the candidate receives
production metadata on a bounded worker but does not own live Passage output.

The active shadow candidate is:

- runtime: `PassageRetirementResidualRuntime`
- parent: `retirement_parent_seed20270421.pt`
- short-start fallback: `retirement_short_start_seed20270421.pt`
- scene-boundary residual: `retirement_scene_boundary_lifecycle_v1_seed20261120.pt`
- scene-cardinality residual: `retirement_scene_cardinality_partial_v1_seed20261120.pt`
- the short model is used only when a track retires before the one-second parent start
  horizon
- settlement keeps balanced anonymous cardinality collapse, suppresses unpaired
  `outside:start`, and requires 0.85 confidence for unpaired `outside:end`

The scene model supplies anonymous paired boundary evidence. At lifecycle close,
directional cardinality can veto buffered primary singles or permit one paired scene
rescue when one crossing is missing. It does not supply identity. This is the current
research implementation, not a requirement to retain four models or its ownership rules.

The reviewed 24-seed ownership comparison improved `4569 TP / 64 FP / 39 FN` to
`4583 / 6 / 25`; a separate 16-seed report gives `3059 / 6 / 13`. These are meaningful
synthetic runtime gains, not demonstrated real-camera accuracy. The review receipt
`pipeline/validation/receipts/passage-development-review-20260928.json` records the
source reports and their scope. Total-count/hybrid variants remain experiments.

The earlier Jetson receipt is
`pipeline/validation/receipts/passage-scene-cardinality-residual-synthetic-20260928.json`.
Its 60-second soak had the inside stream signal-suppressed; it proves service health,
not full two-camera load or crossing accuracy. Hardware evidence belongs to the exact
source/model hashes in that receipt. Later ownership edits do not inherit it.

## Open correctness work

Resolve these before further event-budget policy sweeps:

- **Bound event latency and retained state.** Deferred primary singles no longer wait
  for unrelated tracks after settlement evidence is idle, and the persistent-background
  regression now releases. That does not solve episode ownership as a whole: a fresh
  four-seed runtime matrix with multi-crossing worlds still reached 9.84 s worst-seed
  p95 latency, 11.56 s maximum latency and 26.27 s lifecycle age. Prefer removing the
  long-lived episode dependency over adding more close conditions.
- **Retrain/qualify the padding-independent cardinality contract if cardinality remains.**
  v2/v3 directional cardinality normalizes each timestep independently, and v3 represents
  `0 / 1 / 2 / 3+` per direction. The configured v1 artifact deliberately keeps its
  original padding-sensitive GroupNorm semantics so old weights are never reinterpreted.
  A widened count head is not sufficient by itself: fresh runtime multi-crossing evidence
  still misses heavily because lifecycle ownership and event timing remain coupled.
- **Cover long-stream truncation and repeated events.** Scene history still retains 60
  seconds and lifecycle ownership can span several crossings. Exercise three-plus
  crossings, overlaps, camera interruptions and repeated interactions without resetting
  runtime state between small worlds.
- **Verify transfer.** Review real events/non-events for the selected implementation.
  More seeds from six existing synthetic families do not establish new physical coverage.

Keep the next change focused: reproduce a correctness failure, fix its mechanism, train
if needed, compare runtime errors and latency, then test real transfer. A new count head
or heuristic must earn its complexity through that loop.

## Runtime model

Keep runtime type and deployment stage separate:

- `passage.mode` selects the implementation: `pilot` or `retirement_residual`.
- `passage.shadow: true` runs that implementation on the bounded metadata worker and
  keeps it observational.
- `passage.shadow: false` runs the same implementation directly as the live Passage
  owner.
- `candidate_id` labels evidence. It is required for shadow runs.
- `scene_boundary_model_path` is optional and valid only for `retirement_residual`.
  When present, the checkpoint contract fixes the scene architecture, threshold, and
  `lifecycle_residual` ownership policy. It is not a free runtime tuning surface.
- `scene_cardinality_model_path` is optional, requires `scene_boundary_model_path`, and
  binds the partial-lifecycle count architecture, confidence threshold, and residual
  ownership policy from its checkpoint. It is also not a runtime tuning surface.

Promotion should normally be a config/evidence decision, not a new runtime class or a
special deployment path.

Shadow execution must never create camera backlog. Queue drops are evidence loss for
that interval and must be visible in `status.passage.shadow_worker`.

## Input contract

Passage may use only causal data already produced by the normal person stack:

- camera-local SFSORT lifecycle
- bbox geometry and motion
- detector confidence
- bbox-normalized pose evidence and missingness
- frame/timing gaps
- tracker association diagnostics already exposed by SFSORT
- camera role

Tracker IDs are evidence handles only. They are not numeric model features and are not
matched across cameras as identity. No pixels, face identity, ReID, actor truth or
future observations enter inference. Delayed decisions may use only observations
available by emission. Keep SFSORT as the sole tracker and reuse existing perception.

Interpretation reminders:

- `sweep_direction` is world-space x motion, not raw image left/right.
- A long `delta_seconds` gap can be target observation loss/reacquisition while camera
  capture remains healthy.
- Pose coordinates are already bbox-normalized.

## Development loop

Train, fine-tune, calibrate and fit thresholds on synthetic data only, including inherited
weights. Real recordings identify missing mechanisms and verify transfer; never fit
recorded boxes/labels or choose a seed, epoch or threshold from real-session scores.
Data, architecture and sequence policy remain mutable when a diagnosed mechanism
justifies the change.

Use the shortest loop that answers the question:

1. Reproduce the mechanism in production-shaped synthetic data.
2. Change one meaningful hypothesis.
3. Compare absolute TP/FP/FN on a fixed independent synthetic population.
4. If it clearly wins, spend another seed or a larger fresh population.
5. Run the production-runtime replay, not only the offline lifecycle scorer.
6. Evaluate the synthetically selected candidate on reviewed real recordings. Reconstruct
   failures as plausible, varied synthetic families, retain them in regressions and repeat.
7. Run Passage tests and a Jetson check before relying on the change in the room.

Do not keep weak experiments alive because work was invested in them. Also do not add
permanent harness code for a rejected branch unless it materially improves future
development.

## Fast workflow

Laptop/front door:

```powershell
.\dev.ps1 validate passage train --help
.\dev.ps1 validate passage evaluate-runtime --help
.\dev.ps1 validate passage evaluate-runtime-matrix --help
.\dev.ps1 test pipeline/src/smartcampus/passage -q
```

Jetson:

```powershell
# No live changes. Stages current Passage source in /tmp and pulls the report back.
.\dev.ps1 jetson passage-benchmark ...

# Fast pilot update. May deploy selected current working-tree files, then verifies
# exact remote hashes and engine health.
.\dev.ps1 jetson engine-deploy <paths...>

# Full-stack deployment. Records an exact source manifest and verifies those bytes.
.\dev.ps1 jetson deploy
```

Use the least expensive command that answers the question. Do not require a commit or
GitHub push just to benchmark or update the pilot. Exact deployed bytes and health are
the important evidence.

## Evidence and promotion

Before switching a candidate from shadow to live ownership, require enough evidence to
justify the risk of the change, not a fixed ceremony. Normally that means:

- a clear production-runtime synthetic win on independent populations
- no unacceptable family-specific regression
- Passage tests passing
- Jetson throughput/resource health under the intended runtime
- reviewed real events/non-events for the exact candidate hashes when the claim is
  about field accuracy

For a low-risk implementation or harness change, smaller evidence can be sufficient.
For a model or policy that changes emitted events, use stronger evidence.

Aim to reduce both misses and false events. Report the tradeoff explicitly; neither a
perfect small synthetic suite nor a high confidence score guarantees complete coverage.

## Repository hygiene

- Work only in the primary checkout on `main`; harnesses must use that same directory.
- `output/` holds local experiments and evidence. Promote evidence needed for a lasting
  claim into tracked receipts; do not delete the only copy of models or reviewed media.
- Tracked receipts own durable numeric evidence and exact artifact/source hashes.
- Git history/tags own rejected research and old implementations.
- Keep this document about current architecture and current decisions, not experiment
  chronology or temporary blockers.
- Prefer improving the existing runtime replay/benchmark tools over adding one-off
  scripts.
- Delete dead research paths once their decision is closed.
