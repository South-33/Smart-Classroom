# Passage

Passage is SmartCampus doorway-crossing inference. It consumes the existing person
pipeline and emits anonymous entry/exit events. It does not own identity, attendance,
or room occupancy.

## Current state

Root `config.json` currently runs `retirement_residual` in `shadow: true` with candidate
`retirement-residual-h512-h025-s421`. Shadow means the candidate receives production
metadata on a bounded worker but does not own live Passage output.

The active shadow candidate is:

- runtime: `PassageRetirementResidualRuntime`
- parent: `retirement_parent_seed20270421.pt`
- short-start fallback: `retirement_short_start_seed20270421.pt`
- the short model is used only when a track retires before the one-second parent start
  horizon
- settlement keeps balanced anonymous cardinality collapse, suppresses unpaired
  `outside:start`, and requires 0.85 confidence for unpaired `outside:end`

Its tracked synthetic receipt is
`pipeline/validation/receipts/passage-retirement-residual-synthetic-20260927.json`.
That receipt, not this document, owns exact hashes and per-population numbers.

Across the frozen five-population production-runtime synthetic gate, the candidate is
`1307 TP / 17 FP / 25 FN` (F1 `0.9842`) versus the current active-residual runtime at
`1220 / 36 / 112` (F1 `0.9428`) on the same 1,470 worlds. This is strong synthetic
selection evidence, not a field precision/recall claim.

## Runtime model

Keep runtime type and deployment stage separate:

- `passage.mode` selects the implementation: `pilot` or `retirement_residual`.
- `passage.shadow: true` runs that implementation on the bounded metadata worker and
  keeps it observational.
- `passage.shadow: false` runs the same implementation directly as the live Passage
  owner.
- `candidate_id` labels evidence. It is required for shadow runs.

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
matched across cameras as identity. Passage must not add ReID, actor identity, future
frames, or a second perception stack unless a new mechanism clearly requires it.

Interpretation reminders:

- `sweep_direction` is world-space x motion, not raw image left/right.
- A long `delta_seconds` gap can be target observation loss/reacquisition while camera
  capture remains healthy.
- Pose coordinates are already bbox-normalized.

## Development loop

Model fitting and model-selection decisions are synthetic-only. Real recordings may
identify a missing mechanism and verify transfer, but they do not choose weights,
thresholds, architecture, family weights, seed, epoch, or checkpoint.

Use the shortest loop that answers the question:

1. Reproduce the mechanism in production-shaped synthetic data.
2. Change one meaningful hypothesis.
3. Compare absolute TP/FP/FN on a fixed independent synthetic population.
4. If it clearly wins, spend another seed or a larger fresh population.
5. Run the production-runtime replay, not only the offline lifecycle scorer.
6. Check real evidence only after the synthetic decision is frozen.
7. Run Passage tests and a Jetson check before relying on the change in the room.

Do not keep weak experiments alive because work was invested in them. Also do not add
permanent harness code for a rejected branch unless it materially improves future
development.

## Fast workflow

Laptop/front door:

```powershell
.\dev.ps1 validate passage train --help
.\dev.ps1 validate passage evaluate-runtime --help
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

Historical active-residual field evidence lives under
`pipeline/validation/receipts/history/`. The retirement-residual candidate has passed
exact-hash Jetson shadow runtime qualification, including a 60-second soak with zero
shadow drops and stable 30 FPS/camera operation. It still needs labeled real-world
events/non-events before any field precision/recall claim or switch to live ownership.

## Repository hygiene

- `output/` is disposable working material, not memory.
- Tracked receipts own durable numeric evidence and exact artifact/source hashes.
- Git history/tags own rejected research and old implementations.
- Keep this document about current architecture and current decisions, not experiment
  chronology or temporary blockers.
- Prefer improving the existing runtime replay/benchmark tools over adding one-off
  scripts.
- Delete dead research paths once their decision is closed.
