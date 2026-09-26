# Passage

Passage is SmartCampus doorway-crossing inference. The active pilot uses the existing
person detector, SFSORT lifecycle, bbox/pose evidence, and causal timing. It does not
own attendance or room occupancy.

The current field candidate is `active-residual-h025-s421`. It is running on the
Jetson only as a qualification candidate. The canonical production contract still
names the older `pilot` mode, so `qualification_only: true` remains required until an
explicit canonical-promotion change is reviewed and committed. Field evidence alone
does not silently change that production contract.

The compact qualification receipt is
`pipeline/validation/receipts/passage-h025-qualification.json`.

## Current field candidate

Root `config.json` points to:

- parent model: `qualification_h025_parent_seed20270421.pt`
- 0.25 s rolling proposer: `qualification_h025_proposer_seed20270421.pt`
- anonymous pair scorer: `qualification_h025_scorer_seed20270421.json`
- runtime: `PassageActiveResidualRuntime`
- candidate ID: `active-residual-h025-s421`

The active-residual **augmentation is exit-only**. The inherited parent lifecycle path
remains bidirectional, so `PassageActiveResidualRuntime` can still emit parent-owned
entries as well as exits. The residual proposer/scorer only adds recovery evidence for
inside-to-outside exits.

The parent keeps the stable lifecycle decision path. The proposer checks an early
0.25 s causal history at 2 Hz. A positive proposer signal cannot emit an event by
itself. It opens a bounded latch, then runtime-visible anonymous source/target geometry
must beat an explicit null choice. The event is held through the normal settlement
window, parent evidence may supersede it, and the selected source must have retired by
the delayed decision.

No identity, ReID, actor truth, future frame, or cross-camera tracker ID is used by the
live Passage decision.

## Why this candidate

The exact frozen synthetic gate compares the same 1,406-world population for parent
and candidate.

| Model | TP | FP | FN |
| --- | ---: | ---: | ---: |
| Parent | 660 | 55 | 294 |
| h0.25 active residual | 758 | 57 | 196 |

The candidate adds 98 TP for two additional FP and removes 98 FN. Its frozen-gate F1
is about 0.857.

Reviewed real footage remains evidence only. Four shared-clock reviewed sessions were
evaluable and the candidate did not regress them. One legacy session is not certifying
because its cameras do not have preserved shared capture timing.

The live field recorder has now also produced exact-hash reviewed evidence for this
candidate. A candidate-blind 15 FPS review confirmed one real entry on which the
runtime emitted no event, and a candidate-blind 2 FPS review confirmed an outside-only
non-crossing interval with no event. A separate 15 FPS recording contains a reviewed
real exit matched by the deployed candidate, but that positive review is explicitly
post-hoc because the candidate event metadata had already been opened. See
`pipeline/validation/receipts/passage-h025-field-evidence-20260926.json` and the
referenced ground-truth files for the exact hashes and review limits. This is real
field transfer evidence, not an unbiased precision/recall estimate.

Jetson qualification also passes with the current off-path qualification worker. The
tracked receipt contains the saved live soak, recording-stress, frozen hard-replay, and
hard-limit performance evidence plus exact source hashes. Keep the receipt as the
numeric source of truth instead of copying an older soak result into this overview.

## Input contract

Passage consumes data already produced by the normal person stack:

- camera-local SFSORT lifecycle
- bbox geometry and motion
- detector confidence
- bbox-normalized pose evidence
- causal frame/timing gaps
- association diagnostics already exposed by SFSORT

Tracker IDs are evidence handles only. They are never numeric model features and are
never matched across cameras by Passage.

Keep these interpretation rules:

- `sweep_direction` is world-space x motion, not raw image left/right.
- A long `delta_seconds` gap may be target-track observation loss/reacquisition while
  camera capture remains healthy.
- Pose coordinates are already bbox-normalized.
- Identity and future observations are outside the active hypothesis.

## Development rules

Model fitting and selection are synthetic-only. That includes initialization, family
weights, architecture, seed, epoch, threshold, calibration, and checkpoint choice.
Reviewed recordings may reveal a missing mechanism or verify transfer, but they must
not choose model settings.

Use this loop:

1. Reproduce a real failure mechanism in production-shaped synthetic data.
2. Audit the synthetic family for shortcut risk before training.
3. Train one bounded hypothesis.
4. Compare it on a fixed independent synthetic population using absolute TP/FP/FN and
   the per-family ledger.
5. Reject candidates that only move errors between families.
6. Inspect reviewed-real evidence only after a clean synthetic result.
7. Spend an independent seed only when the first seed earns it.
8. Run the full Passage tests and Jetson qualification before field use.

Generated datasets, replay caches, temporary checkpoints, plots, and exploratory
reports belong under ignored `output/`. They are not source of truth. Durable evidence
must be distilled into a small tracked receipt or into reviewed ground-truth files.

## Active code surface

Runtime-critical files:

- `pipeline/src/smartcampus/passage/active_residual_runtime.py`
- `pipeline/src/smartcampus/passage/crosscamera.py`
- `pipeline/src/smartcampus/passage/pilot_runtime.py`
- `pipeline/src/smartcampus/passage/track_sequence.py`
- `pipeline/src/smartcampus/passage/settlement.py`
- `pipeline/src/smartcampus/runtime/engine.py`
- `pipeline/src/smartcampus/config.py`

`main` intentionally does not carry the retired model-search harness. The exact h0.25
research/gating snapshot is preserved by tag
`archive-passage-h025-research-20260925` at commit `b72dbb4`. Use that snapshot only
for explicit historical reproduction; do not copy exploratory modules back into
`main` unless a current product path actually needs them.

Useful commands:

```powershell
.\dev.ps1 validate passage status
.\dev.ps1 validate passage reconstruct --help
.\dev.ps1 validate passage curriculum --help
.\dev.ps1 validate passage train --help
.\dev.ps1 validate passage evaluate-synthetic --help
.\dev.ps1 validate passage evidence --help
.\dev.ps1 validate passage replay-installed --help
.\dev.ps1 validate passage evaluate-installed --help
.\dev.ps1 validate passage benchmark-installed --help
.\dev.ps1 test pipeline/src/smartcampus/passage -q
```

## Closed branches

These are closed unless a genuinely different mechanism appears:

| Branch | Result |
| --- | --- |
| 0.40 proposer threshold | 757 / 57 / 197, one fewer TP than default h0.25 at the same FP |
| 0.10 s horizon | 765 / 60 / 189, seven extra TP but three extra FP |
| source-only completion | oracle headroom exists, learned separators added too many false events |
| simple entry role reversal | did not earn a frozen gate |
| gap-consistency and gap-stress sweeps | moved errors between families or reduced recall |
| recurrence/gradient diagnostic sweeps | useful for diagnosis, no longer part of the winning path |
| handoff-only residual | superseded by the active residual event gate |
| settlement-only pairing screen | superseded by the active residual event gate |
| raw width escalation beyond h512 | did not improve the tradeoff |

Do not reopen a closed branch because an old output file still exists. The tracked
qualification receipt and this document define the current decision state.

## Real-data workflow

For installed footage, begin with saved bbox/pose/track/event metadata and narrow the
interval before opening frames. Human review should establish the physical event and
failure mechanism. Real footage may guide plausible synthetic generator parameters,
but real pixels or labels must not enter synthetic training tensors or model selection.

For further field qualification, preserve synchronized recordings and sidecar evidence
for deliberate entry/exit traffic and representative non-crossings. Exact-hash field
evidence now exists, but a statistically interpretable real-world precision/recall
claim still needs a prospectively defined, candidate-blind review set with enough exit
crossings and non-crossings. Do not turn the already reviewed clips into a model sweep.

Immediately before a deliberate collection window, run
`.\dev.ps1 jetson pilot-preflight`. It binds the live runtime and newest completed
recording to this receipt, checks the qualification worker and recorder evidence path,
and reports the next independent validation-audit deadline. If the pilot needs an
uninterrupted ordinary event/background recording window, pass its duration with
`--ordinary-window-seconds N`. A conflicting audit schedule should be paused through
the existing guarded `recorder-audit-policy pause`/`drain-pause` command rather than
worked around in Passage.

## Promotion gate

Canonical promotion requires all of the following:

1. The frozen synthetic improvement remains intact with no unacceptable family swap.
2. The independent-seed conclusion is consistent.
3. Reviewed-real evidence supports the claimed mechanism and reveals no unacceptable
   new failure family.
4. Full Passage tests pass.
5. Jetson latency, throughput, memory, power, thermal, camera, and restart gates pass.
6. The field pilot supplies reviewed real event evidence for the exact deployed hashes.

Gate 6 now has exact-hash field evidence. The tracked field receipt includes a reviewed
real exit plus candidate-blind entry/non-crossing checks. It intentionally does not
claim unbiased field precision/recall because the positive exit review was post-hoc.

Until canonical promotion is explicitly committed, keep `qualification_only: true`
and keep attendance/occupancy ownership outside Passage.

Qualification-only execution is isolated from the camera critical path. The engine
submits compact detector/SFSORT/pose/lifecycle metadata to a bounded FIFO worker and
publishes worker lag/drop telemetry with the Passage status. The worker normally
processes every submitted batch in order. Any dropped batch is evidence degradation
for that qualification interval, not permission to slow camera inference or silently
claim equivalent Passage coverage.

The current Jetson qualification reflects that boundary. A saved 120 s live soak held
29.933 paired FPS median and late-window median, with zero Passage drops or queue
buildup; the worker's rolling p95 compute median was 0.427 ms and p95 lag median was
1.354 ms. A separate 120 s soak with a temporary 15 FPS recorder wrote all 1,791
submitted pairs with zero writer drops while holding 29.967 paired FPS median and zero
Passage drops. Both saved soak windows were empty-room, so they establish service,
camera, recorder, resource, and worker stability rather than crowd behavior.

Crowd-load performance is covered separately. The two frozen real hard-video workloads
both qualified after the isolation change, at 73.029-74.669 pipeline pairs/s and
16.351-18.074 ms cycle p95, but those clips peak at two tracks per stream. A synthetic
hard-limit performance check with 30 tracks, 12 pose jobs, and six face/PAD jobs kept
the core path above 65 pairs/s with face harvesting. That synthetic result is compute
headroom only, not Passage selection or real-world accuracy evidence. The field pilot
is still required to supply the exact-hash real event evidence in promotion gate 6.

## Legacy boundary

Historical V30/V32, scene-feature, PersonViT, and rejected camera-context research has
been removed from the active tree. Git history/tags preserve it for explicit replay.
Do not restore those branches as starting points for new Passage work.

## Repository hygiene

Keep the working tree small and legible:

- `output/` is disposable or externally archived, never a long-term notebook.
- build outputs and dependency caches stay ignored and may be regenerated.
- temporary research scripts do not become permanent commands.
- a rejected experiment earns a short result in this document, not another permanent
  module unless it is needed to reproduce the winning gate.
- durable model evidence is a compact receipt plus exact artifact hashes.
- do not create another handoff document. This file, the receipt, tests, and code are
  the current state.
