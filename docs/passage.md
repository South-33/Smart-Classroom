# Passage

This is the single work contract for Passage. Start here, then read the active
code. Improve this document in place when evidence changes a decision; do not
create successor, resume, handoff, or experiment-diary documents.

## Product goal

Detect each physical crossing of the classroom doorway, attach it to the observed
local person when evidence permits, and report entry or exit. Work for unknown
people, crowds, short tracks, and imperfect observations. Target zero missed,
false, duplicate, and wrong-direction events on reviewed acceptance footage;
report denominators and uncertainty rather than claiming universal 100% accuracy.

The installed layout matters: classroom traffic follows a middle aisle and turns
toward the doorway; hallway traffic can pass sideways without entering. Either
camera can lose a person at a field-of-view edge without a crossing. Growing boxes,
disappearance, facing direction, and a simultaneous person in the other camera
are evidence, never individually sufficient rules.

- About 1-3 seconds of reporting delay is acceptable, including observation,
  tracker expiry, model execution, and event settlement.
- A completed crossing and immediate completed return are two events. Approaching,
  reaching toward the doorway, lingering, and retreating without crossing are zero.
- Two people crossing together remain two events. Restart, camera loss, and people
  already present at startup are not crossings.
- Crossing detection and assigning a name are separate outcomes. An anonymous
  correct event is preferable to an invented person link.

## Fixed boundaries and permitted exploration

Reuse the existing YOLO -> SFSORT -> full-frame pose path. One small Passage model
consumes numeric observations already available: boxes/motion, detector confidence,
pose coordinates/confidences/masks, camera role, and actual timing. IDs are external
buffer/output handles, never numerical features. Face availability, names,
embeddings, pixels/crops, occupancy, synthetic truth, and scenario labels are not
model inputs. No new sensor, perception model, tracker, ReID, or general stitching.
Keep pose full-frame; Passage must not change shared pose eligibility.

Keep each prediction attached to a target local track and a specific temporal
crossing opportunity. The single-camera GRU is the control. The authorized next
comparison is that control versus one small extension using bounded, time-aligned
context from the other camera, with shared weights and no persistent cross-camera
identity. Include unrelated simultaneous people and missing-peer examples. Context
must not turn temporal coincidence into an assumed person match or require both
cameras to observe every crossing. Keep whichever design earns its complexity.

Collecting observations, choosing input context, and scheduling inference are
separate decisions. Start with lifecycle decisions; add rolling decisions only if
recorded failures show lifecycle coverage or delay is insufficient. Camera role
plus start/end semantics can determine direction for lifecycle decisions. A binary
"crossing somewhere in this rolling window" cannot by itself determine direction,
which crossing occurred, or whether it was already emitted.

Bound histories, active buffers, pending evidence, and compute by time and count.
The starting point is about 10 Hz and five seconds per track, not a reason to reject
short tracks. Two observations are the motion floor, not a minimum dwell duration.
Before adding complexity, ask: can better data, representation, or an upstream
observation fix resolve this exact failure? Make one evidence-backed change at a
time; no architecture, threshold, or backend sweeps.

## Missing evidence and identity

| What happens | Passage responsibility | Boundary |
| --- | --- | --- |
| YOLO misses frames, SFSORT recovers the same ID | Keep bounded history and actual elapsed time; no fabricated boxes or interpolation passed off as observations | SFSORT owns recovery |
| SFSORT returns a new ID or switches bodies | Retain imperfect fragments/history and uncertainty in training and replay | No truth-based repair, name-based stitching, or new Passage tracker |
| Pose or individual joints disappear | Use boxes plus explicit missing/confidence masks; allow pose to return | Never carry stale joints as current observations |
| Face crop or verified identity disappears and returns | Crossing inputs and decisions remain unchanged | Recognition owns names; face quality is not crossing quality |
| Crossing is observed before a name is known | Emit anonymous physical evidence when justified | Later attribution requires a verified event-to-track link from the shared identity owner; proximity/time alone is insufficient |
| Camera/clock/pipeline resets | Invalidate affected temporary evidence; distinguish unavailable from empty | Never manufacture departure or arrival |
| Critical movement was never observed | Report an upstream/unobservable case and include it in total product recall | Do not make the model infer missing information |

Test combinations: named person -> detection gap -> anonymous fragment ->
intermittent pose -> verified face -> crossing; overlapping people with detection
loss; pose assigned to the wrong person. Changing face fields alone must leave
Passage features and predictions identical. An unknown name must not cancel,
delay, duplicate, or reverse a physical event.

Live state ownership stays singular: engine `status.presence` is the usable
inside-stream snapshot; Attendance is persisted known-person history; recording
sidecars are exact-frame evidence. Disabled Passage owns no occupancy. A future
occupancy ownership change is separate from training this crossing classifier.

## Working surface

Active implementation, training, and tests live under
`pipeline/src/smartcampus/passage/`: `track_sequence.py`, `training/`, and `tests/`.
Use the existing front doors from the repository root:

```powershell
.\dev.ps1 validate passage --help
.\dev.ps1 validate passage train --help
.\dev.ps1 test pipeline/src/smartcampus/passage/tests/test_track_sequence.py pipeline/src/smartcampus/passage/tests/test_synthetic.py pipeline/src/smartcampus/passage/tests/test_training.py -q
.\dev.ps1 validate video --help
```

Training currently borrows physical worlds, curriculum, and timing helpers from
`pipeline/validation/experiments/passage_research/`. Those imports are a migration
boundary, not permission to reactivate that directory's old models. During harness
repair, extract only needed non-frozen helpers into `training/` when changing
them; share one implementation instead of copying an entire historical framework.
Keep hash-bound sources and receipts reproducible at their original paths.

Put disposable datasets, checkpoints, reviews, and reports under ignored
`output/passage/`. Bind useful runs to source revision/diff, seeds, data split,
configuration, and model artifact. Keep one reference and one current candidate;
remove obsolete scratch tools and duplicate helpers as part of finishing work.
Do not retain every attempted variant as another active implementation.

## Stage A: make the harness trustworthy

Do this before large training runs. The existing harness is a development baseline,
not a qualified simulation of the installed system.

1. Inspect a bounded development sample of installed-camera recordings first.
   Use `validate video` to catalog, build adaptive packets, and zoom ambiguous
   intervals. Recording location/device access follow
   [Jetson operations](../jetson/jetson.md); optics follow [camera facts](cameras.md).
   Old Passage outputs are discovery hints, never labels. Reserve unseen
   sessions/days, including ordinary negatives not selected by old Passage.
   Use blind mode for truth review on that holdout.
2. Generate one coherent articulated world for both boxes and joints. Separate
   travel, body/head orientation, and articulation. Cover aisle turns, pass-by,
   retreat, out-and-back, pauses, groups, and unrelated simultaneous traffic.
   Vary plausible proportions, stride, speed, acceleration, sideways/backward
   movement, arm gestures/T-pose, crouching, jumping, and skipping. Fit normal
   data to observations; keep extreme conditions as explicit stress tests.
3. Simulate imperfect perception, not perfect anatomy alone. Include correlated
   detection/pose errors, clipping, occlusion, weak detections, duplicate/merged
   boxes, missing or confidently wrong joints, left/right swaps, camera skew,
   and changing cadence. Feed detection rows through production SFSORT and
   independent noisy pose candidates through the production pose matcher.
   Missing updates occur before tracking; retain actual timestamps.
4. Separate truth from observations. Truth may label and diagnose an event; it
   must never repair fragments, select the correct peer, or affect model inputs
   or runtime decisions. Split worlds/sessions before deriving samples. Define
   the physical crossing reference consistently for synthetic and real truth.
5. Replay the actual causal decision/event path. Include expiry and settlement
   in latency; clip boundaries are censored observations, not automatic deaths.
   Settle runtime evidence without actor truth, then score emitted events against
   truth. Distinguish sensor unobservability from sequence-policy omissions.

Motion libraries or licensed motion-capture clips are welcome if they reduce work.
Pin provenance/license and map them once to the existing keypoint schema. They are
offline data sources, not runtime dependencies. A photorealistic renderer, game
engine, or learned motion generator is not required to synthesize numeric evidence.

Known gaps to resolve or explicitly measure before claiming Stage A complete:

| Baseline limitation | Required correction/evidence |
| --- | --- |
| Fixed repeating gait, scripted paths, limited anatomy | Diverse coherent movement, including aisle turns and arm-only box expansion |
| Pose attached via known detector row | Independent pose candidates through `person/yolo_pose_frame.py:match_pose_to_tracks` |
| Approximate crowd occlusion and provisional pose noise | Reviewed real residuals; wrong-assignment and correlated-failure stress tests |
| Unverified inside FOV; pitch sensitivity off by default | Constrain installed geometry; report remaining uncertainty |
| Event metrics merge positives by actor truth; end time is last observation | Runtime-only settlement and actual emission timestamps |
| Identical start/end windows can have conflicting labels collapsed to positive | Explicit prediction semantics; expose ambiguity instead of resolving it with truth |
| Timing features clip gaps above one second | Distinguishable elapsed time within the bounded history |

Stage A is complete when reproducible examples and focused tests cover these
boundaries, exact failures can be inspected without rerunning everything, and the
same causal sequence/event path accepts synthetic and recorded observations.
A passing generator test is not proof of realistic simulation. Update this gap
table as fixes land; do not leave resolved deficiencies as permanent warnings.

## Stage B: train, diagnose, qualify

Generate a stratified dataset, train the tiny control, inspect exact failures,
improve data/representation, and compare the bounded two-camera candidate. Use
learning curves to justify more data or compute. Separate training, development,
and untouched evaluation; a holdout used to fix the model becomes development
data. Save full failure references, not only aggregate accuracy or a short preview.

Attribute failures to visibility/detection, SFSORT, pose association, sequence
construction, classification, or event handling. Report total event precision and
recall separately from observable-event recall, plus false events per hour,
duplicates, wrong direction, and actual delay. Slice by crowding, direction,
dropout, short tracks, and camera availability. Missing observability stays in
the total product denominator. Report named attribution separately from crossing.

The Jetson is the production target. Laptop work is editing, tests, and parity;
production validation and performance claims must be measured on the Jetson.
Use `dev.ps1 jetson ...`, reuse workload/soak tools, and restore the running
pipeline after exclusive compute work. Read [shared engineering](engineering.md)
before changing perception, scheduling, recording, or shared validation.

Start with the simplest small-model runtime, including single-thread CPU if suitable.
Choose CPU versus an existing GPU/TensorRT route from measured whole-Jetson latency,
memory, power, thermal behavior, and production cadence. TensorRT is an option,
not a requirement or a second model service. Include transfers and launch overhead.
No FIFO backlog, waiting across camera ticks to fill batches, unbounded state, or
new camera/model owner. Export after the model is useful; verify numerical and
event parity before promotion.

Production Passage stays disabled until reviewed installed-camera event evidence
and whole-device gates pass. Synthetic scores alone never authorize promotion.
Freeze acceptance criteria and evaluation inputs before opening candidate results;
do not lower the bar or add exceptions to make a failing run pass.

## Historical evidence, not a backlog

| Historical work | Lesson that still applies |
| --- | --- |
| V30/V32, scene models, parity/state machines, learned appearance/ReID | Retired designs, not pieces to assemble into this model. Preserve reproducibility without restoring their runtime or acquisition policy. |
| Retired V32 prospective cohort | Its closure was ineligible for original-policy scoring. More frozen artifacts do not turn incomplete truth into valid acceptance evidence. |
| `destination_border_clearance_v1` | Rejected for production qualification **without scoring**, not demonstrated inaccurate. Do not cite it as a measured accuracy failure. |
| Old smoke reports and saved tracker IDs | Earlier schemas and tracker behavior are development history; rerun current code and verify metadata compatibility before making current claims. |

Frozen receipts remain under `pipeline/validation/experiments/passage_research/frozen/`.
`production_profile.py` and other hash-bound sources stay byte-for-byte intact.
`validate passage-history` and `validate pilot-passage` are historical tools only.
Consult a specific artifact to answer a specific question; do not reread or revive
the archive as the default development loop. Keep future decisions here as concise
evidence-backed rows, replacing stale notes rather than accumulating baggage.
