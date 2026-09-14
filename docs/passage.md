# Passage detection

This is the canonical engineering guide for SmartCampus doorway passage detection. Keep it short and current. Detailed experiment receipts belong in `pipeline/validation/experiments/passage_research/frozen/` and Git history, not in this file.

## Product contract

Passage uses **exactly two fixed installed cameras on the Jetson**: Camera A is inside and Camera B is outside. It reuses the normal perception pipeline and outputs one physical result: `no_transfer`, `A_to_B`, or `B_to_A`. Product mapping is fixed: `A_to_B -> exit`, `B_to_A -> entry`.

A physical crossing and a person's identity are separate claims. Passage occurrence must remain valid when face recognition is unavailable and when body ReID is uncertain. Identity may be attached later when there is exact, unambiguous evidence; otherwise the event stays anonymous. Never make uncertain identity evidence veto a valid physical crossing.

The successor must not create a second vision stack. No passage-private detector, pose model, face model, camera owner, or second full-body ReID runner. No mmWave/radar, third camera, beam/contact/door sensor, smart-lock side channel, or camera relocation/re-aim as the passage solution. Synthetic actor IDs and exact crossing truth are labels/scoring data only and must never enter runtime features.

## Target architecture

The intended system is one shared perception path plus one small temporal passage model:

```text
Camera A + Camera B
        |
        v
YOLO26n person detection
        |
        v
camera-local SFSORT tracks
        |
        +----> shared body-continuity / ReID evidence
        |      (soft, provisional, sparse, cache-backed)
        |
        +----> pose/keypoints when already justified by the normal pipeline
        |
        +----> face opportunity -> PAD -> AdaFace
        |
        v
short causal two-camera feature history
        |
        v
PassageNet
  no_transfer / A_to_B / B_to_A
        |
        v
optional exact identity attachment
```

Responsibilities stay narrow:

- **YOLO** establishes current person observations.
- **SFSORT** owns short-term camera-local tracking. It remains YOLO-only; ReID, pose, face, and passage never alter SFSORT association.
- **Body ReID** is soft continuity evidence for track fragmentation, reappearance, and cross-camera ambiguity. It may create a provisional anonymous continuity token, but never a hard enrolled identity.
- **Pose** supplies physical geometry/motion features and face opportunity. It does not create people or identity.
- **AdaFace + PAD** own hard enrolled identity. Face evidence may verify or replace provisional continuity after the fact.
- **PassageNet** owns the physical transfer decision. It does not own identity.
- **Identity attachment** is downstream and fail-closed. Wrong person is worse than anonymous.

### One body-ReID owner

Do not run PersonViT plus OSNet plus the old CPU body cue as parallel production identity systems. The target is one shared body-continuity service whose output can be consumed by recognition and passage without duplicate model calls.

PersonViT-S/16 is the current quality baseline because it is already integrated, TensorRT-qualified, and has stronger matching/long-gap recovery than the cheaper OSNet-AIN comparison in the SOMA work. OSNet-AIN is an efficiency challenger, not the default replacement. Before changing the model, compare the same installed-camera fragmentation/lookalike/handoff evidence and measure whole-system Jetson cost: false merges, same-person recovery, GPU time, CPU time, memory, p95 camera-cycle latency, throughput, power, and thermals. Do not choose from a generic ReID leaderboard or isolated GFLOPs alone.

The existing cheap CPU appearance-provisional matcher is migration debt once shared learned body continuity is qualified. Do not extend it or create new dependencies on it. Remove it only when the shared ReID path has proven equal-or-better identity safety and continuity on the installed-camera evidence; until then it remains current production behavior, not the long-term architecture.

## PassageNet recommendation

Start with a **small causal temporal scene model**, preferably a compact temporal-convolution network before trying a transformer or large recurrent/event-query design. The task is temporal but the cameras and geometry are fixed, so the model does not need a general video foundation model.

The first feature contract should use only information that already exists or can be produced once and shared:

- per-camera source timestamp/health and fixed camera role;
- tracked bbox center/size/foot position and detector confidence;
- short motion history such as velocity, direction, track age, visible/missing state;
- SFSORT association quality/ambiguity metadata;
- pose landmarks/orientation/confidence when already available;
- body-ReID continuity relationships or similarity summaries when available;
- masks for missing tracks/features.

Do **not** feed enrolled names, student IDs, synthetic actor IDs, truth labels, or attendance state. Do not make raw face identity a passage feature. Prefer compact ReID relationship features over asking PassageNet to relearn identity from raw 384-D body embeddings unless a frozen experiment proves the raw embeddings materially improve the full task without lookalike failures.

PassageNet consumes shared features; it does not demand extra pose, PAD, or face calls just to fill its tensor. If pose or ReID evidence is not available for a tick, represent that explicitly with masks/state. Any future decision to increase pose/ReID work for passage needs a separate whole-Jetson benefit/cost qualification.

Train the temporal model to own event state, not to emit a pulse that later needs a pile of cooldown/dwell/NMS rules. The target remains one decision: `no_transfer`, `A_to_B`, `B_to_A`. If repeated-event suppression or timing semantics are required, they should be part of the model/state formulation or one fixed event interface, not a growing post-hoc heuristic stack.

## Runtime and workload contract

Logical dependency and physical scheduling are different. Body ReID may logically follow the tracker while physically running only when due. Do not stall the camera tick merely to make the diagram sequential.

Recommended target scheduling:

```text
critical latest-only camera tick
  -> detector GPU
  -> SFSORT CPU
  -> pose GPU when eligible
  -> update bounded feature histories
  -> tiny PassageNet decision

slack / deadline-aware work
  -> due body-ReID embeddings, stored in a latest-valid cache
  -> PAD / AdaFace
  -> enrollment/background ancillary work
```

PassageNet consumes the newest valid body-continuity evidence that exists; it must not wait for a fresh ReID embedding or face result. Capture stays independent, both-camera inference remains latest-only, and nothing waits across camera ticks to fill a larger batch.

The successor has a **hard latency contract**, not just an accuracy target. On the installed Jetson, the accepted hard workload should keep PassageNet model inference at or below **1 ms p95** and the entire passage-owned critical section (feature packing/history update + model + event-state update, excluding detector/tracker/pose work that already exists) at or below **2 ms p95**. If that budget is missed, shrink/change the model or move work off the critical path before considering promotion. Do not hide ReID, pose, face, image resize/copy, or synchronization time outside the passage metric to make the number look smaller.

PassageNet must add **no new pixel pipeline**: no passage-only image decode, resize, crop model, CUDA upload, detector, pose network, or body-ReID call. It consumes bounded numeric features already produced by shared perception. Missing optional ReID/pose evidence is represented by masks/staleness, not by synchronously generating the missing feature.

Default compute placement for the successor is:

- **GPU/TensorRT:** YOLO, pose, PersonViT (or the eventually qualified replacement), PAD/AdaFace, and initially PassageNet.
- **CPU:** SFSORT, feature/history bookkeeping, geometry normalization, identity/event resolution, IPC/recording orchestration.

PassageNet should be small enough that GPU inference is negligible relative to detector/pose. Still benchmark a CPU runtime once if the model is tiny: promote whichever placement improves **whole-system** Jetson p95/throughput/power, not whichever has the prettiest isolated model latency. Do not add concurrent CUDA streams for critical models unless a Jetson validation run proves a full-system win; current shared GPU contexts are intentionally serialized. The promotion report must include model size, runtime memory, isolated B1 latency, passage-owned p50/p95, camera-cycle p50/p95, sustained pair FPS, board power, and thermals.

For body ReID, start from the already-qualified sparse policy rather than running every person every frame. Current V32 uses endpoint-demand 100 ms hot refresh, a 400 ms hold, 10 s cold/history refresh, and max batch 8. Those are the current production baseline, not an invitation to tune cadence as a passage rescue. A future shared ReID scheduler may change them only through whole-runtime qualification.

## Production today

The architecture above is the **successor target**, not a claim that it is already deployed. Production still runs frozen V32, derived from V30, with passage-private PersonViT stabilization plus the existing hand-built endpoint/pairing/physical logic. Recognition also still has its conservative CPU appearance-provisional recovery. Do not add another appearance mechanism while this migration is pending.

The current V32 timing is explicitly **not** the successor budget. A Sep-14 live 30 s snapshot showed `passage_ms` around 0.76 ms p50 but 10.25 ms p95; the sparse synchronous PersonViT calls were 3.87 ms p50 / 6.62 ms p95 for the calls that ran. That is acceptable as evidence about the current frozen implementation, not as a design target. The successor should remove that ReID wait from the passage critical path rather than trying to make the temporal classifier fit inside the remaining tail.

Root `config.json` remains the only production policy. `production_profile.py` selects the live passage profile. Historical/research candidates are not selectable live modes.

The current installed-camera V32 prospective cohort remains sealed under the active frozen policy. Do not open or reuse it for successor training. Use:

```powershell
.\dev.ps1 validate pilot-passage status
```

for the live cohort state. Do not copy changing cohort counts into this document.

## Training and research contract

The development loop is intentionally simple:

```text
reality-like two-camera data
  -> production-like feature stream
  -> train one passage model
  -> spent development screens
  -> fresh synthetic transfer
  -> untouched real two-camera validation
  -> Jetson whole-system qualification
  -> promote or reject
```

The shared synthetic front door is `pipeline/validation/experiments/passage_research/synthetic_curriculum.py`. Its current 1x curriculum has 4,200 deterministic worlds, 3,780 crossings balanced 1,890/1,890 entry/exit, and 1,620 zero-truth worlds. Extend randomized families/parameter ranges there instead of creating a new one-off generator for every miss.

Training data must contain hard negatives: pass-by, retreat, stand-at-door, same-side disappearance/reappearance, two people close together, simultaneous opposite directions, tracker fragmentation/ID switches, occlusion, detector gaps, slow/fast crossings, partial single-camera visibility, similar clothing/lookalikes, and unrelated-camera counterfactuals. Installed source-time skew and camera-geometry uncertainty belong in the simulator because they are runtime facts, not threshold tuning.

Use production SFSORT and production-like timestamps/features when generating training caches. Synthetic actor IDs may construct labels and diagnostics only. Keep camera health/source-tick presence distinct from "no person visible" so missing-camera and healthy-empty states cannot collapse to the same input.

Do not rescue a failed formulation by sweeping confidence thresholds, cooldowns, dwell times, dedup/NMS windows, random seeds, or narrow geometry constants. Change data or model structure for a reason, freeze the new recipe, then test it once. The normal output rule should be the model's fixed discrete decision, not a hand-tuned probability threshold found on a holdout.

Keep untouched evidence untouched. The fresh 78-identity Market appearance holdout and the installed V32 prospective cohort stay sealed until a materially new candidate and evaluation plan are frozen. Spent datasets may be used for iteration but can no longer support a fresh claim for a changed model.

## Scoring and acceptance

Score **physical occurrence** and **identity attachment** separately.

Physical occurrence uses one-to-one direction/time matching of anonymous events. It answers only whether an entry/exit happened. A physically correct anonymous crossing is not a miss because PersonViT or face identity was uncertain.

Identity scoring is a second ledger for events on which the system claims a person. Wrong-person attachment is a hard failure; abstention is allowed. Face verification remains the only route to hard enrolled identity. A provisional body-ReID link never becomes access authorization or hard attendance identity by itself.

Do not weaken the existing safety bar when the successor is evaluated: precision at least 98%, two-sided Wilson recall lower-95 at least 80%, zero wrong-direction events, zero wrong-person identity attachments, explicit hard-negative coverage, and no unclassified event interval in the scored denominator. A successor also needs representative Jetson throughput, p95 latency, memory, power, thermal, and recording checks before production promotion.

For the active V32 prospective cohort, stay on the guarded flow:

```text
status
  -> cycle
  -> freeze confirmed positive truth
  -> earliest required exhaustive cleanup only
  -> close at the frozen truth target
  -> score-prospective
  -> explicit linkage review
  -> acceptance-status
```

Candidate output stays closed until camera-only truth and chronology are complete. Quiet scouting is never negative truth. Only continuous >=15 FPS independently sampled audit media reviewed at every saved frame can establish crossing absence for the formal denominator; 2 FPS background remains positive-discovery/context evidence only.

## Downstream semantics

Physical room presence, identity, attendance, and door access remain different concerns.

- Current inside-camera tracks are the physical-presence signal for room automation. A durable name cannot keep an otherwise empty room occupied.
- Attendance is known-person only. Anonymous passage events may support physical occurrence/diagnostics but do not create a named attendance row.
- A later exact-track face result may attach identity to an existing passage event. Conflicting face evidence removes/rejects the provisional identity rather than rewriting the physical event.
- Door access uses current authorized face/role evidence and never trusts body ReID or durable passage occupancy as authorization.
- Camera outage/stale input fails closed or pauses downstream automation; it does not invent an entry/exit.

## Decisions we do not want to repeat

| Idea | Decision |
| --- | --- |
| Extra sensors, camera changes, or a second passage vision stack | Out of scope. Improve the two-camera data/model/features instead. |
| Passage-private body ReID plus additional global body ReID | Do not add this. The target is one shared body-continuity service. |
| OSNet alongside PersonViT | Do not run both. PersonViT is the current quality baseline; OSNet is only a replacement candidate if installed-camera safety and whole-Jetson cost both win. |
| Body appearance as hard identity | Rejected. Body ReID is provisional continuity only; face owns enrolled identity. |
| Identity confidence as a prerequisite for physical crossing | Rejected. Occurrence and identity are separate outputs. |
| Single-local-track crossing classifier | Too brittle to tracker fragmentation. The successor is a two-camera scene/tracklet temporal model. |
| Large joint event/identity decoder or appearance-owned cross-camera identity | Rejected by wrong-person failures. Keep the physical event objective anonymous and attach identity afterward. |
| Motion/meta pair scorer plus PersonViT similarity summaries; full-sequence/monotonic PersonViT relation scorers | Rejected on spent/fresh safety screens. Do not threshold-rescue them. Frozen receipts remain under `pipeline/validation/experiments/passage_research/frozen/`. |
| Fused scene GRU/toggle candidates | Rejected in tested forms because rare invented/duplicate events and unrelated-camera shortcuts remained. Do not rescue with cooldown/dwell/NMS/seed sweeps. |
| Settled V32 appearance-conditioned entry override | Rejected on spent PRID: 101/118 physical matches and legacy false events. Do not tune lag/appearance/physical thresholds around it. |
| Fixed installed handoff zones on randomized synthetic cameras | Invalid benchmark. Synthetic camera geometry must derive its own validation calibration. |
| 2 FPS footage as negative/recall evidence | Rejected. It may preserve visible positives/context but cannot establish absence. |
| Manual V9 controlled capture as the normal iteration loop | Not the default. Keep it only for a future explicit formal-certification need. |
| Durable known roster as physical occupancy | Rejected. Current inside tracks own physical presence. |

## Promotion and cleanup rules

- Root `config.json` is the only live policy. Do not add another passage config, mode selector, or compatibility switch for a research candidate.
- Production has one detector, one tracker, one pose path, one body-ReID owner, one face-ID path, and eventually one passage model. Shared data may have multiple consumers; model execution should not be duplicated.
- A threshold belongs to exactly one layer. Do not copy detector/tracker/ReID/identity thresholds into PassageNet or vice versa.
- Keep histories bounded and latest-only. No FIFO camera backlog, no wait-to-fill batching, no ghost background inference.
- Preserve frozen evidence and reproducible research code, but delete disposable probes and dead production compatibility once a successor is promoted.
- When PassageNet replaces V32, remove old production-selectable passage branches/flags after replay tools can still reproduce historical frozen evidence. Do not keep dual live implementations "just in case."
- Update this file to describe the promoted architecture, not every experiment that led to it. Detailed receipts stay frozen elsewhere.
