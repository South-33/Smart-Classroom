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
        +----> shared physical-continuity state
        |      (tracker/motion first; optional soft appearance evidence)
        |
        +----> pose/keypoints + shared recent-pose halo
        |      (only when already justified by the normal pipeline)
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
- **Pose** supplies close-person geometry and face opportunity. One shared capture-time TTL/halo may preserve "recently posed" through short estimator flicker; it does not create people, coast missing tracker observations, or own identity.
- **AdaFace + PAD** own hard enrolled identity. Face evidence may verify or replace provisional continuity after the fact.
- **PassageNet** owns the physical transfer decision. It does not own identity.
- **Identity attachment** is downstream and fail-closed. Wrong person is worse than anonymous.

### One physical-continuity owner

Do not make learned ReID a prerequisite for passage. Current production continuity is SFSORT plus a conservative same-camera CPU appearance cue that can restore only short-lived face-backed provisional identity after a tracker break or ambiguity. `body_reid.enabled=false` disables the learned PersonViT runner, not this soft continuity path. Passage consumes shared tracker/continuity state and must remain valid when body appearance is absent or uncertain.

The current learned `BodyReidQueue` periodically refreshes visible tracks, which is broader than the actual identity-recovery need. Keep it disabled in normal production. If future face-confirmed ambiguity/fragmentation evidence proves the CPU floor insufficient, evaluate at most one learned model as a bounded **event-triggered** second-stage fallback after cheaper evidence abstains. PersonViT is the existing reference; a small model such as OSNet x0.25 may be a challenger. Neither is selected for normal production today, and neither may become hard identity.

The spent evidence does not answer that residual question yet: the first-class ambiguity census covers 2,886 track rows, with 618 rows carrying association telemetry, but contains zero ambiguous tracker rows or episodes and therefore zero later-face-confirmed ambiguity outcomes. Generic ReID pair similarity is not a substitute. For the passage successor, start without learned ReID and add an optional continuity feature only if a frozen experiment shows material occurrence benefit without wrong-person coupling or whole-system cost regression.

## PassageNet recommendation

Use a **small causal temporal scene model** if a successor is eventually justified. The compact five-state parity GRU over the fixed-camera feature-v2 stream is the frozen feature-only control, not a promotion candidate. Its exact bytes passed the old fresh coherent synthetic gate but failed corrected spent-real transfer, and smaller aggregate variants, startup suppression, corrected-real fine-tuning, and a final near-jamb synthetic rescue did not generalize. The rescue still scored 2/5 matched with 3 false events (F1 0.40) on the six current-tracker spent sessions. The synthetic camera model is also materially mismatched to installed observations: its nominal FOV was not truly calibrated and it has no camera pitch. Treat old synthetic passes as curriculum evidence, not installed-camera qualification. A direct-occurrence causal TCN was already tested on the same spent task and lost badly on recall/safety, so do not train another architecture merely because it looks simpler on paper.

The first feature contract should use only information that already exists or can be produced once and shared:

- per-camera source timestamp/health and fixed camera role;
- tracked bbox center/size/foot position and detector confidence;
- short motion history such as velocity, direction, track age, visible/missing state;
- SFSORT association quality/ambiguity metadata;
- current-pose presence/confidence plus recent-pose age/halo state, with landmarks/orientation only when already available and useful;
- optional anonymous continuity relationships or appearance summaries when already available;
- masks for missing tracks/features.

Do **not** feed enrolled names, student IDs, synthetic actor IDs, truth labels, or attendance state. Do not make raw face identity a passage feature. Prefer compact ReID relationship features over asking PassageNet to relearn identity from raw 384-D body embeddings unless a frozen experiment proves the raw embeddings materially improve the full task without lookalike failures.

PassageNet consumes shared features; it does not demand extra pose, PAD, or face calls just to fill its tensor. The successor is activated only for a current or recently posed tracked person, because pose is the shared close-camera witness. The shared continuity policy currently uses a 200 ms capture-time halo, measured from current-tracker installed-camera replay where the longest bounded valid-pose-to-valid-pose availability gap on a continuously visible pose-eligible track was 200 ms. The halo is cleared immediately if the tracker observation itself disappears, so it cannot turn retained missing-track memory into a visible close person. Once the halo expires, passage does not keep running merely from stale pose state. YOLO/tracker history remains the main physical transfer evidence inside that active window. Any future decision to change the halo or increase pose/ReID work for passage needs a separate whole-Jetson benefit/cost qualification.

The current successor boundary is simpler. `ContinuityOwner` publishes bounded anonymous tracker/motion state and the shared recent-pose halo without requiring a learned embedding history. `SceneFeatureStream` may carry optional continuity relations when they already exist, but the passage decision must not synchronously request them. Frozen V32 still owns its historical sparse PersonViT schedule when explicitly enabled for fallback/regression. Root production keeps both learned body ReID and passage disabled, so no PersonViT work runs merely to support shadow infrastructure.

The current-trace relation audit rebuilt PersonViT caches from the exact tracker traces used by the final spent feature control and the already-spent videos. All six sessions had complete V32-selected cache coverage with zero selected-key misses. Relation evidence appeared in all five corrected truth windows, all three feature-GRU false-decision windows, and ordinary negative-session activity. Similarity distributions overlapped substantially, so there is still no defensible same-person or passage threshold. Some endpoint freshness, geometry, and motion fields were causally different at failure points, which justified one pre-frozen small residual test.

That residual test is now closed. A 2,685-parameter permutation-invariant relation-set adapter kept the 686-D GRU and transition model completely frozen, returned the exact base logits when relations were absent, and was evaluated by six-fold leave-one-session-out on the spent sessions. It produced the same aggregate result as the frozen base on those exact traces: 2/5 matched, 3 false, F1 0.40; both zero-truth sessions stayed quiet. Its frozen plan forbids width/seed/loss/epoch/pooling/threshold rescue, so do not continue that family. Shared body continuity remains useful infrastructure and optional evidence, not a qualified PassageNet input.

The best spent-screen occurrence candidate was `destination_border_clearance_v1`, which withholds destination `emerge_handoff` evidence until the same raw destination track clears the doorway-side raster edge. It preserved all 5/5 truth matches and removed the one false event on the six spent current-tracker sessions, with no score change across the 96-world V31 historical safety screen. Those remain development results only. The installed-camera predecessor cohort was retired before its candidate-blind exhaustive truth gate became score-ready, so this candidate has now been **rejected for production qualification without scoring**. That is not an accuracy failure. Candidate output was never opened. Any future passage candidate starts from a new candidate-blind prospective contract rather than repairing or scoring the retired V32 cohort. Learned ReID is not a prerequisite.

Train the temporal model to own event state, not to emit a pulse that later needs a pile of cooldown/dwell/NMS rules. The target remains one decision: `no_transfer`, `A_to_B`, `B_to_A`. If repeated-event suppression or timing semantics are required, they should be part of the model/state formulation or one fixed event interface, not a growing post-hoc heuristic stack.

## Runtime and workload contract

Logical dependency and physical scheduling are different. Passage follows shared tracker/pose state and does not wait for identity work. If a learned body fallback is ever qualified later, it may run only when an unresolved ambiguity requests it and must never stall the camera tick.

Recommended target scheduling:

```text
critical latest-only camera tick
  -> detector GPU
  -> SFSORT CPU
  -> pose GPU when eligible
  -> update bounded pose-halo / feature histories
  -> tiny PassageNet decision only for current/recent-pose activity

slack / deadline-aware work
  -> PAD / AdaFace
  -> optional ambiguity-triggered body embedding only if a future policy qualifies it
  -> enrollment/background ancillary work
```

PassageNet consumes tracker/motion/pose state first and may consume optional continuity evidence that already exists; it must not wait for a fresh ReID embedding or face result. Capture stays independent, both-camera inference remains latest-only, and nothing waits across camera ticks to fill a larger batch.

The successor has a **hard latency contract**, not just an accuracy target. On the installed Jetson, the accepted hard workload should keep PassageNet model inference at or below **1 ms p95** and the entire passage-owned critical section (feature packing/history update + model + event-state update, excluding detector/tracker/pose work that already exists) at or below **2 ms p95**. If that budget is missed, shrink/change the model or move work off the critical path before considering promotion. Do not hide ReID, pose, face, image resize/copy, or synchronization time outside the passage metric to make the number look smaller.

PassageNet must add **no new pixel pipeline**: no passage-only image decode, resize, crop model, CUDA upload, detector, pose network, or body-ReID call. It consumes bounded numeric features already produced by shared perception. Missing optional ReID/pose evidence is represented by masks/staleness, not by synchronously generating the missing feature.

Default compute placement for the successor is:

- **GPU/TensorRT:** YOLO, pose, PAD/AdaFace, and initially PassageNet. A body embedding model belongs here only if one ambiguity-triggered fallback is separately qualified later.
- **CPU:** SFSORT, feature/history bookkeeping, geometry normalization, identity/event resolution, IPC/recording orchestration.

PassageNet should be small enough that GPU inference is negligible relative to detector/pose. Still benchmark a CPU runtime once if the model is tiny: promote whichever placement improves **whole-system** Jetson p95/throughput/power, not whichever has the prettiest isolated model latency. Do not add concurrent CUDA streams for critical models unless a Jetson validation run proves a full-system win; current shared GPU contexts are intentionally serialized. The promotion report must include model size, runtime memory, isolated B1 latency, passage-owned p50/p95, camera-cycle p50/p95, sustained pair FPS, board power, and thermals.

For body ReID, start from the already-qualified sparse policy rather than running every person every frame. Frozen V32 uses endpoint-demand 100 ms hot refresh, a 400 ms hold, 10 s cold/history refresh, and max batch 8 when that fallback is explicitly enabled. Those settings are reference evidence for the ReID migration, not an invitation to tune cadence as a passage rescue. A future shared ReID scheduler may change them only through whole-runtime qualification.

## Production today

The architecture above is the **successor target**, not a claim that it is already deployed. Root `config.json` currently keeps passage disabled. Frozen V32, derived from V30, is preserved only as a historical/reference implementation for replaying old evidence. It is not the production fallback to restore. Recognition retains its conservative CPU appearance-provisional recovery. The feature-only successor branch and the first frozen shared-body residual adapter failed their spent-real screens. `destination_border_clearance_v1` looked better on spent/historical screens but was explicitly rejected for production qualification without scoring because the retired installed-camera cohort never became candidate-blind truth-ready. The production-safe result is therefore passage off, learned Body ReID off, and the old audit schedule paused. A future passage attempt requires a new frozen prospective contract and fresh evidence.

The current V32 timing is explicitly **not** the successor budget. A Sep-14 live 30 s snapshot showed `passage_ms` around 0.76 ms p50 but 10.25 ms p95; the sparse synchronous PersonViT calls were 3.87 ms p50 / 6.62 ms p95 for the calls that ran. That is acceptable as evidence about the current frozen implementation, not as a design target. The successor should remove that ReID wait from the passage critical path rather than trying to make the temporal classifier fit inside the remaining tail.

Root `config.json` remains the only production policy. The production engine now refuses to start if `passage.enabled=true` because no passage implementation is production-qualified. Historical/research tools may still parse explicitly enabled old configs so frozen V30/V32 evidence remains reproducible, but those configs cannot start the live engine. Do not bind a future passage evaluation to the whole mutable root config. Freeze the candidate implementation plus the narrow passage inputs, geometry, timing fields, and any model/profile artifacts that the candidate actually consumes. Reopen the live-engine gate only after that successor is qualified.

The installed-camera V32 prospective cohort is retired and sealed. Validation-audit scheduling is durably paused, resuming collection requires a new prospective policy, and the retirement closure is explicitly ineligible for original-policy scoring. Do not resume the old audit schedule, repair the old V32 runtime binding, or open its candidate output. Use:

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

Training data must contain coherent two-camera hard negatives: pass-by, retreat, stand-at-door, same-side disappearance/reappearance, two people close together, simultaneous opposite directions, tracker fragmentation/ID switches, occlusion, detector gaps, slow/fast crossings, and partial single-camera visibility. Installed source-time skew and the fixed installed camera geometry belong in the simulator because they are runtime facts, not threshold tuning.

Arbitrary cross-world camera splices are **diagnostics, not zero-event truth**. If Camera A from one world and Camera B from another each contain a locally plausible same-direction crossing, an anonymous feature-only model has no observation that proves the two halves came from different people/worlds. Even label-incompatible splices are not guaranteed observable negatives because one camera can contain a locally crossing-like retreat/disappearance. Keep splice tests to expose one-camera shortcuts and representation dependence, but score production safety on coherent same-world negatives and fresh synchronized real footage. Do not train arbitrary cross-world splices to `no_transfer` as a generic fail-closed auxiliary target.

Use production SFSORT and production-like timestamps/features when generating training caches. Synthetic actor IDs may construct labels and diagnostics only. Keep camera health/source-tick presence distinct from "no person visible" so missing-camera and healthy-empty states cannot collapse to the same input.

Do not rescue a failed formulation by sweeping confidence thresholds, cooldowns, dwell times, dedup/NMS windows, random seeds, or narrow geometry constants. Change data or model structure for a reason, freeze the new recipe, then test it once. The normal output rule should be the model's fixed discrete decision, not a hand-tuned probability threshold found on a holdout.

Keep untouched evidence untouched. The fresh 78-identity Market appearance holdout remains sealed for appearance work. The materially new destination-border-clearance candidate and its independent installed-camera evaluation plan were frozen on 2026-09-15 before the prospective cohort status was queried. The original Windows-local plan digest recorded by its correction receipt is `4002e50a92560359715a7abe1d6d74a5bd5eaa1db72b2b4761ab86276cc23af4`; Git-normalized LF bytes in the repository hash to `3975c7f180371cbacee066780fa2d9943dd7c8f470cae60e5655ee6251cce056`, so the historical receipt intentionally fails closed against a fresh checkout and must not be silently rewritten. Unit tests use a temporary re-bound copy when testing later rejection gates. Its candidate output was never opened. Because the predecessor cohort was retired as qualification-ineligible with one required performance session still lacking exhaustive camera-only truth, the candidate was rejected for production qualification without scoring. The immutable disposition is `pipeline/validation/experiments/passage_research/frozen/destination_border_clearance_v1_production_rejection_without_scoring_v1.json`, SHA-256 `ad9dee91b5ad92b7ecd6e479e1609e3b07c8934807a4b55cc25cbf542d4695c6`. Spent datasets remain useful for development and regression only.

## Scoring and acceptance

Score **physical occurrence** and **identity attachment** separately.

Physical occurrence uses one-to-one direction/time matching of anonymous events. It answers only whether an entry/exit happened. A physically correct anonymous crossing is not a miss because PersonViT or face identity was uncertain.

Identity scoring is a second ledger for events on which the system claims a person. Wrong-person attachment is a hard failure; abstention is allowed. Face verification remains the only route to hard enrolled identity. A provisional body-ReID link never becomes access authorization or hard attendance identity by itself.

Do not weaken the existing safety bar when the successor is evaluated: precision at least 98%, two-sided Wilson recall lower-95 at least 80%, zero wrong-direction events, zero wrong-person identity attachments, explicit hard-negative coverage, and no unclassified event interval in the scored denominator. A successor also needs representative Jetson throughput, p95 latency, memory, power, thermal, and recording checks before production promotion.

The old V32 prospective flow is terminated. Its final guarded state is:

```text
status
  -> paused_retired_cohort
  -> qualification-ineligible retirement closure
  -> destination_border_clearance_v1 rejected without scoring
  -> production passage remains disabled
```

Do **not** run `score-prospective` on that retired cohort. Candidate output stays closed. Quiet scouting was never negative truth, and retirement does not turn unresolved media into negative labels. Only continuous >=15 FPS independently sampled audit media reviewed at every saved frame can establish crossing absence for a formal denominator; 2 FPS background remains positive-discovery/context evidence only. A future candidate must establish that truth under a newly frozen prospective contract before any candidate output is opened.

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
| Passage-private learned ReID or a second learned ReID runner | Do not add this. Passage starts from shared tracker/continuity state and does not require learned appearance. |
| Always-on OSNet alongside PersonViT | Do not run both. Periodic learned ReID is currently disabled; if real ambiguity evidence reopens the stage, test at most one event-triggered learned fallback against the CPU floor and PersonViT reference. |
| Body appearance as hard identity | Rejected. Body ReID is provisional continuity only; face owns enrolled identity. |
| Identity confidence as a prerequisite for physical crossing | Rejected. Occurrence and identity are separate outputs. |
| Single-local-track crossing classifier | Too brittle to tracker fragmentation. The successor is a two-camera scene/tracklet temporal model. |
| Large joint event/identity decoder or appearance-owned cross-camera identity | Rejected by wrong-person failures. Keep the physical event objective anonymous and attach identity afterward. |
| Motion/meta pair scorer plus PersonViT similarity summaries; full-sequence/monotonic PersonViT relation scorers | Rejected on spent/fresh safety screens. Do not threshold-rescue them. Frozen receipts remain under `pipeline/validation/experiments/passage_research/frozen/`. |
| Arbitrary cross-world A/B splice as a zero-event safety gate | Rejected. The composite is not one coherent physical world and may be observationally indistinguishable from a real anonymous transfer. Retain splice emissions as a shortcut diagnostic only. |
| Feature-only fixed-camera feature-v2 parity GRU | Keep as the frozen control only. Exact bytes passed fresh coherent synthetic but failed corrected spent-real transfer; smaller aggregates, startup suppression, and corrected-real fine-tuning did not generalize. Do not threshold/cooldown/NMS/seed rescue it. The next development path may use the shared bounded body-relation channel, while prior private appearance-relation models remain rejected. |
| Settled V32 appearance-conditioned entry override | Rejected on spent PRID: 101/118 physical matches and legacy false events. Do not tune lag/appearance/physical thresholds around it. |
| Fixed installed handoff zones on randomized synthetic cameras | Invalid benchmark. Synthetic camera geometry must derive its own validation calibration. |
| 2 FPS footage as negative/recall evidence | Rejected. It may preserve visible positives/context but cannot establish absence. |
| Manual V9 controlled capture as the normal iteration loop | Not the default. Keep it only for a future explicit formal-certification need. |
| Durable known roster as physical occupancy | Rejected. Current inside tracks own physical presence. |

## Promotion and cleanup rules

- Root `config.json` is the only live policy. Do not add another passage config, mode selector, or compatibility switch for a research candidate.
- Production has one detector, one tracker, one shared physical-continuity owner, one pose path, one face-ID path, and eventually one passage implementation. At most one learned body-ReID model may exist if future evidence qualifies an event-triggered fallback; model execution must not be duplicated.
- A threshold belongs to exactly one layer. Do not copy detector/tracker/ReID/identity thresholds into PassageNet or vice versa.
- Keep histories bounded and latest-only. No FIFO camera backlog, no wait-to-fill batching, no ghost background inference.
- Preserve frozen evidence and reproducible research code, but delete disposable probes and dead production compatibility once a successor is promoted.
- When PassageNet replaces V32, remove old production-selectable passage branches/flags after replay tools can still reproduce historical frozen evidence. Do not keep dual live implementations "just in case."
- Update this file to describe the promoted architecture, not every experiment that led to it. Detailed receipts stay frozen elsewhere.
