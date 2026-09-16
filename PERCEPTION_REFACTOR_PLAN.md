# SmartCampus perception/runtime plan

This is the working execution plan. It is not a frozen implementation spec.

The goal is the best **whole-system sweet spot** on the installed two-camera Jetson. Simpler is preferred because it is easier to reason about, faster to maintain, and usually cheaper to run, but simplicity is not allowed to reduce safety, useful recall, or real end-to-end performance. When two designs are equally good in practice, keep the simpler one. When the more complex design produces a material measured win, keep the complexity that earned its place.

## Current phase lock

The perception/runtime refactor is **qualified in its production-safe form**: learned Body ReID is off, passage is off, and the old V32 validation cohort is retired. This is a terminal architecture decision for this refactor, not a temporary pause waiting for another passage model.

- Root `config.json` keeps passage **disabled** and learned `body_reid` **disabled**.
- The active physical-continuity policy is SFSORT for normal short association plus the existing same-camera CPU appearance cue for temporary face-backed provisional recovery after ambiguity.
- Frozen V32 is historical/reference code only. It is preserved for replaying old evidence and explicit regression fixtures, not as a production fallback to restore.
- The production engine and deployment preflight fail closed if passage or periodic learned Body ReID is enabled. Historical/research configs may still be parsed so old evidence remains reproducible.
- The old installed-camera V32 prospective cohort is sealed and qualification-ineligible. Audit collection remains durably paused. Do not resume or repair that cohort.
- `destination_border_clearance_v1` is the strongest spent-screen passage candidate, but it is rejected for production qualification without scoring because the retired cohort never became candidate-blind truth-ready. Candidate output was never opened.
- A future passage attempt is a new project boundary: freeze a new prospective contract first, gather fresh candidate-blind evidence, then earn whole-Jetson qualification before deliberately reopening the live-engine gate.

## 1. End goal

Build one clean perception pipeline and tune it one stage at a time:

```text
Camera A + Camera B
        |
        v
latest-only preparation
        |
        v
YOLO person detection
        |
        v
camera-local tracker
        |
        +--> cheap camera-local soft appearance recovery when needed
        |        |
        |        +--> optional event-triggered learned fallback only if qualified
        |        +--> UNKNOWN or SOFT provisional continuity
        |
        v
shared pose when the normal close-person gate says it is useful
        |
        +--> pose-present / bounded two-pair tracker pose cache
        |
        +--> face opportunity -> quality/PAD -> AdaFace -> HARD identity
        |
        v
small passage decision over existing numeric features
        |
        +--> no_transfer
        +--> A_to_B  (exit)
        +--> B_to_A  (entry)

preview / recording / status stay asynchronous side outputs
```

There is one owner for each expensive thing. No passage-private YOLO, tracker, pose, ReID, face model, camera path, or duplicate pixel pipeline. `ContinuityOwner` remains an optional anonymous downstream boundary for future passage/learned-continuity work; it is deliberately not instantiated in the current passage-off / learned-ReID-off production path.

## 2. Identity contract

Keep identity simple and conservative:

```text
UNKNOWN
SOFT  "Alice ?"
HARD  "Alice"
```

- **UNKNOWN** means we do not have enough evidence to attach an enrolled identity.
- **SOFT** is allowed only from conservative continuity/body-ReID evidence tied to a previously face-verified lineage. It is temporary and revocable.
- **HARD** comes from accepted face evidence only.
- A body embedding may say "probably the same physical person". It must never become hard enrolled identity by itself.
- When association is ambiguous, prefer unknown/unlocalized over giving the wrong person a name.

This is the intended "two-type ID" behavior: body ReID either abstains or provides a provisional/half identity; face is the final authority.

## 3. Stage-by-stage sweet-spot rule

For every stage, change one thing at a time and measure both correctness and Jetson cost on the same representative recordings.

A stage is settled when:

1. the important real failure cases are covered;
2. a reasonable cheaper/simpler challenger no longer gives a material whole-system win;
3. the chosen implementation works in the real end-to-end Jetson runtime, not just an isolated benchmark;
4. hard scenes degrade gracefully instead of creating camera backlog;
5. the losing production branches can be deleted.

Do not keep tuning because another threshold or model exists. Reopen a settled stage only when downstream evidence exposes a real problem.

## 4. YOLO

YOLO owns person observations. It should stay broad enough that the tracker sees overlap/occlusion context.

Current direction is already strongly qualified:

- shared YOLO26n person detector;
- detector side 640;
- high/new-track tier 0.30;
- low recovery tier 0.05 for existing tracks only;
- no synthetic visible box when YOLO sees nothing;
- fresh A+B work always wins over optional work.

**Status: provisionally settled.** Do not retune detector size/confidence unless a later real recording shows detector evidence itself is the limiting failure.

## 5. Tracker

The tracker owns short camera-local association. ReID, pose, face, and passage do not alter SFSORT matching.

Current SFSORT behavior already has substantial real and Jetson qualification, including low-score recovery and duplicate/nested spawn protection.

**Status: provisionally settled.** Keep SFSORT unless a labelled doorway failure proves the tracker itself is the problem. Do not swap trackers just for a generic MOT score.

## 6. Physical continuity and optional body appearance

The production decision is settled for the upstream architecture: do not run periodic learned Body ReID over every visible person. The actual product need is narrow, camera-local continuity through short detector gaps and ambiguous person-person crossings. SFSORT already owns normal short association and retains lost state for up to 45 frames. Recognition consumes SFSORT association certainty and immediately unlocalizes any hard face identity when that association becomes unsafe. The existing tiny CPU body signature may then restore only a short-lived provisional label tied to a previously face-verified lineage. Face remains the only route back to hard identity. A learned model remains an optional future second-stage fallback only for residual ambiguity/fragmentation after the cheap evidence abstains.

The active policy is therefore:

- SFSORT handles ordinary short detector gaps and track association;
- non-reciprocal or low-margin association fails hard identity closed before a raw-ID swap can donate a name to the wrong body;
- the last clean face-backed body signature may restore a temporary same-camera provisional label after the bodies separate;
- provisional labels are one-to-one across active tracks, expire quickly, and never become hard identity by themselves;
- no cross-camera body identity search is required by the current product path;
- learned Body ReID remains disabled and consumes no production GPU memory or time.

Synthetic contract tests now cover a 10-frame detector disappearance that reuses the same SFSORT raw ID, a symmetric two-person crossing in which association certainty warns before the raw IDs swap physical trajectories, and an end-to-end recognition crossing in which hard Alice/Bob lineages are unlocalized while the cheap cue rebinds only provisional Bob/Alice labels to the swapped raw tracks. The appearance owner also rejects duplicate active claims for the same provisional label. These tests define the intended soft-lock behavior without teaching the tracker identity or letting body appearance become a hard name.

The spent-only learned-ReID evidence remains useful as a reopening gate, not as an active architecture requirement. PersonViT is stable on short same-track pairs but its broader positive/negative score ranges overlap, and the first-class harness contains zero independently later-face-labelled tracker breaks. The new ambiguity census is even more specific: 2,886 spent track rows include 618 rows with association telemetry but zero ambiguous rows, zero ambiguity episodes, and therefore zero face-reconfirmed ambiguity truth. No PersonViT threshold was selected. Generic pair separation cannot answer the actual crossing-fallback question. If real labelled residual failures later prove the cheap cue insufficient, compare the current floor against at most one event-triggered learned challenger such as OSNet x0.25, using PersonViT only as the existing reference. Do not enable the current periodic `BodyReidQueue` as a proxy for that policy. The hash-bound learned-ReID decision is `pipeline/validation/body_reid_evidence_decision.json`.

## 7. Pose and face opportunity

Pose has already re-earned its place. The current shared pose path beat the detector-only face challengers on useful identity yield and whole-system behavior, including very close people.

Keep one pose implementation. Pose does not create people and does not own identity. It attaches geometry to existing tracked people.

### Pose flicker tolerance

Pose can flicker when a close person is clipped or temporarily hard to estimate. The active production face path handles this at the pose owner itself: `TopDownPoseTracker` keeps at most two prior pair ticks of pose for a still-visible eligible raw track. It does not create a person or extend a missing tracker observation.

The separately implemented 200 ms capture-time halo in `ContinuityOwner` was measured for optional downstream close-person consumers. It is dormant while both passage and learned Body ReID are disabled, and face scheduling does not depend on it. The root production config therefore does not expose a halo knob. If passage is revisited later, that project can decide whether the optional shared halo still earns its place rather than activating extra state now.

**Status: pose model/path settled. Active face flicker tolerance is the qualified two-pair pose cache. The optional 200 ms `ContinuityOwner` halo remains tested research/future-consumer infrastructure, not active production plumbing.**

## 8. Face identity

Pose supplies the face opportunity. The face path then owns quality, PAD, embedding, and enrolled identity.

Working rule:

```text
unknown + useful close face     highest priority
soft ID + useful close face     urgent verification
hard ID + ambiguity             refresh
hard ID + stable                normally skip
hard ID + idle headroom         optional refresh
```

Keep face work bounded and latest-valid. Do not let an old queue of crops build up.

Current IR101 AdaFace stays fixed unless, after the upstream architecture is settled, a recognizer challenger gives a meaningful identity-quality win without hurting the Jetson.

**Status: main face path is already qualified enough to continue. Recognizer replacement is optional, not a prerequisite.**

## 9. Runtime workload balancing

Logical order does not mean every model must run synchronously.

The scheduler must find the real sweet spot in hard scenes:

```text
P0  fresh A+B camera preparation + YOLO
P1  tracker / continuity bookkeeping
P2  due shared pose for useful close tracks
P3  due PAD / face embedding
P4  enrollment / maintenance

currently disabled: periodic learned body-ReID refresh
future only if evidence demands it: event-triggered learned ambiguity fallback
final-stage only: tiny passage feature/state update
```

Do not benchmark disabled optional work as if it were a production requirement. If learned ReID or passage is later promoted, reinsert it in bounded slack and requalify the whole scheduler. The invariants are more important than the literal list:

- latest-only cameras;
- no FIFO camera backlog;
- never wait across ticks just to fill a larger optional batch;
- optional work runs in bounded quanta;
- stale optional work is replaced/dropped;
- use cached optional appearance/pose evidence when fresh enough instead of blocking the camera tick;
- any future learned ReID request is ambiguity-triggered and may be dropped rather than delaying the camera tick;
- measure real end-to-end pair FPS, frame age, p95/p99, identity latency, memory, power, and thermals.

**Status: qualified.** After the final fail-closed production gate was deployed, the exact passage-off / learned-ReID-off engine passed all three canonical Jetson workloads again. The easy scene ran at 85.762 pairs/s with 15.073 ms cycle p95; the hard scenes ran at 81.125 to 86.068 pairs/s with 15.809 to 17.955 ms cycle p95. Learned Body ReID performed zero work. The final workload report is `output/validation/workload_profiles/final_passage_off_20260915/comparison.json`, SHA-256 `83a819d8db7259390ed8adb39ffb43c1b8e0f7dc286844824cc311c4104d2aea`. The following 120-second live soak passed every gate at 60 combined FPS median and 29.967 final-window pair/s, with 3.289 MiB stabilized engine RSS growth, no service/camera restart or reconnect, no ring exhaustion/runtime failure/new OC3, 57.5 C peak temperature, and 12.004 W peak sampled board input. Its report is `output/validation/soak/final_passage_off_20260915_120s.json`, SHA-256 `2492fdb03afe3d84c1c9a45e3cb2d0f5f6b688f9eb3414ce845c441bb7b66787`. The deployed engine SHA-256 matches the local source at `a5ff45439d63528af86b1589edb16949d2ac4fa72ad401c7227059ec91626ebb`. Do not churn the already healthy upstream scheduler for benchmark points.

## 10. Passage is optional and currently off

The passage phase reached a valid negative production decision. We do not have evidence strong enough to ship a passage implementation, and forcing one into production would make the system less trustworthy. V32 is retired historical code, not a fallback. Production therefore has no active passage decision today.

If passage is reopened later, the new system should still be intentionally narrow:

```text
input: existing YOLO + tracker history
       + current/recent pose proximity signal
       + optional shared continuity/ReID summaries if they prove useful

output: no_transfer / A_to_B / B_to_A
```

Passage does **not** need enrolled identity to decide that a body crossed. Identity attaches separately afterward.

### Passage activation

The passage decision should be active only around people who are physically close enough to matter. Shared pose is the main proximity witness, with the recent-pose halo covering short flicker. YOLO/tracker motion remains the main physical evidence inside that active window.

This does not mean passage may request extra pose work. It consumes pose/halo that the shared pipeline already produced.

### Model versus code

After the final input contract is frozen, compare the simplest viable fixed rule against one small temporal model using exactly the same inputs and evidence. Pick the one that wins the real acceptance gates. Do not prefer code merely because it is simpler, and do not prefer a neural model merely because it is learned.

If a learned model wins, keep it small and causal. It only needs to recognize physical transfer and direction. It must not relearn person detection, body identity, or face identity.

Training/validation must include real and reality-like hard negatives: approach-and-retreat, doorway loitering, pass-by, fragmented tracks, pose flicker, partial edge visibility, multiple people, opposite-direction overlap, and same-side disappear/reappear.

The feature-only GRU family and the frozen shared-body residual adapter both failed spent-real transfer screens. `destination_border_clearance_v1` improved the spent/historical screens, but the predecessor installed-camera cohort was retired before its candidate-blind exhaustive truth gate became score-ready. It was therefore rejected for production qualification **without scoring**, not rejected for measured accuracy. The frozen disposition is `pipeline/validation/experiments/passage_research/frozen/destination_border_clearance_v1_production_rejection_without_scoring_v1.json`, SHA-256 `ad9dee91b5ad92b7ecd6e479e1609e3b07c8934807a4b55cc25cbf542d4695c6`. Candidate output was never opened.

**Status: closed for this refactor.** Passage stays disabled. Any future attempt must start from a newly frozen candidate/prospective contract and fresh candidate-blind truth, not from repairing, scoring, or resuming the retired V32 cohort. Learned ReID remains optional rather than a prerequisite.

## 11. Execution order

- [x] Baseline, health, replay, and experiment harness are usable.
- [x] YOLO sweet spot is provisionally settled.
- [x] SFSORT tracker sweet spot is provisionally settled.
- [x] Identity semantics fail soft under ambiguity.
- [x] Keep one optional anonymous continuity boundary for future downstream consumers without instantiating it in the current passage-off / learned-ReID-off runtime.
- [x] Freeze the current production Body-ReID policy: CPU provisional recovery stays live; periodic PersonViT stays disabled. Reopen at most one event-triggered learned fallback only after face-confirmed residual ambiguity/fragmentation evidence exists.
- [x] Keep the shared pose path as the face-opportunity winner.
- [x] Measure the optional 200 ms recent-pose halo for future downstream consumers, while keeping the active face path on its already-qualified two-pair pose cache.
- [x] Keep current face/PAD/AdaFace path unless new evidence justifies reopening it.
- [x] Rebalance the exact passage-off / learned-ReID-off workload on the canonical real Jetson replays; all three workload gates pass with large cadence headroom.
- [x] Complete the live Jetson soak for the final upstream physical-continuity + pose/face policy.
- [x] Freeze and test the narrow passage successor boundary. Feature-only and shared-body learned successors failed spent-real transfer; the strongest simple border-clearance candidate was frozen separately.
- [x] Close the passage evidence program safely when fresh candidate-blind qualification evidence proved unavailable. Retire the V32 cohort, keep candidate output closed, and reject the successor for production qualification without scoring.
- [x] Retire V32 as a live fallback while preserving it byte-for-byte where frozen evidence requires historical replay.
- [x] Consolidate tests/docs/config/deployment gates around the final production architecture: passage off, periodic learned Body ReID off, historical replay still reproducible.
- [x] Run final canonical Jetson replay/workload, live soak, recorder/preview coexistence, restart, memory, power, and thermal qualification on the hardened production engine.
- [x] Deploy the final system and leave the Jetson healthy/running.

## 12. What "done" means

The refactor is done when there is one detector, one tracker, one shared physical-continuity owner, at most one learned body-ReID owner if learned ReID is enabled, one pose path, one face-ID path, and one bounded scheduling policy; hard identity is never donated through ambiguous tracking; pose flicker does not randomly shut down close-person logic; optional identity work cannot make camera perception stale; and any optional passage capability is either represented by one qualified implementation over already-produced features or explicitly disabled behind a fail-closed production contract. Real Jetson runs must show the selected production system is safe, fast enough, stable, and simpler to maintain.

For this refactor, the qualified answer is the explicit-disabled branch: passage is off, periodic learned Body ReID is off, historical V32 evidence remains reproducible, deployment refuses accidental re-enablement, and the final deployed Jetson passed the canonical workload and live-soak gates. A future passage feature is a separate qualification effort rather than unfinished work in this plan.

The rule is: **find the simplest design that actually wins the whole system, not the simplest design on paper.**
