# SmartCampus perception/runtime simplification plan

This is a **goal and execution plan**, not a frozen implementation spec.

The point is to work through the system one piece at a time, measure each change on the evidence we actually care about, and keep checking that the whole Jetson still works better as a system. Model names, thresholds, batch sizes, refresh intervals, and exact class boundaries in this document are starting hypotheses unless they are already hard product contracts.

The desired end state is boring in a good way: one camera path, one person detector, one tracker, one shared physical-continuity owner, one face path, one body-ReID owner if it earns its keep, one passage feature stream, one passage model, one GPU scheduling policy, and as little glue/legacy code as possible.

## 1. Product goal

Optimize for the installed two-camera doorway, not for generic computer-vision leaderboards.

The system should:

- keep both cameras fresh at the normal 30 FPS cadence;
- preserve the physical track of people who are close to and moving through the doorway, especially through ordinary overlap/occlusion;
- prefer an anonymous or temporarily lost identity over a wrong identity;
- identify unknown/soft people aggressively when a useful face is available;
- stop wasting face compute on already-secure identities unless spare compute or new ambiguity justifies a refresh;
- keep passage occurrence separate from identity;
- make every expensive visual feature once and share it;
- never create a second passage-only vision stack;
- remove the body-pose model if the face/passage replacements prove it is no longer useful;
- delete stale production branches, old compatibility paths, duplicate models, dead experiments, and redundant tests after their replacement is qualified;
- keep only documentation and tests that describe/protect the current system.

The optimization priority is **wrong-person safety first, useful recall second, compute third**. We still want high recall, but a temporary unknown is cheaper than attaching Alice to Bob and then using that error for attendance, passage identity, or access decisions.

## 2. High-level target flow

The working target is:

```text
Camera A + Camera B
        |
        v
latest-only camera preparation
        |
        v
YOLO person detector (fresh A+B first)
        |
        v
camera-local tracker
        |
        v
shared physical-continuity state
   |          |            |
   |          |            +--> short numeric history --> PassageNet
   |          |
   |          +--> sparse body-ReID / appearance evidence
   |
   +--> face-needed scheduler
             |
             v
        face detector + landmarks
             |
             v
        quality / PAD
             |
             v
        face embedding / match
             |
             v
        identity state update

preview / recording / status remain asynchronous side outputs
```

The body-pose branch is intentionally absent from this target diagram. It stays only until a pose-free face path is proven on our footage and Jetson. Passage must not be used as a reason to keep pose.

## 3. Core mental model: observation, continuity, identity, passage are different things

Do not let one integer `track_id` carry four different meanings.

The system should conceptually distinguish:

1. **Observation** — a person box YOLO sees now.
2. **Tracker track** — the camera-local short-term association of observations.
3. **Physical continuity lineage** — our best conservative belief that observations/tracker fragments are the same physical person over a short useful interval.
4. **Enrolled identity** — a claim that the physical person is a known human. Face is the only hard authority.
5. **Passage event** — a physical A-to-B or B-to-A transfer, valid even when identity is unknown.

This separation is the main defense against the failure already seen in the room: an identified moving person disappears behind someone, and the stationary person inherits the moving person's name.

The safer behavior is:

```text
Alice lineage is face-verified
        |
        v
Alice becomes occluded / association becomes ambiguous
        |
        v
keep Alice lineage alive but temporarily UNLOCALIZED
        |
        +--> do not place Alice on a questionable visible box
        |
        v
relink only when motion/body/face evidence is strong enough
```

Identity can remain known while **current localization becomes uncertain**. We do not need to erase who Alice is just because the tracker loses her, and we do not need to give Alice's identity to another person just to keep a continuous box on screen.

## 4. Identity states and correction behavior

Keep the user-facing identity model simple:

```text
UNKNOWN
SOFT "Alice ?"
HARD "Alice"
```

The internal evidence may have richer provenance, but it should serve these three product states rather than becoming another giant state machine.

### Unknown

- No enrolled identity is currently trusted.
- When close enough for useful face evidence, this is the highest-priority face workload.
- Body continuity may connect this physical person to a previous lineage, but that does not create hard identity.

### Soft identity

- A provisional label inherited from conservative physical/body continuity to a previously face-verified lineage.
- Short-lived, explicitly revocable, and lower authority than face evidence.
- A label should not be soft-attached to multiple simultaneous visible people.
- Soft identity should decay/expire rather than become truth merely because time passed.

### Hard identity

- Created by accepted face evidence only.
- Belongs to the physical-continuity lineage, not blindly to the latest raw tracker ID.
- Does not require constant face re-identification while tracking is clean.
- May be opportunistically reverified when compute is idle or when association becomes risky.

### Contradictory face evidence

Keep the rules conservative and simple:

- bad/weak face evidence changes nothing;
- a good face that confirms the soft label promotes it to hard;
- a good face that strongly matches a different enrolled identity replaces the provisional soft claim with the face-verified identity;
- a good face that clearly rules out the soft label but matches nobody removes the soft label and returns the person to unknown;
- a hard Alice lineage receiving strong Bob face evidence is treated first as a likely continuity/tracker split, not as a casual rename of Alice's entire history to Bob.

The exact definition of "good", "clearly rules out", margins, and retry cadence must be measured on our recordings. A generic AdaFace non-match is not automatically negative evidence; blur, profile, glare, and bad crop can also produce a non-match.

## 5. Tracking and continuity goal

We are not trying to build the most persistent tracker in every part of the classroom. We care disproportionately about people who are close enough to matter for the doorway.

### Desired behavior

- Track broadly from YOLO so background people still provide occlusion context.
- Preserve close/front/doorway-relevant tracks through ordinary overlap, line formation, side-by-side walking, and short occlusion.
- Be conservative when two possible identities cross or merge.
- Prefer leaving a lineage temporarily unmatched over transferring it to a plausible-but-ambiguous person.
- Spend extra appearance/face compute near the doorway rather than on far background tracks.
- Do not let a far stationary person steal the identity of a close moving person when they overlap.

### Research direction

Do not swap trackers because one has a better MOT17 leaderboard score. Use the literature to generate a small set of hypotheses, then replay exactly the failures we care about.

Useful lessons from established work:

- **ByteTrack** shows that low-confidence detections often contain the occluded person and can reduce fragmentation if associated carefully instead of discarded.
- **OC-SORT** shows that blindly trusting motion extrapolation through occlusion accumulates error; post-occlusion observations should correct the trajectory.
- **BoT-SORT** shows motion and appearance can complement each other for association.
- **Deep OC-SORT** is especially relevant because it integrates appearance adaptively rather than giving ReID equal authority on every frame.
- Recent occlusion-aware SORT work reinforces that explicit occlusion state can reduce association confusion.

The design lesson is not "replace current SFSORT/FastTrack with tracker X." The design lesson is: **keep the fast motion tracker simple, detect ambiguity/occlusion explicitly, and spend stronger appearance evidence only where it can safely resolve that ambiguity.**

### Tracker/continuity evaluation must be product-weighted

Generic MOTA/HOTA/IDF1 remain useful diagnostics, but promotion should be driven by our own weighted errors:

- wrong-person identity transfer near the doorway — worst failure;
- wrong continuity link across an overlap — severe;
- crossing person lost before passage endpoint — severe;
- close/front track fragmentation — important;
- harmless far/background fragmentation — relatively low cost;
- extra anonymous fragment that never affects passage/identity — low cost.

Create/reuse real replay clips that contain:

- moving identified person passing behind a seated/stationary person;
- two people side by side;
- people queueing one behind another;
- opposite-direction overlap;
- partial boxes at the camera edge/doorway;
- close person crossing in front of multiple background boxes;
- short detector confidence dips;
- same/similar clothing.

Tune the sweet spot on these cases rather than trying to maximize one generic tracker metric.

## 6. Shared body continuity / ReID

There must be exactly one production owner of body appearance/continuity.

The current cheap CPU appearance signature is useful as a baseline because it is cheap and conservative, but it should not coexist forever with a passage-private PersonViT and another future ReID system.

### What body evidence is allowed to do

- bridge a short tracker break;
- help choose between plausible reappearances;
- provide a soft/provisional connection to a previously face-verified lineage;
- provide cross-camera continuity evidence to passage/identity attachment when useful;
- increase/decrease confidence in physical continuity.

### What body evidence must not do

- create a hard enrolled identity by itself;
- authorize a door/access decision;
- overwrite contradictory high-quality face evidence;
- maintain a permanent independent name gallery that competes with the face identity system;
- run separately for passage and recognition.

### Candidate evaluation

Start from the cheapest current CPU signature and a limited learned-ReID challenger set. PersonViT is a quality baseline because it already exists in the project; a smaller OSNet-class model is an efficiency challenger. Do not assume either wins.

Measure:

- same-person recovery after fragmentation;
- false merge / lookalike rate;
- wrong-person relink around overlap;
- cross-camera usefulness;
- B1/B2/... batching cost;
- CPU/GPU wall time;
- memory;
- effect on pair FPS and cycle p95;
- power and thermals.

If the learned model cannot materially beat the cheap signature on the failures that matter, do not carry the learned model just because it is more sophisticated.

## 7. Face acquisition: replace pose with a face-native path

Pose currently has to re-earn its place. Passage does not justify it, and the main remaining value is face acquisition/exposure geometry.

The replacement hypothesis is a small face detector that emits five facial landmarks.

### SCRFD family to benchmark

Benchmark, at minimum:

- SCRFD-500M-KPS — efficiency floor;
- SCRFD-2.5G-KPS — likely sweet-spot candidate;
- current SCRFD-10G-KPS — quality/control baseline.

The doorway does not require great tiny-face performance across the whole room. The meaningful metric is:

> Of faces that are close/large/clear enough that our recognizer could actually identify the person, how often does the detector return a usable crop/landmarks, and what does that cost the whole Jetson?

Do not choose from WIDER-Face scores or nominal GFLOPs alone.

### Compare two scheduling shapes

1. **Per-person/head ROI microbatch**
   - more pixels per useful face;
   - compute grows with eligible people;
   - easy to prioritize unknown/soft people.

2. **Doorway/scene face detection per camera**
   - one detector invocation can find several faces;
   - compute grows closer to number of cameras than number of people;
   - may be the better crowd-scaling answer if useful faces survive the chosen input size.

The winner can be hybrid if the rule stays simple (for example, scene mode under crowd and ROI mode for one high-value close target), but do not introduce multiple permanent face pipelines without measured need.

### Batch policy

Benchmark the model's technical max batch, but optimize production for **short GPU quanta**, not maximum isolated faces/sec.

Start with B1/B2 as the likely live scheduling unit. Larger batches are allowed only if the whole pipeline proves that the longer non-preemptible GPU call does not hurt fresh A+B work.

### Face recognizer after crop is stable

Do not change crop detector and recognizer simultaneously without controls.

Compare:

- SCRFD + current IR101 AdaFace/WebFace12M;
- SCRFD + ViT-Base KP-RPE AdaFace/WebFace12M (primary recognizer challenger).

KP-RPE is interesting because the face detector already gives the five landmarks it wants and published gains are concentrated in harder/misaligned faces. It also has a different runtime/memory profile, so promote it only if accepted identity quality improves enough on the Orin to justify the cost.

Changing embedding backbone is an identity-backend migration. Existing enrollment embeddings cannot be assumed compatible; regenerate from preserved source enrollment images or require explicit re-enrollment according to the final migration decision.

### Delete pose only after replacement qualification

Before deleting body pose, verify every current consumer:

- live face opportunity/crop;
- exposure/metering face geometry;
- preview/debug skeletons;
- recording metadata/triggers;
- any passage feature contract;
- tests/config/model loading.

If SCRFD/cached face geometry replaces the useful consumers and whole-system results win, remove the body-pose model, backends, config options, imports, model artifacts/build plumbing, overlays, and stale documentation rather than leaving a disabled legacy branch.

## 8. Face-work scheduling by identity state

Face compute should be demand-driven.

Default priority hypothesis:

```text
unknown + close/useful       highest
soft identity + close        highest / urgent verification
hard identity + ambiguity    high refresh priority
hard identity + stable       normally no face work
hard identity + idle GPU     opportunistic low-priority refresh
far/unusable face            none
```

The exact spatial gate should come from the fixed doorway geometry and observed face sizes, not a generic distance estimate.

Each continuity lineage should keep bounded face state such as latest usable landmarks/crop provenance, last accepted face verification time, last attempt/result, and whether a refresh is needed. Do not queue an unbounded sequence of old face crops. Latest useful evidence wins.

## 9. GPU/CPU scheduling and whole-system balance

The main scheduling rule is **fresh camera perception first, optional identity work in bounded pieces**.

Working priority:

```text
P0  fresh A+B YOLO batch
P1  CPU tracker / continuity update and tiny passage state update
P2  due face detection B1/B2
P3  due PAD
P4  due face embedding B1/B2
P5  due body-ReID batch
P6  enrollment / maintenance work
```

This ordering is a hypothesis to benchmark, not a promise that every stage must remain on the listed device.

Important invariants:

- camera capture remains independent and latest-only;
- never wait across camera ticks merely to fill a bigger optional batch;
- optional work is bounded so the scheduler regains control frequently;
- stale queued work is dropped/replaced rather than processed late;
- asynchronous preview, recording, status, remote UI, and enrollment must not become model/camera owners;
- optimize end-to-end pair FPS, p95/p99 cycle, identity latency, and correctness together.

Do not make "zero skipped identity opportunities" a higher priority than fresh person observation. Under a hard crowd, it is acceptable for identity confirmation latency to rise if physical tracking/passages remain fresh. However, do not assume identity must always be deferred: after pose is removed and the new face detector is measured, reevaluate whether some face work safely fits inline. Use the actual budget, not ideology.

## 10. Passage successor boundary

The passage model will need retraining later. This refactor should prepare the correct boundary without pretending the new model exists today.

Target passage input:

- fixed camera role/health/timestamp;
- bbox center/size/foot position and detector confidence;
- short trajectory/velocity/scale history;
- visible/missing/track-age state;
- tracker association ambiguity/quality;
- shared continuity token/confidence/provenance;
- optional cached body-ReID relationship evidence;
- masks/staleness for missing optional features.

Initial successor should **not require pose**. If a later ablation proves a cheap already-available orientation feature meaningfully improves physical transfer classification, it can be reconsidered, but passage must never trigger an extra pose model call.

Passage receives numeric features only. No full frame, crop callback, GPU/model handle, face identity name, or private ReID gallery.

Physical crossing fires independently of identity. Exact identity may attach later to the saved continuity/track endpoint. A wrong/uncertain identity must never invalidate an otherwise correct physical crossing.

### Migration rule

Do not delete the currently required frozen V32 production passage path until the replacement PassageNet is trained and qualified. During the perception refactor:

- introduce/finish the clean shared feature boundary;
- remove passage dependencies that can be safely eliminated without losing current production passage behavior;
- stop adding new features to V32;
- keep frozen acceptance evidence intact;
- defer final V32 deletion to the PassageNet promotion step.

When the successor is ready, delete the old live implementation instead of keeping two selectable production passage stacks.

## 11. Camera preparation / the current ~4 ms metric

The desktop's current Camera A/B "prep" number is `detector_prepare_ms`, not USB capture latency. It is CPU resize + centered letterbox from the native frame to the detector-sized frame, performed in each camera worker so it can overlap other work.

Therefore ~4 ms per camera is not automatically a problem and is not simply `4 + 4 ms` added serially to the GPU critical path.

After the larger architecture is simplified:

1. measure CPU occupancy and actual overlap of camera prep with GPU/wait time;
2. verify it is not causing camera replacements, stale frames, or contention with tracker/face preparation;
3. only then compare alternatives such as different OpenCV paths, reuse of buffers, GPU/NV hardware resize, or a different capture format;
4. keep the current boring path if the alternatives make ownership/synchronization more complicated for little whole-system gain.

Optimize this only if it is on the real critical path.

## 12. Execution order

Work in small checkpoints. After every major phase, rerun representative correctness and Jetson workload measurements before moving on.

### Phase 0 — Freeze the baseline and success metrics

- Record current clean commit, service health, pair FPS, cycle/model timings, power/thermal/memory.
- Record current results on real overlap/identity/passage footage.
- Define the product-weighted tracker/identity error ledger before tuning anything.
- Keep a small fixed set of representative real clips plus existing sealed/frozen validation evidence.
- Do not start by changing models.

Exit: we can tell whether a future change improved the real failure modes or merely moved benchmark numbers.

### Phase 1 — Simplify identity semantics first

- Implement/clarify one shared continuity/identity state owner.
- Separate hard identity certainty from current-box association certainty.
- Ensure ambiguity can make a verified lineage temporarily unlocalized instead of donating its identity to another box.
- Make soft identity explicitly short-lived and face-correctable.
- Add one-to-one/exclusivity safeguards where needed.
- Keep face as the sole hard identity authority.

Use the existing tracker/model stack initially so we isolate semantic correctness from model changes.

Exit: the known "moving person disappears, seated person steals ID" class of failure is prevented by design and verified on replay.

### Phase 2 — Tracker + shared continuity study

- Re-evaluate current SFSORT/FastTrack on the weighted doorway cases.
- Compare only a small number of serious challenger association strategies informed by ByteTrack/OC-SORT/BoT-SORT/Deep-OC-SORT ideas.
- Prefer modifications that preserve the existing cheap detector/tracker structure: explicit ambiguity/occlusion state, low-score recovery, conservative relink, selective appearance.
- Evaluate the current cheap CPU appearance cue versus one learned body-ReID replacement candidate at a time.
- Choose one production continuity owner; remove the losers after qualification.

Exit: best measured close-door continuity with zero/near-zero wrong-person transfer at acceptable compute.

### Phase 3 — Build and benchmark the pose-free face path

- Benchmark SCRFD 500M/2.5G/10G KPS on actual useful doorway faces.
- Benchmark scene-level vs person/head-ROI execution.
- Measure B1/B2 first, then larger batches only to understand the curve.
- Use current IR101 AdaFace as the first recognition control.
- Validate exposure behavior without body pose.
- Compare current pose face-acquisition path against the winning SCRFD candidate on identity yield, first-ID latency, false crops, and whole Jetson timing.

Exit: pose-free face acquisition is equal/better for useful identity with lower or better-balanced whole-system cost.

### Phase 4 — Remove body pose if it lost

- Remove pose runtime/model/config/import/build paths and legacy backend choices.
- Replace exposure/preview/recording dependencies with the chosen face geometry or simple box logic.
- Remove pose-derived passage fields from the future feature contract unless explicitly retained by a measured ablation.
- Delete pose-specific tests/docs that no longer protect production behavior.

Exit: production starts/runs with no body-pose model loaded and no hidden pose dependency.

### Phase 5 — Face recognizer challenger

- With acquisition held fixed, compare IR101 AdaFace against ViT-Base KP-RPE AdaFace/WebFace12M.
- Validate SCRFD landmark coordinate/alignment compatibility rather than assuming it.
- Measure identity acceptance, impostor/wrong-match safety, hard conditions, batch latency, memory, and scheduling impact.
- If KP-RPE wins, perform an explicit enrollment-embedding migration plan and remove the IR101 production backend afterward.

Exit: one face recognizer, one embedding space, one enrollment/runtime contract.

### Phase 6 — Integrate deadline-aware optional GPU work

- Centralize the policy for face detector, PAD, face embedding, body ReID, and enrollment work.
- Keep optional batches short and latest-valid.
- Make unknown/soft/ambiguous-close people outrank stable hard identities.
- Add opportunistic hard-ID refresh only when measured headroom exists.
- Measure crowd behavior rather than choosing batch size from isolated throughput.

Exit: representative crowd workload keeps camera freshness while identity latency degrades gracefully rather than causing backlog.

### Phase 7 — Passage feature seam and retraining preparation

- Finish the feature-only shared passage input.
- Remove full-frame/private crop/model access from the future passage interface.
- Remove duplicate passage identity fields/owners as shared continuity replaces them.
- Update the training cache/schema/synthetic curriculum for the final feature contract.
- Do **not** retrain/promote PassageNet in this refactor unless intentionally started as a separate research phase.

Exit: future PassageNet can be trained without changing production perception ownership again.

### Phase 8 — Profile remaining plumbing

- Re-measure detector preparation (~4 ms camera prep), capture CPU, tracker CPU, copies/resizes, scheduler wait, IPC handoffs, memory, and power.
- Optimize only measured bottlenecks.
- Prefer buffer reuse/removal of copies over complicated concurrency.
- Do not add CUDA streams/processes/threads merely because they look parallel on paper.

Exit: no unexplained material hot-path cost and no new ownership complexity.

### Phase 9 — Test-suite consolidation

Do this **after** the architecture settles; do not spend context/time inventorying all tests before the refactor.

Goals:

- delete tests for removed production branches and legacy compatibility;
- merge repetitive unit cases into focused parameterized/contract tests;
- keep tests that protect safety, ownership, IPC contracts, tracker/identity correction, passage occurrence/identity separation, latest-only scheduling, and reproducible validation;
- prefer a small number of realistic integration/replay tests over dozens of low-value implementation-detail assertions;
- retain deterministic unit tests where a subtle algorithm genuinely benefits from them;
- remove tests that merely mirror trivial code or freeze internals we explicitly want freedom to refactor.

The target is not an arbitrary test count. The target is a smaller suite with higher signal, faster maintenance, and clear ownership. If the current ~1,200 tests shrink substantially while coverage of important behavior improves, that is a win.

Exit: tests describe the current architecture, run at a useful cadence, and no longer force preservation of dead code.

### Phase 10 — Repository/document cleanup

- Update `docs/engineering.md`, `docs/passage.md`, `docs/cameras.md`, `jetson/jetson.md`, root README, config comments, and runtime contract to the final promoted design.
- Condense duplicated explanations; each durable fact gets one canonical home.
- Remove stale archived implementation code, old benchmark scripts that no longer reproduce a supported decision, unused imports/dependencies, model artifacts, config flags, feature fields, and dead UI metrics.
- Do not keep "legacy" production branches just in case.
- Preserve only frozen evidence/receipts that are still required to prove past/current acceptance or to keep sealed evaluation provenance; archive directories must not become permanent junk drawers.
- Ensure the root plan is either updated to "completed" with the final architecture summary or removed once its useful decisions have been absorbed into canonical docs.

Exit: a new engineer can read the canonical docs and production code without having to understand old architectures.

### Phase 11 — Final qualification

- full local checks;
- production replay on representative quiet, normal, overlap/crowd, face, and passage footage;
- Jetson health;
- live pair-FPS and p50/p95/p99 timing;
- identity correctness and first-ID latency;
- explicit wrong-person-transfer checks;
- passage occurrence checks;
- recorder/preview/remote coexistence;
- memory leak/startup/restart checks;
- sustained power/thermal soak;
- confirm no camera ring exhaustion/backlog;
- leave the Jetson production pipeline running normally afterward.

Promote only if the whole system is better or clearly simpler at equal safety/performance.

## 13. Whole-system scorecard

Every model/architecture decision should eventually appear in one comparison table with at least:

### Correctness

- close/front track retention;
- wrong-person association count;
- identity switch count on doorway-critical tracks;
- soft-ID correction/revocation correctness;
- hard-ID wrong attachment count;
- useful-face detector yield;
- accepted identity yield;
- impostor/wrong identity count;
- passage precision/recall/direction and wrong-person attachments.

### Latency/throughput

- A+B pair FPS;
- full cycle p50/p95/p99;
- YOLO B2;
- tracker/continuity CPU;
- face detector B1/B2 and any larger benchmark points;
- PAD;
- face recognizer B1/B2;
- body-ReID batch cost;
- first hard-ID latency distribution;
- optional-work queue age/drop/replacement counts.

### Resource cost

- engine RSS/PSS;
- CUDA allocation/reservation;
- CPU load by major owner;
- GPU utilization/clock where useful;
- board power;
- temperature;
- startup/model-build cost.

### Complexity

- resident models;
- duplicate pixel paths;
- production configuration switches;
- imports/dependencies;
- lines/modules removed vs added;
- test count/runtime only as maintenance signals, not vanity metrics.

A component that wins its isolated benchmark but makes this table worse overall does not win.

## 14. Literature/research guardrails

Use papers and public implementations to generate candidate mechanisms, not to outsource the product decision.

Relevant starting references:

- ByteTrack — low-score detection association for fragmented/occluded tracks.
- OC-SORT — observation-centric correction after occlusion/non-linear motion.
- BoT-SORT — motion + appearance association.
- Deep OC-SORT — adaptive ReID integration rather than uniform appearance weighting.
- recent occlusion-aware SORT work — explicit occlusion reasoning to reduce association cost confusion.
- SCRFD / InsightFace — efficient face detection with 5-point landmarks.
- AdaFace / CVLFace KP-RPE — face embedding robustness candidates.

For every paper-inspired change ask:

1. Which exact SmartCampus failure does this mechanism address?
2. Can we test it on our real recordings without changing three other variables?
3. Does it reduce wrong-person errors, not just fragmentation?
4. What is the whole-Jetson cost?
5. Can we implement the useful idea more simply than importing the entire research stack?

## 15. Definition of done

The refactor is done when:

- both cameras remain fresh and latest-only at the required rate;
- doorway-critical tracks survive normal overlaps better without trading them onto the wrong person;
- ambiguous occlusion can leave a verified person temporarily unlocalized instead of misidentified;
- unknown/soft/hard identity behavior is clear, conservative, and face-correctable;
- one shared body-continuity implementation exists;
- one face detector/crop path exists;
- one face embedding backend exists;
- the body-pose model is gone unless it independently proves enough value to stay;
- passage consumes shared numeric features only and is ready for later retraining;
- optional compute is deadline-aware and bounded rather than creating camera backlog;
- camera/preprocessing costs are measured and only optimized where material;
- stale production code, duplicate models, compatibility paths, unused dependencies, and disposable archives are removed;
- the test suite is smaller/more meaningful and contains no requirements for deleted architecture;
- canonical docs describe only the system that actually exists;
- final real-footage and Jetson qualification show the integrated system is safer, simpler, and at least as fast where it matters.

The guiding rule throughout is: **simplify first, measure the real failure, change one ownership boundary at a time, then re-check the whole machine.**
