# Face Identity Gallery — Research and Pilot Plan

**Status:** Offline pilot evaluation available; live gallery **not yet validated or approved**. **Updated:** 2026-10-14.

## Goal

Use the existing classroom cameras and face-recognition pipeline to gradually build **useful, reviewable face profiles** for people who are not yet enrolled. With appropriate authorization, a person could accumulate good, varied face samples during normal visits; an LLM review agent can later confirm or reject profile associations. Assignment of a real name remains an explicit action through the authoritative enrollment owner rather than an automatic side effect of similarity.

The goal is **reliable identity evidence with little extra work**, not a face database containing every person the cameras ever see. The system must be comfortable saying *unknown* or *uncertain*.

**Success looks like:** fewer guided-enrollment steps; clear evidence for the reviewing agent; no uncontrolled mixing of identities; negligible effect on the pilot's primary camera, recognition, attendance, and recording work.

## Where this fits today

The production flow is already **two cameras → YOLO person detection → TrackTrack → YOLO pose/face geometry → MiniFAS PAD → AdaFace embeddings → recognition**. The engine owns the models, camera frames, and scheduling; the recorder and UIs consume its outputs. See [pipeline/pipeline.md](pipeline/pipeline.md) and [jetson/jetson.md](jetson/jetson.md).

Important existing pieces:

- [Live recognition](pipeline/production/recognition/live.py) already gates faces, queues PAD/embedding work, confirms identities from repeated evidence, and periodically rechecks confirmed tracks.
- [Face crops](pipeline/production/recognition/pose_face_crop.py) reuse YOLO pose and defer expensive crop work until needed. Pose and face direction are **estimates**, not exact 3D measurements.
- [Guided enrollment](pipeline/production/recognition/enrollment_video.py) already scores blur, brightness, pixel size and confidence; checks duplicate embeddings; records view categories; and selects grouped identity templates.
- [Identity storage](pipeline/production/recognition/identity.py) already stores sample provenance, quality-related metadata, embeddings, and derived templates. Distinct embedding model/color namespaces must remain separate.
- The live Jetson has limited spare compute, especially when many people are present. Reuse existing model results and the current scheduler before considering more inference.

### What the current data tells us — and what it does not

A read-only inspection of the Jetson's saved enrollment registry on October 14 found **six enabled identities in the current RGB AdaFace namespace**, each with seven guided source samples and four derived templates. Among those six, the largest pairwise similarity between different identities' templates was about **0.244**; all 42 saved source samples preferred another sample from their own identity over samples from other identities in a simple leave-one-out comparison. An older, separate embedding namespace contained one additional identity and must not be mixed with the current namespace.

**Interpretation:** the saved *guided enrollment* examples look well separated. This does **not** measure spontaneous doorway capture, unknown-visitor matching, future false merges, PAD accuracy, or performance with hundreds of profiles. No conclusion about real-world automatic enrollment accuracy follows from six identities.

The pilot already has actual recordings. **That is our main advantage.** Use representative, authorized footage to find out what the system can really capture before writing a larger feature.

### First measured pilot evidence (October 14)

The read-only [pilot gallery evaluator](pipeline/production/recognition/pilot_gallery_eval.py) now reproduces the guided enrollment sanity check without printing names or vectors. For the six current identities, **42/42** individual saved source samples had a closer *other sample from the same guided enrollment* than from any other enrolled identity; same-person nearest-sample similarities ranged from about **0.714** to **0.895**, and the highest competing-person score was about **0.254**. This is **not a cross-visit accuracy result**.

Local recording sidecars show why natural face-capture coverage needs measurement, not assumption. For three examples with tracked people and some face evidence:

| Recorded pilot session | Camera-track IDs observed | IDs with any saved face box | IDs with a face box at least 50 px |
| --- | ---: | ---: | ---: |
| 2026-09-23, first recorded window | 31 | 5 | 4 |
| 2026-09-23, second recorded window | 47 | 16 | 10 |
| 2026-10-05, recorded window | 19 | 9 | 9 |

A fourth tracked session (2026-10-06) had **17 camera-track IDs but no face boxes in its sidecar**. These are **different historical pipeline versions and selected recording frames**, not a matched current-production detection-rate comparison. Track IDs can change or represent the same person more than once. Recorded face boxes can also be reused across frames; neither a track count nor a face-box row count measures unique usable embeddings. The initial coverage check still tells us there are real examples worth reviewing, and that not every recorded person yields useful face evidence.

An additional **exploratory, same-enrollment-only** check found a rank correlation of about **+0.47** between the existing sample quality score and the nearest other same-person sample similarity, compared with about **−0.26** for AdaFace norm alone. Head angle, image conditions and sample selection confound both figures; neither predicts cross-visit recognition quality yet. Choosing **one** anchor per identity by quality score, AdaFace norm, or frontal view produced the same **36/36** correct top-1 results on the remaining guided samples. This easy dataset **cannot choose an optimal scoring method**; in particular, a higher norm should not be assumed to always produce a better gallery sample. No extra quality model is justified by these results.

## Living research notes

This section is the **current research snapshot**. Keep it short and update it when evidence changes. Git history owns the detailed chronology; this document should describe what we believe **now**, why, and what would change the decision.

### Evidence we have

| Evidence | Current finding | What it means |
| --- | --- | --- |
| Guided enrollment registry | 6 current RGB AdaFace identities; 42/42 source samples prefer their own identity; highest competing source score ~0.254 | Good sanity check, but not cross-visit validation |
| Birth-anchor sanity check | On the same 42 guided source views, one best/frontal anchor per person had minimum own scores ~0.51-0.54; a simple frontal/left/right three-anchor set raised the minimum to ~0.59 and the minimum genuine-vs-rival margin to ~0.40. At an illustrative 0.70 cutoff, one-anchor variants missed 13/42 views versus 2/42 for the three-anchor set | Same-session only, but it argues against creating a durable provisional profile from one frame; collect a small internally consistent encounter set first |
| Synthetic anchor-count stress | With unrelated random 512-D unit vectors, a 5-anchor profile beat a 1-anchor profile ~83.2% of the time under max-over-anchor scoring; equal 5-vs-5 budgets returned to ~50/50. In a synthetic 100-profile gallery, unrelated p99 maxima rose from ~0.165 (1 anchor/profile) to ~0.178 (5) and ~0.183 (8) | Mechanical multiple-comparison effect only, **not AdaFace accuracy**. Keep trusted anchor counts small/bounded and compare profiles with equalized anchor budgets |
| Natural equal-anchor budget stress | On the independently verified Oct 5 -> Oct 6 retained-video positive, exhaustive equal-budget subsets gave same-person conservative scores: 1 anchor min/median ~0.434/~0.604; 3 anchors ~0.528/~0.628; all 5 anchors ~0.631. A visually different Sep 28 control stayed low; with 3 anchors the maximum observed score was ~0.047 | Relative retained-video evidence only, not a production threshold. It supports the current **3-anchor** trusted budget as a simple robustness point: materially less view-sensitive than 1 anchor and essentially the same median as 5, without extra comparison/storage baggage |
| Synthetic mixed-encounter stress | A synthetic 5A+3B epoch let centrality choose 3 A anchors with trusted pairwise minimum ~0.997 and produce an ~1.0 suggestion to A while the full-encounter median fell to ~0.07. Harder 7A+1B contamination kept the **global pairwise median ~0.997**, but the minority sample's median similarity to the rest was only ~0.01 | A clean trusted subset **and even a global encounter median** can hide a brief tracker switch. Preserve lower-tail per-sample consistency across all retained evidence; synthetic values are diagnostics, not production thresholds |
| Jetson recording archive | Current candidate-mining scan sees 4,510 recording sessions | We have enough real footage to investigate; new collection is not the immediate bottleneck |
| LLM-agent Passage review | 261 review directories and 255 promoted agent-reviewed crossing events | We already have useful event boundaries and same-person track membership across cameras, but these are agent-reviewed labels rather than human ground truth |
| Attendance journal | 2,002 named identity events covering 6 enrolled identities | Useful for finding candidate visits, **not independent truth** because recognition produced the names |
| Manual identity corrections | 0 saved operator corrections in the current Jetson attendance journal | We cannot treat the attendance labels as independently confirmed identity truth |
| Reviewed + recognized overlap | 5/254 usable reviewed events have one unique accepted identity **inside the review agent's exact source-frame window**; 1 event has conflicting accepted identities; 1 enrolled candidate spans two reviewed days (2 events total) | Enough to seed one targeted cross-day review, but far less than session-level `known_labels` implied |
| Historical multi-day live-PAD candidates | Manifest-filtered scan of the 4,510-session archive inspected 82 sessions with known-identity evidence and found exactly **2** pseudonymous identities with accepted live-PAD camera-track encounters on more than one date: one Oct 5-6 candidate with 42 encounters and one Sep 28-Oct 5 candidate with 10 | Reproducible shortlist for independent visual agent review. Automatic labels remain search hints only; these are not cross-day truth labels |
| Independent cross-day visual check | Exact-track crops produced one LLM-agent visual same-person judgment for Oct 5 -> Oct 6 without using the recognizer label as the deciding signal. A previously claimed Sep 28 -> Oct 5 pair is downgraded to unresolved after exact-track isolation because the retained view is too partial for a confident visual judgment | Useful recognizer-independent visual evidence, but **not human ground truth**. Treat it as a provisional positive until replicated by another blind LLM-agent review pass |
| Downscaled archive AdaFace research | Independently re-running the current production pose alignment + AdaFace model on retained downscaled video for that visually verified Oct 5 -> Oct 6 person produced a conservative bidirectional encounter score ~0.631 (cross-frame range ~0.434-0.674). A visually different Sep 28 control processed identically scored ~0.017 vs Oct 5 and ~0.029 vs Oct 6 | The archive carries strong relative matching signal and is useful for research, but recorder pixels are not lossless live inputs, so these values cannot become production thresholds |
| Broader reviewed archive replay | With the current safety criterion of **3 usable embeddings per fragment**, the 7 locally available Passage same-person crossings yielded only **2/7** usable two-camera events, scoring ~0.054 and ~0.637. A separate bounded sample of 18 reviewed sessions across nine dates contained 36 reviewed fragments: with 9 head-pose-prioritized samples per fragment, 17/36 produced >=1 usable embedding, 11/36 produced >=3, only 3/18 crossings had >=1 on both sides, and only **1/18** had >=3 on both sides (same-person score ~0.450). Low face-keypoint confidence caused 240 sampled-frame rejections; raising sampling as high as 24 frames/fragment still left only that same one crossing fully usable | Retained-video re-embedding is sparse and strongly quality-sensitive and can false-split an agent-reviewed same person. The bounded sample is a coverage probe, not a population estimate; use archive replay for capture/aggregation diagnostics, **never** production thresholds. Do not raise recorder resolution or add face-crop recording just to rescue retrospective AdaFace replay; native shadow embeddings solve the actual evidence need with less compute/storage/privacy cost |
| Recorder replay fidelity | An exact saved frame referenced by a current live face match did not reproduce the live AdaFace result from the 960x540 MP4 (live score ~0.694; replay best score ~0.077 to another profile) | Recorder video is excellent visual evidence and can support relative re-embedding research, but it must not be treated as a lossless source for current live embeddings or threshold calibration |
| Live shadow capture | Deployed on the Jetson in `shadow` mode: bounded to 5,000 observations, live-PAD only, no pixels, no recognition/enrollment feedback, owner-only SQLite, backend-scoped pseudonymous match-label fingerprints, and an in-memory pending queue capped to the same 5,000-observation retention budget with `dropped_pending` telemetry. Current deployed hot-path cost measured ~0.0686 ms median / ~0.0801 ms p95 / ~0.0960 ms p99 over 2,000 synthetic 512-D observations. A 5,000-row 512-D capacity check used ~21.3 MB in the main SQLite DB. Oct 13-14 replay brackets the 1.5 s policy at roughly **530-630 retained observations/day** depending how conservatively recorder-only track epochs are reconstructed, implying about an **8-9.5 day** rolling window at the configured cap. At the 5,000-row cap, a direct Jetson SQLite comparison reduced the steady-state prune transaction from ~21.4 ms median / ~21.9 ms p95 with the old `NOT IN` query to ~9.0 ms / ~9.6 ms with the rowid cutoff | We can collect faithful full-resolution AdaFace evidence without adding model work; storage and per-observation CPU are small at the configured cap, and retention pruning is now materially cheaper without another cache/index service, and persistent SQLite failure cannot create unbounded pending-memory growth. Recorder sidecars do not serialize exact gallery epochs, so keep capacity as a range rather than false precision |
| Recorder storage headroom | Jetson NVMe currently has ~26.67 GiB free. Recorder policy triggers cleanup below 25.5 GiB, refills toward 27 GiB, and preserves a 24 GiB hard reserve. Recent continuous 2-FPS background sessions imply ~41 GiB/day raw write rate, but retention runs off the sampling thread, last pass took ~2.1 s, has already deleted old sessions, reports no error, and writer drops remain 0 | The high recorder churn is already managed by the existing rolling-retention policy. Do not lower recorder quality/FPS or add a second retention system for the face gallery; the bounded native shadow DB is only ~21 MB at full capacity and should remain independent of review-media storage pressure |
| Reviewed agent workflow | Deployed in the existing Enrollment + Recordings dashboard. The read-only feed returns pseudonymous encounter facts and exact/near retained-footage links; explicit review actions can freeze evidence, link two encounters, split one back out, mark/clear cannot-link, or delete/tombstone evidence. Actions freeze ephemeral evidence before journaling and the durable DB is owner-only. Manifest-level engine-run filtering reduced a 5,000-observation provenance lookup on Jetson from ~7.8 s to ~0.69 s; passive Enrollment polling is 30 s and actions refresh immediately. A Jetson `/tmp` end-to-end smoke passed 9 synthetic native-style observations -> 3 encounters -> durable review/link/cannot-link -> aggregate evaluator -> tombstone suppression with both biometric DBs at 0600 | The review loop is usable by LLM review agents without a second gallery app and remains disconnected from official recognition/enrollment. Automatic suggestions and automatic linking are still disabled; the production shadow inbox currently has 0 qualifying encounters, so no real reviewed provisional pair exists yet |
| Current camera opportunity split | Oct 13-14 current-pipeline sidecars contain 2,633 completed face results on inside/A (2,064 live-PAD) and 772 on outside/B (370 live-PAD). B results are actually larger/brighter overall (median face side ~84 px vs ~38 px on A), but B sees far fewer tracks and more oblique/small-at-distance views. Among B FRONT results, live-PAD faces had median side ~120 px versus ~58 px for ambiguous PAD | Do not weaken PAD or raise a global face-size floor. A already benefits from valid smaller faces; B generally becomes reliable when the person gets closer. Prefer waiting for the better track moment and collecting opportunistically |
| Camera scheduler / USB audit | Oct 13-14 completed face results reach the recorder with median face age ~4 frames on A and ~3 on B, so B is not being starved by the deferred face scheduler. Full-day Oct 14 telemetry shows both cameras with 0 reconnects, 0 reader restarts, 0 repeated frames and 0 ring exhaustion; mature unique FPS median ~29.96 on A / ~30.01 on B. Kernel logged 342 UVC warnings, but 333 (97.4%) were within 30 s of an engine-run boundary and 341/342 within 60 s. The few farther-out URB warnings still coincided with healthy ~30 FPS telemetry and self-recovered | Keep the current bounded/deadline-aware scheduler; do not add face worker threads or lower camera quality. Treat UVC messages as a hardware watch. Only escalate to cable/port troubleshooting if warnings begin to coincide with reconnects, repeated frames, sustained FPS loss or recorder drops |
| Inside-camera light regime | Oct 14 telemetry: at 16:00 local the inside detector signal was usable 100% of samples with room-meter median ~117.6 against target 115; usability fell through 17:00 and reached 0% after 18:00 as ambient light disappeared. Hardware gain is already at its physical max 100; shutter 200 is a deliberate software cap | Do not raise shutter just to fix after-hours darkness: daylight/occupied-hour capture is already healthy, while extra shutter would trade motion sharpness for night brightness |
| Identity-switch hard case | Across Oct 5-6, one numeric camera track was accepted as one identity, disappeared into tracker-lost state, reappeared with a large localization jump, returned to unknown, then accumulated enough fresh evidence to accept a different identity | Real pilot proof that a raw tracker ID can span multiple recognition epochs; a gallery keyed to `(camera, track_id)` would contaminate itself |
| Recent natural non-accepted envelope | Current Oct 13-14 scan: 2,277 sessions, 3,405 deduped face-match results; score median 0.1512, max 0.4054. Exactly 1 result reached 0.40, **0** reached the 0.42 hold threshold, and all 3,405 remained `unknown` | Strong operational evidence that ordinary recent traffic stays below the current six-person gallery boundary; not an independently labeled false-match rate |
| Natural known-return operation | 70 non-validation Oct 5-6 sessions contained 80 accepted camera tracks; accepted decision score min ~0.504, median ~0.597, max ~0.731 | Useful operational positive range, but repeated tracks/sessions are correlated and automatic names remain system output rather than independent truth |
| High-score non-accept safeguards | 5 never-accepted tracks exceeded 0.50. Four lacked enough repeated strong samples; one was blocked because the same identity was already localized on another track | Existing repetition and exclusive-localization rules prevented single-frame/high-score evidence from becoming a durable lock |

The practical conclusion is important: **we do not have a data shortage**. We have an *independent-label assembly task*. Existing automatic identity output should narrow the search space; visual LLM-agent review can provide labels independent of recognizer output, but it remains agent-reviewed evidence rather than human ground truth.

### Decisions currently held

- **Use existing pilot footage first.** Do not collect a new dataset until the archive fails to answer a specific question.
- **Automatic labels are search hints, not evaluation truth.** They may nominate a session/person for review but cannot validate the recognizer that produced them.
- **Identity candidates must be event/track/time-specific.** A recording can contain several different people while its manifest lists one known label, and a tracker ID can cross people. Intersect each fragment with the review agent's `source_start_frame..source_end_frame`, then join recognition evidence by sidecar `sample_index`; do not use the camera's long-running `frame_index`.
- **Agent-reviewed Passage labels are valuable but scoped.** They can provide a recognizer-independent same-person judgment across camera fragments in one crossing; they are not human ground truth, and a descriptive shirt label is not automatically a durable cross-day identity.
- **Keep visual reviewers blind to recognizer identity labels when deciding same/different.** Automatic labels may nominate cases for review, but the visual decision itself must come from pixels/provenance, not from the matcher output being evaluated.
- **One LLM-agent pass is not enough to validate automatic association.** Treat a single review as provisional evidence. Before enabling any automatic cross-visit linking threshold, require replicated blind agreement from independent LLM-agent review passes across held-out visits and keep disagreements as unresolved rather than forcing consensus. No human reviewer is assumed.
- **Start with cross-day enrolled identities.** They let us compare natural doorway faces against trusted guided enrollment anchors before solving anonymous clustering.
- **Keep anchors frozen during evaluation.** A probe must never improve the reference that is used to judge that same probe.
- **Equalize trusted anchor budgets across profiles.** Max-over-anchor scoring gives identities with more anchors an artificial advantage even for unrelated probes; extra observations may remain review evidence without becoming additional match anchors.
- **Judge every retained sample before trusting selected anchors.** A dominant cluster can produce excellent trusted anchors and an excellent global median while one minority observation belongs to another person. Preserve lower-tail per-sample consistency and tracker ambiguity as first-class review evidence.
- **Tracker continuity never authorizes persistent gallery updates.** The Oct 5 identity-switch track remained a valid tracker ID while the accepted face identity changed; every stored face must independently agree with stable anchors.
- **Track identity needs epochs, not just IDs.** A loss/reappearance or equivalent continuity break starts a new encounter even if TrackTrack reuses the same numeric ID.
- **An epoch is necessary but not sufficient.** Association ambiguity or a plausible within-active-track switch must block/split gallery evidence even when the numeric track never enters lost state.
- **Prefer false splits over false merges.** Duplicate provisional profiles are recoverable; contaminated profiles create feedback loops.
- **A profile may never contain a cannot-link pair.** If review discovers two already-linked encounters are different people, split them before recording the contradiction (or reject the cannot-link action until that split happens). Do not leave an internally contradictory profile in place.
- **Durable reviewed anchors must keep compact source provenance.** Persist the trusted observation ID plus source frame/time, camera/epoch and relevant quality/pose metadata with each saved anchor. The bounded shadow inbox will eventually prune its original row, so a hash alone is not enough to explain or visually re-review durable biometric evidence. Do not persist face pixels for this purpose.
- **Admin actions must not depend on ephemeral inbox rows.** The deployed review API freezes involved encounters before journaling link/split/cannot-link state; append-only actions never rely only on the bounded shadow inbox.
- **Deletion must not silently rehydrate from the shadow inbox.** The deployed durable store tombstones deleted encounter IDs, and the review feed suppresses those IDs even while the original bounded shadow row still exists.
- **Prefer reviewable current footage.** Use 15 FPS current-pipeline recordings for identity truth when available. Low-rate 2 FPS event recordings can locate a case but may miss the exact recognition frame and should not be treated as precise visual ground truth.
- **No new live model yet.** Current evidence does not justify OFIQ, a second recognizer, another face detector, body ReID, or additional pose inference.
- **No vector database.** A few hundred or low thousands of 512-D templates are computationally trivial compared with face inference and evidence quality.
- **Collect vectors once, analyze offline.** The live shadow store is evidence capture only. Clustering/association experiments read it later and cannot write back into recognition.
- **Keep SQLite persistence on the existing status thread; do not add a gallery writer service/thread.** On Jetson at the full 5,000-row cap, worst-case one-row steady-state flushes measured ~16.2 ms median / ~17.6 ms p95 with exact retention pruning. At roughly 530-630 retained rows/day that is only about 9-10 seconds of SQLite work per day total, and bursts are batched. The camera hot path only pays the ~0.07 ms in-memory copy/queue cost, so another writer would add lifecycle/locking complexity without a measured bottleneck.
- **Do not change recorder fidelity or retention for gallery convenience.** The recorder is a high-throughput rolling evidence archive with its own reserve/cleanup policy; the native shadow gallery is tiny, bounded and purpose-built for biometric evaluation. Keep those responsibilities separate instead of trying to make lossy review media serve as a lossless face-feature store.
- **Keep the current deferred face scheduler; do not add another recognition worker pool.** B-camera completed face evidence is at least as fresh as A at the recorder boundary (median ~3 vs ~4 frames old), live status shows no face backlog/evictions, and the engine sustains 30/30 FPS with pairing ratio 1.0. Extra workers would add CUDA ownership/ordering complexity without evidence of starvation.
- **Keep the 1.5 s per-epoch shadow sampling interval.** A deduped completed-match replay over Oct 13-14 gives 1.0 s -> 1,130 retained rows / 105 track units with >=3 samples; **1.5 s -> 1,062 / 100**; 2.0 s -> 1,024 / 97; 3.0 s -> 993 / 96. The 1.0 s gain is mostly extra FRONT evidence: non-front pose retention at 1.0 vs 1.5 vs 2.0 s was CAMERA LEFT 78/67/65, CAMERA RIGHT 72/72/70, SIDE 42/42/41. So 1.5 s is near the useful knee: lowering it buys little diversity, while raising it starts shedding encounter evidence for very little extra retention window. Stop tuning this knob unless native pilot data contradicts it.
- **Do not re-gate native shadow embeddings with a second 50 px face-box floor.** The production pose path does not use `FaceConfig.min_face_size` as an acceptance gate, and current sidecars include successful live-PAD identity results with predicted face boxes below 50 px. Preserve those already-valid embeddings; use face size only as ranking/provenance metadata alongside centrality and consistency.
- **Keep new biometric stores owner-only on the appliance.** The shadow SQLite DB is restricted to the service owner on POSIX; any durable reviewed-anchor store must use the same privacy boundary. Git ignore is not an access-control mechanism.
- **Do not retain literal enrolled names in passive shadow evidence.** The live shadow store persists backend-scoped pseudonymous label fingerprints for change/distinct diagnostics; human-readable identity names remain with the authoritative enrollment/attendance owners, not the research inbox.
- **Reuse Enrollment + Recordings for agent review; do not add a second gallery app.** This is now deployed: Enrollment owns the compact pseudonymous review list/actions, and each retained encounter deep-links by source session/time into the existing dual-camera Recordings viewer.
- **Do not use the low-score nearest enrolled label as an unknown-person signature.** On Oct 13-14, 232 tracks changed nearest enrolled candidate across face results while all results stayed below hold threshold. That nearest label is ranking noise, not durable identity evidence.
- **Preserve repeated-match and exclusive-owner safeguards.** The pilot contains concrete cases where these prevented a high single score from becoming an identity decision.

### Hypotheses to test

These are questions, not design commitments:

1. **Natural cross-day AdaFace separation is large enough** that a conservative threshold + runner-up margin can associate high-quality visits while abstaining on uncertain cases.
2. **A small set of stable diverse anchors beats continual template growth.** More observations may help review/coverage without becoming matching references.
3. **Encounter-level aggregation beats single-frame maxima.** Several consistent frames from one visit should reduce lucky impostor matches, but adjacent frames still count as one visit, not independent evidence.
4. **Existing cheap quality signals are sufficient for capture selection.** Add FIQA only if held-out cross-visit failures show that current quality ranking misses useful faces.
5. **Broad pose diversity is enough.** Exact head-angle estimation is unnecessary unless natural side-view failures prove otherwise.
6. **The live pipeline already computes most required evidence.** A shadow gallery should reuse completed PAD/AdaFace work rather than trigger a second inference path.

### Rejected or deferred ideas

| Idea | Current decision | Revisit only if... |
| --- | --- | --- |
| Automatically merge provisional profiles | **Reject** | Never by simple similarity/transitivity; only an explicitly safer reviewed mechanism earns reconsideration |
| Let accepted observations become future anchors automatically | **Reject** | Independent held-out testing demonstrates update safety and rollback is built first |
| Single-linkage / "A~B, B~C, therefore A=C" clustering | **Reject** | No current reason; this is exactly the contamination/chaining failure to avoid |
| Treat a session's `known_labels` as the identity of each reviewed crossing | **Reject** | Never; exact reviewed track fragments must nominate the candidate because multiple people can share a recording |
| Re-embed recorder MP4 pixels and call it the live face result | **Reject** | Only if a future lossless/native face source proves replay fidelity; an exact current match frame already failed a direct fidelity check |
| Treat a 2 FPS saved frame as the exact face that produced a live match | **Reject** | Only the source-timed recognition frame can make that claim; low-rate video is for navigation/context |
| Treat `(camera, track_id)` as a durable person/profile key | **Reject** | A real pilot ID crossed a lost/reappearance boundary and later formed a different recognition lock |
| Use low-score nearest enrolled label to cluster unknowns | **Reject** | Recent unknown-heavy tracks frequently changed nearest label without approaching the hold threshold |
| Add OFIQ / CR-FIQA / SER-FIQ live | **Defer** | Current quality features fail to predict cross-visit usefulness on real pilot data |
| Add a separate face detector or richer landmarks | **Defer** | Measured natural capture failures are primarily geometry/side-view failures |
| Add a second face recognizer for consensus | **Defer** | AdaFace false matches remain unacceptable after conservative scoring and the second model shows genuinely uncorrelated errors |
| Body ReID for durable identity | **Reject for now** | Face evidence proves insufficient and clothing/session instability can be handled safely |
| Store every good-looking frame | **Reject** | Bounded diverse samples fail to preserve enough evidence for review |
| Build a vector database/service | **Reject for current scale** | Simple in-process comparison becomes a measured bottleneck |

### Active research queue

Work in this order unless new evidence changes the priority:

1. **Keep runtime-risk measurement reproducible.** The evaluator deduplicates cached `match_frame_index` results, measures score pressure/nearest-label instability and surfaces simultaneous same-candidate contradictions without exposing names.
2. **Operate the deployed shadow collector as evidence capture only.** It is already live, epoch-aware, bounded, live-PAD gated and disconnected from official matching. Verify new observations/DB health; do not add model work.
3. **Operate the deployed offline encounter/profile core.** Epoch provenance, equal bounded anchors, full-encounter lower-tail consistency, cannot-link invariants, durable source provenance, tombstone deletion and reversible review actions are implemented. Similarity remains advisory.
4. **Keep poisoning regressions in the test suite:** tracker loss/reuse, in-place ambiguity, strong identity contradiction, majority/minority mixed encounters, one lucky high match, simultaneous-track conflicts, A~B~C transitive chaining, stale PAD and duplicate adjacent frames.
5. **Use the deployed Enrollment + Recordings review loop** to freeze and label the first real native provisional encounters. Exact/near playback provenance must stay visible; no second review UI is needed.
6. **Turn reviewed native actions into a reproducible cross-visit score report.** Measure linked/same-profile positives separately from cannot-link negatives, and track which labels are single-pass versus replicated review evidence. Automatic cross-visit association stays disabled until held-out agent-reviewed native evidence with replicated blind agreement demonstrates a safe operating region.

### How to update these notes

- Promote a result to **Evidence we have** only when it is reproducible and its source/limitations are clear.
- Move an idea between **held / deferred / rejected** when measurements change the tradeoff; state the reason, not just the outcome.
- Delete superseded hypotheses instead of accumulating stale bullets.
- Do not turn experimental thresholds into production constants here. Record the dataset and operating point that earned them first.
- Keep private names, crops, vectors and sensitive review artifacts out of Git; retain only aggregate findings and reproducible tooling.

## The failure we must prevent

One wrong association can cause an escalating failure: a stranger's embedding enters a profile, then resembles a third person's sample, then makes later incorrect updates look plausible. More embeddings do not necessarily mean more independent evidence. Consecutive frames of the same bad crop are not independent confirmations.

The design should make **false merging much harder than creating duplicate provisional profiles**. A duplicate can be reviewed later. A contaminated identity can affect every subsequent visit.

Initial rules worth preserving:

1. **Official enrolled identities are authoritative.** Do not silently add or replace their trusted embeddings. A refresh needs deliberate review and a reversible change.
2. **Keep three distinct concepts:** a temporary camera track, an anonymous/provisional profile, and a confirmed enrolled identity. A track ID is not a cross-visit identity.
3. **No automatic profile-to-profile merge.** Especially avoid transitive rules such as "A resembles B and B resembles C, so A equals C."
4. **Do not let uncertain new samples redefine the reference used to accept later samples.** Keep stable anchors separate from replaceable, lower-trust observations. Only explicitly approved evidence may change trusted references.
5. **Search for contradictions.** Compare against competing profiles; consider simultaneous distinct tracks, tracker switches, bad crops, PAD uncertainty, and competing near-matches. Prefer abstention to a forced answer.
6. **Every association is explainable and reversible.** Preserve the source time, camera, quality signals, match evidence, model version, and reason for the decision.

These are safety properties and working hypotheses, not a claim that one score threshold can guarantee identity.

## What to score

Do **not** collapse everything into a single "person is 95% good" number. Keep separate signals with different purposes:

| Question | Useful evidence | What it decides |
| --- | --- | --- |
| Is this face image usable? | Native face pixels/eye span, landmark confidence, blur, exposure, clipping, AdaFace embedding norm | Discard or rank a capture |
| Is it probably the same person? | Similarity to **stable** references, competing-profile scores/margins, agreement across independent visits, track contradictions | Suggest association, or abstain |
| Does this profile cover useful views? | Coarse front/side/vertical categories, pose reliability, diversity, camera conditions | Which view is missing or weak |
| Would this sample improve anything? | Better quality than a comparable saved view, meaningful diversity, correct identity evidence | Ignore, retain provisionally, or propose replacement |

Start with the signals the pipeline already computes. AdaFace feature norm is a useful **relative** quality cue, but is not an identity probability. Likewise, a large sharp crop can still show the wrong person. YOLO pose helps with broad view selection but does not supply perfect yaw/pitch; do not add extra head-pose inference until measured capture errors justify it.

An initial gallery could hold a **small, bounded, diverse set** of observations rather than all frames or an obligatory eight to ten crops. Capacity, pose buckets, and replacement rules should follow the pilot data, not an arbitrary quota. Favor varied, consistently identified samples over repeated frontal near-duplicates.

## Working architecture: deployed shadow capture, gated review layer

The deployed extension is a **shadow evidence collector attached to existing completed face results**, not a second detection or GPU pipeline. Profile grouping and agent review remain offline/advisory and are not allowed to change official recognition:

1. Existing recognition and PAD run as they do now. Official identity and attendance behavior do not change.
2. For an eligible, authorized face that remains unknown or uncertain, record a **bounded candidate observation**. Do not assume a low enrolled-match score proves a new identity.
3. Evaluate the observation against stable provisional references and all credible competitors. A tentative link is not a trusted update.
4. Retain only evidence that meaningfully improves view coverage and passes identity-consistency checks. Ambiguity, poor PAD evidence, or a competing match means **no automatic enrollment update**.
5. Show provisional groups and supporting evidence for reviewing-agent confirmation, separation, or explicit link. Promotion to a named identity uses the existing authoritative enrollment owner and remains a separate explicit action.

### LLM review contract

The provisional gallery is reviewed by **LLM agents**, not by a separate human-in-the-loop process. The review surface and durable state must therefore make each decision reproducible from source evidence rather than from prior model output:

- Inspect exact/near Recordings provenance, camera/track/epoch boundaries, PAD state, pose/quality metadata, encounter consistency and credible competing profiles together.
- Keep the visual same/different decision blind to automatic recognizer identity labels. Labels and similarities may nominate what to inspect, but they do not supply truth.
- Use three identity outcomes: **same person** -> explicit `link`; **different people** -> explicit `cannot_link`; **indeterminate** -> do not force either relationship. `split`, `allow_link`, freeze and delete remain reversible maintenance actions.
- Persist source provenance and the explicit action journal so a later agent pass can reproduce the evidence. Do not store hidden chain-of-thought or free-form biometric narratives as authority.
- Consequential labels used to justify an automatic threshold require replicated blind agreement from independent LLM-agent passes. Disagreement remains unresolved; false split is preferred to false merge.

Prefer temporary in-memory candidates and a modest local evidence store only when necessary. Avoid persistent raw-crop collections, unlimited queues, retraining, an additional live recognizer, a vector database, and new services without a demonstrated need. A few hundred identities are not, by themselves, a reason for a vector database.

## Research baseline and the remaining unknowns

Published work gives useful direction, **not transferable SmartCampus thresholds**:

- [AdaFace, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Kim_AdaFace_Quality_Adaptive_Margin_for_Face_Recognition_CVPR_2022_paper.html): feature norm can reflect image quality. It does not prove identity or useful view diversity.
- [NIST FRTE 1:N](https://pages.nist.gov/frvt/html/frvt1N.html): distinguish wrong matches for people **absent** from the gallery (false positive identifications) from missed returns (false negatives). Gallery size and operating threshold matter.
- [ISO/IEC 29794-5:2025](https://www.iso.org/standard/81005.html) and [OFIQ](https://github.com/BSI-OFIQ/OFIQ-Project): structured face-image quality assessment exists; assess it offline before deciding to add another quality model.
- [Biometric Backdoors / Template Poisoning, EuroS&P 2020](https://arxiv.org/abs/1905.09162): automatic template updates can drift and become vulnerable to contamination. Immutable trusted references and controlled promotion directly address this risk.

Questions the **pilot footage** must answer:

- How often do people naturally present a face large and clear enough for useful AdaFace matching? Are side views actually reliable with our present crop geometry?
- How do similarity scores differ for the *same person across visits* versus *different people*, including unknown people who are not in the gallery?
- How often does TrackTrack switch IDs, or does pose/PAD fail in a way that could join two people?
- Does feature norm, existing image quality, pose diversity, or a simple combination best predict a useful held-out match?
- How many **distinct useful** samples per person are enough? Does keeping additional angles improve results, or merely increase storage and risk?
- What happens when the gallery grows beyond the six currently enrolled identities? How much uncertainty and agent review should we accept to avoid false merges?
- How much new work fits under actual Jetson busy/overload conditions without harming camera freshness, PAD, enrollment, or recording?
- What data collection, consent/authorization, retention, access, and deletion rules apply to **unenrolled** visitors? Anonymous embeddings remain biometric data.

## Pilot-first work plan

### 1. Establish truth before tuning

Use a **small, representative sample of existing, authorized recordings**, including different days, views, lighting, traffic levels, and camera paths. Label which visits belong to the same person and which people must remain distinct; include identities absent from the current gallery. Keep source-frame/time provenance and review uncertainty. Do not treat Passage output or current face labels as infallible ground truth.

Split evaluation by **visit/session or day**, not by adjacent frames. The test visits must not also supply the reference gallery. Preserve a held-out set before selecting thresholds or comparing approaches. Begin small, then deliberately add hard examples. Do not build a large annotation project before checking whether the first sample answers the main questions.

**Available read-only tooling:** Run these commands from the repository root; they use the existing virtual environment and do not access cameras or alter enrollment:

```powershell
.\.venv\Scripts\python.exe -m pipeline.production.recognition.pilot_gallery_eval inventory pipeline/production/recording/data
.\.venv\Scripts\python.exe -m pipeline.production.recognition.pilot_gallery_eval review pipeline/production/recording/data
.\.venv\Scripts\python.exe -m pipeline.production.recognition.pilot_gallery_eval registry data/runtime/enrollment_registry.json
```

`inventory` counts the recording evidence. `review` selects a small number of promising **session, camera, track ID, sample-index** moments to inspect using the existing recording viewer; it does not assign identities or export crops. `registry` checks separation between stored guided samples. Run on the Jetson or provide the local registry path as appropriate. All outputs avoid saved identity names and raw vectors.

Once a blind visual review agent has labeled the relevant identities independently of recognizer output and the existing models have produced fresh embeddings for distinct visits, put the **private** observations in an ignored local JSONL. Each line must have `encounter_id`, `capture_group_id` (recording/session/day), pseudonymous `person_id`, `split` (`reference` or `probe`), `reviewed: true`, exact `backend` namespace, and a numeric `embedding` array. Multiple rows per encounter are permitted. Capture groups cannot occur in both splits. For any production-threshold claim, the underlying labels must also have replicated blind agreement from independent LLM-agent review passes. Then run:

```powershell
.\.venv\Scripts\python.exe -m pipeline.production.recognition.pilot_gallery_eval visits data/private/reviewed_face_visits.jsonl
```

This reports separate **per-encounter** known-correct, known-wrong, abstained, nonmember-false-match, and nonmember-rejected counts across experimental threshold/margin combinations. It holds reference vectors fixed. Do not interpret these diagnostics as calibrated recognition probabilities or use their threshold grid in production without further validation. An independently agent-reviewed label and an embedding extracted from the *actual source face* are still necessary; the sidecars alone cannot supply either.

### 2. Measure the existing approach offline

Replay those windows through the real production models or reuse already trustworthy embeddings and crop evidence where possible. Start with plain cosine similarity, existing quality metadata, coarse view categories, and a stable-reference matcher. Inspect false associations and missed repeat visits **per visit**, not per correlated frame. Review challenging examples and capture why they failed.

Compare a few understandable policies only: a single stable reference, a small set of stable diverse references, and quality-aware candidate selection. Treat clustering as a **review suggestion**; do not automatically merge saved profiles. Keep thresholds experimental until unknown-person false matches and gallery-size effects have enough evidence. Zero observed errors in a tiny test does not establish safety.

### 3. Decide whether more technology is earned

Use the failure evidence to choose the smallest fix:

- **Good crops but identity confusion:** improve reference selection, abstention, or matching policy; not necessarily the recognizer.
- **Bad pose/crop coverage:** inspect geometry and alignment first; trial a richer landmark or face model **offline** only if it clearly helps.
- **Quality ranking predicts poorly:** compare OFIQ or another FIQA method **offline** against the existing metadata before adding a live model.
- **Too much extra GPU work:** reuse existing embeddings, reduce unnecessary capture and storage, or defer work; protect the current camera deadline.
- **Not enough reliable footage:** keep assisted/guided enrollment rather than pretending continuous capture solves it.

Prefer an explicit **no-build** decision to an unmeasured feature.

### 4. Shadow pilot - deployed and evidence-only

**Status: deployed.** The current Jetson collector records only already-computed native AdaFace observations, is live-PAD gated, epoch-aware, bounded to 5,000 rows, owner-only on disk, pseudonymizes match labels, and has no write path into official recognition, attendance, or enrollment. Continue measuring appliance health and evidence quality; do not add a second model/service.

### 5. Enable limited, reviewed value - deployed, automatic linking still disabled

**Status: deployed.** Enrollment now exposes a compact pseudonymous provisional-review list with exact/near Recordings links and explicit freeze/link/split/keep-separate/allow-link/delete actions. The server freezes ephemeral evidence before journaling, preserves compact trusted-anchor provenance, rejects cannot-link pairs that still share a profile, and tombstones deletion so shadow rows cannot recreate reviewed evidence. No action promotes a person into official enrollment, and automatic association remains disabled.

## Decision and stop conditions

Proceed only if the evidence shows **real value over today's guided enrollment**, with acceptable wrong-association risk and measurable compute/storage cost. Report, at minimum:

- Wrong cross-person links and mistaken sample admissions; distinguish these from duplicate profiles.
- Successful recognition of held-out repeat visits and rejected unknown visitors.
- Quality/view coverage achieved per person over time, and how often the reviewing agent needs to correct a suggestion.
- Added CPU/GPU time, queues, source age, processed FPS, PAD completion and recording behavior on the Jetson.

Use realistic confidence intervals and hard examples. Do not pick an apparently precise risk target or hard-code thresholds before the pilot establishes a meaningful baseline. If identity association cannot be made safely, ship **quality-ranked capture suggestions and assisted enrollment only**. That is still a useful result.

## Guardrails for any later implementation

- Never automatically merge two persistent profiles or promote a provisional identity to a confirmed name.
- Never let a low-trust observation alter the trusted reference that approved it; preserve original evidence and rollback.
- Keep PAD failures, uncertain matches and tracking contradictions out of trusted reference updates; a current live PAD pass is not by itself sufficient evidence for permanent storage.
- Use existing data/model owners and deadline-aware scheduling; no separate camera reader, Jetson inference service, or duplicate embedding registry.
- Treat face crops, vectors, timestamps, profile links, and source media as controlled biometric information. Use authorized data, minimal retention, restricted access, and deletion that covers derivatives.
- Keep pilot data and evaluation evidence out of Git. Document policy and validated conclusions here; keep implementation details with [the pipeline owner](pipeline/pipeline.md) if work is accepted.

**Next concrete step:** collect the first qualifying native shadow encounters, perform blind LLM-agent visual review/link or keep-separate actions through Enrollment + Recordings, replicate the consequential same/different labels, then generate an agent-reviewed unknown-to-unknown positive-vs-negative score report from durable reviewed state. The production inbox currently has 0 qualifying encounters, so there is no honest threshold to enable yet. That native report - not synthetic tests or guided-enrollment scores - decides whether any automatic association policy is ever enabled.
