# Passage detection

This is the canonical engineering guide for SmartCampus doorway passage detection. Production has one implementation, frozen **V30**. Historical candidates and research artifacts are evidence only and are not selectable production modes.

## Current status

V30 is deployed and the software-side acceptance workflow is ready. Development and negative-falsification evidence are strong enough to justify the current candidate, but **fresh installed-camera positive/crowded acceptance is still missing**. Do not claim production passage certification until the V9 physical capture, blind truth freeze, live-output score, secondary replay, exact-person linkage review, and representative person-load Jetson qualification are complete.

The current frozen acceptance assets are:

- plan: `pipeline/validation/experiments/passage_research/frozen/sep07_controlled_real_acceptance_v9_bound_runtime_live_v30.json`
- plan SHA256: `3df09148e8720d9f0d31ddb7300f31901e1f653976928d78d0fa3cb57013872b`
- operator run sheet: `pipeline/validation/experiments/passage_research/frozen/v9_operator_run_sheet.txt`
- frozen production candidate: `pipeline/validation/experiments/passage_research/frozen/candidate_v30_ignore_preexisting_active_arrival.json`
- candidate SHA256: `bce6c857e6d68312f77d2bab9e1e5f19bbd2424bde6d19c822a1e9d3d3be29c7`
- candidate ID: `passage_personvit_v30_ignore_preexisting_active_arrival_dev`
- frozen PersonViT model SHA256: `2349528f4c97d519a80f99ff4d8950993de7f2e37801d4c3bc8a445448b37d23`
- production config SHA256 bound by the V9 plan: `88720f33af94aa2c78e747da1a656346dfb48ed439cf25f1cf2ebe1ada45ae27`
- installed replay-plan SHA256: `5c17cede57399ac22516fe09deb33a74dbc773caf593a93ef0db5e8029d27236`
- automatic recorder source SHA256: `7ee46d52011419ed35fb801cd2267ea37dc29a71322e480bc6a402ee28f7baf9`
- recording session source SHA256: `1897552b94be320249f799a6abeda81c2a8638d72ed76a8297d6838ca41c7a80`

V9 supersedes V8 for capture provenance only. The qualified shared YOLO-pose runtime and inside dark-frame signal gate changed after V8 was frozen, so V9 binds the current config, runtime backend, signal gate, YOLO/SFSORT wrapper and config, top-down pose wrapper, active YOLO-pose runner, and detector/pose TensorRT engines in addition to the existing V30, recorder, and PersonViT dependencies. The first V9 live preflight also exposed a separate recorder archive-scan memory failure: loading about 10,000 manifests at once crossed the recorder's existing `MemoryHigh` and stalled its writer. The recorder now streams startup/recovery/retention manifest scans, which restored zero-drop background recording without changing the memory limit or passage behavior. V30 behavior, handoff zones, thresholds, PersonViT, SFSORT policy, physical script, and statistical gates are unchanged. Keep V8 as historical evidence; do not roll production back to satisfy its stale hashes.

## Production design

### One causal path

Root `config.json` is the only production policy. It controls passage enablement, shadow behavior, PersonViT artifacts, and the installed inside/outside handoff zones. There is no production passage mode switch and no live copy of research thresholds. `smartcampus.config` rejects retired passage keys rather than silently selecting an older detector.

The live path is:

```text
1080p A+B camera frames
  -> YOLO26n person detections
  -> camera-local SFSORT raw tracks
  -> sparse PersonViT crops for active tracks
  -> camera-local PersonViT stabilized track IDs
  -> endpoint geometry, timing, and raw-lineage continuity
  -> cross-camera appearance, physical, dedup, and ambiguity gates
  -> PassageReconciler
  -> confirmed entry/exit + exact-track identity linkage
```

`v30_profile.py` contains the frozen production semantics. `v30.py` contains reusable V30 primitives. `v30_runtime.py` owns bounded long-lived state. `personvit_tensorrt.py` owns production PersonViT inference. `logic.py` contains shared passage types, reconciliation, recording geometry, and historical validation baselines. `HandoffTransitionDetector` is not production-selectable behavior.

### Identity is fail-closed

Keep these identifiers separate:

- **Raw SFSORT ID**: camera-local tracker output. It may provide causal lineage timing and geometry, but it is not durable person identity.
- **V30 stable ID**: camera-local PersonViT-stabilized track identity used for passage matching.
- **Face identity**: independently accepted enrolled identity. It may resolve a passage only through the exact saved raw/stable endpoint mapping.

Never relabel a passage by nearest person or nearest timestamp. A confirmed handoff may expose a provisional name on the exact opposite-camera track, but that is display/attendance linkage only. It is not face recognition and does not grant access.

Wrong-person association is a hard failure. When evidence is ambiguous, abstain rather than attach the event to the wrong person.

### Live execution stays bounded

Production remains latest-only at camera cadence. V30 does not queue camera work or wait to fill batches.

- PersonViT embedding interval: 100 ms per raw track.
- Maximum PersonViT batch: 8 crops.
- Source appearance history: 10 s.
- Physical-gate feature observations use a short rolling horizon.
- Galleries, raw/stable histories, delayed evidence, and identity mappings are pruned.
- No tracked people means no PersonViT inference.

The TensorRT wrapper verifies the frozen ONNX SHA, TensorRT compatibility, engine SHA, engine size, tensor contract, and manifest before serving inference.

### Recording is evidence, not truth

Normal recording policy is 2 FPS paired background and 15 FPS paired event recording. High-rate coverage may start from a candidate-independent doorway-near person signal on either camera. Passage pending/confirmed state can extend an event, but it is not the only route to high-rate coverage.

Inside pose remains a compatibility trigger because production inside pose is already doorway-gated. Outside pose alone is intentionally insufficient so ordinary distant hallway walk-bys do not become 15 FPS events merely because a person is visible.

Recorder protection remains fail-closed on direct faults and never feeds passage decisions. Engine-down, camera-ring backpressure, critical memory pressure, and excessive temperature may suspend recording; warning-level memory or temperature may reduce recording cadence. Engine throughput by itself is telemetry, not a recorder gate. Sep-7 installed-camera evidence showed person-heavy throughput dips persisted after recording stopped while camera-ring exhaustion stayed zero, so suspending on throughput hid the crossing evidence without relieving the load. Uniform 2 FPS background recordings remain useful negative evidence but are not a valid substitute for timing-sensitive positive acceptance.

## Downstream passage semantics

### Roster and physical occupancy are different

Current camera presence corrects stale roster identity: an accepted inside sighting ensures that exact name is present, while an accepted outside sighting removes only that exact name. A confirmed exit also removes its exact identity when known. Tracker loss and time off-screen never mean exit.

The durable passage roster is intentionally identity-weighted. An accepted enrolled identity may remain inside after its track disappears until an exact named exit or accepted outside sighting clears it. Anonymous crossing evidence may remain internally for late identity linkage, but it never creates durable occupancy by itself. Terminal and attendance diagnostics may still show durable known occupancy, but room automation does not let that roster manufacture physical presence.

Automation's empty/non-empty signal comes only from current inside-camera tracks. While at least one inside track exists, a durable known name may conservatively explain a temporarily anonymous track for recognized-mode continuity. Once current inside tracks fall to zero, automation treats the room as empty even if the durable roster is stale. Stale or missing engine/inside-camera status pauses automation rather than guessing.

### Attendance uses bounded evidence

Attendance is known-person only. Anonymous passage events are not journaled, and legacy anonymous rows are removed when the attendance store opens. The desktop class roster is narrower than the identity system: only enabled identities whose role memberships include `student` count toward attendance, while memberships may be combined, for example `student` + `admin`. The legacy scalar `role` remains in identity payloads for compatibility, but new role-aware consumers use `roles[]`.

A passage gaining later exact-track identity updates its existing event ID in place. A conflicting accepted face removes the provisional named passage instead of leaving stale attendance. Accepted `seen_inside` observations provide presence evidence between doorway events. New journal rows keep the accepted camera `track_id` so later UI/debugging can distinguish continued tracking from reacquisition without adding inference work.

If a known person is later accepted on the outside camera without a confirmed exit, record the outside sighting but do not invent a checkout time. Attendance exposes two duration meanings instead of forcing one number to do both jobs:

- **At least in room** is a conservative lower bound built from clean matched entry/exit visits plus repeated accepted inside evidence when the next supporting inside observation or confirmed exit arrives within 10 minutes. Any unconfirmed doorway hypothesis inside an interval invalidates that interval; accepted outside evidence and repeated confirmed entries also break continuity rather than claiming time across a possible unseen departure.
- **Likely in room** is a separate medium-confidence estimate that never bridges more than 30 minutes without fresh evidence. Same-side sightings carry the bounded gap, confirmed crossings pin the transition, and a camera-only side change splits the bounded gap at its midpoint. It may be higher than the lower bound, but it is never presented as confirmed time.

Raw heartbeats and unconfirmed doorway hypotheses remain stored for those calculations, but the desktop does not render each one as a top-level event. Same-side accepted presence with no confirmed crossing and no gap over 10 minutes becomes one semantic timeline moment. Confirmed crossings start new top-level moments. Supporting sightings and unconfirmed doorway evidence sit on an expandable branch. New track IDs let a branch distinguish a real reacquisition (`Seen again`) from an ordinary heartbeat.

For historical days that predate the attendance journal, Attendance recovers confirmed named passages plus sparse accepted inside/outside identity sightings from saved recording metadata. Those recovered sightings can support the same bounded duration estimates but never become current occupancy. Review-summary v3 stores compact first/last accepted identity presence per camera, so new and backfilled recordings can answer this without reopening frame metadata. Older summaries fall back to scanning JSONL only for recordings already known to contain an accepted identity. Historical recovery never decodes video or reruns inference. A person/day observation may deep-link into Recordings at the same timestamp with the person filter applied; do not create a second video viewer inside Attendance.

### Automation and door access consume passage conservatively

Room power policy has three meanings: `open` accepts any person currently visible on the inside camera; `recognized_only` requires current inside presence plus either a current recognized track or a durable recognized name that can bridge temporary identity loss; `hosted_guests` latches an authorized occupied session when a recognized person is present and keeps its currently observed guests permitted until the room fully empties.

No mode lets a durable roster entry keep an otherwise empty room occupied. Here recognized means an enabled enrolled identity; a future room-specific allowlist must replace that predicate for power. Every mode saves confirmed light state at its light-shutdown deadline and restores it when access becomes active. The one-way IR AC uses a separate off-only vacancy deadline and is never part of restore. Expired passage events never change the ledger.

Door access deliberately does not use durable occupancy. Any current inside doorway pose refreshes unlock. Outside unlock requires an accepted, enabled identity whose enrolled role is allowed and whose eye distance, or common box-height fallback, is at least 10% larger than every denied posed track. Stale status never starts or extends unlock, and GPIO remains behind the door actuator boundary.

### Late identity stays exact-track only

Identity may resolve after a track leaves the frame. Passage identity attaches to the saved `(slot_id, track_id, timestamp)` endpoint. Do not replace that with nearest-person or nearest-time relabeling.

A confirmed handoff with identity on only one camera may expose that name on the exact opposite-camera track as a yellow passage-provisional label. It never sets face identity, affects tracking, or grants access. Accepted face evidence on that same track verifies or conflicts with the hypothesis, and the hypothesis expires when SFSORT retires the track.
## Evidence already completed

### Development candidate evidence

Touched synthetic development covered 120 worlds and 114 truth occurrences:

- 97 / 114 matched, 85.09% recall, 100% precision.
- Entry: 56 / 66 = 84.85% recall.
- Exit: 41 / 48 = 85.42% recall.
- Crowded patterns: 34 / 42 = 80.95% recall.
- 0 false events.
- 0 wrong-person links.
- 0 wrong-direction events.
- Aggregate false-event Wilson upper 95%: about 3.81%.

This is development evidence only. It is not installed-camera certification.

Other real falsification evidence:

- Aug-31 14:50 installed-camera incident replay: 1,119 paired frames over 74.6 s. The old live metadata had an exit hypothesis expire even though inside departure and outside appearance were about 202 ms apart. Current production replay confirmed the exit with a 467 ms replayed handoff interval, retained Raksmey on the confirmed passage, and produced zero frames with the same hard identity on two simultaneous tracks. The reconstructed review video is 960x540, so this is passage/tracker safety evidence rather than primary face-ID evidence. Jetson replay ran at 55.35 pipeline pairs/s with 20.01 ms cycle p95, 58.0 C peak GPU temperature, and 10.56 W peak sampled board input.

- Sep-6 reviewed background holdout: 18 noncrossing sessions, about 1.496 camera-pair hours, 0 V30 false events and 0 wrong-direction events. It provides no recall evidence.
- Touched archival batch 2 after truth correction: 4 true events, 0 false events, 0 misses. It is development-contaminated and is not acceptance evidence.
- Independent Market appearance transfer for the physical exit gate: 51 / 51 true exits and 0 / 10 false events. This is component transfer only, not end-to-end site acceptance.

### Independent archive negative evidence

The candidate-blind archive benchmark is frozen at:

- selection: `pipeline/validation/experiments/passage_research/frozen/archive_blind_benchmark_v1.json`
- selection SHA256: `9b922a22f3c3f562dcd8f4f6a8d6fa2e0ae9efdae8ac2c8df118fdce8992cadf`
- negative truth: `pipeline/validation/experiments/passage_research/frozen/archive_blind_independent_negative_truth_v1.json`
- truth SHA256: `2b7125d62112c302e6e1bb12a534b3088bcd7f2572df43aa4b63922bf1d10a83`

It contains 12 candidate-blind 15-minute windows, plus 4 additional untouched 15 FPS sessions totaling 72.507 seconds. Truth review used only `camera_a.mp4`, `camera_b.mp4`, and `timing.jsonl`; all selected truth-review files matched the frozen media hashes. No physical crossing was found in the independent set.

The post-truth V30 audit replayed metadata for 15 / 16 independent units, covering 9,597.31 seconds and 19,875 exact saved pairs. It observed 0 person-track rows and 0 V30 events. W001 remains video-only negative evidence because its raw metadata had already aged out. Do not infer a V30 replay result for W001.

The original 60-session high-cadence enrichment is not independent: 56 / 60 sessions were already present in Sep-5 development media. H057-H060 are independent but are quiet controlled-recorder-override negatives with zero people. None of this closes the positive/crowded recall gap.

### Sep-7 morning candidate-blind real archive

Before opening passage output or trigger metadata, the Sep-7 morning archive selection was frozen at:

- selection: `pipeline/validation/experiments/passage_research/frozen/sep07_morning_blind_v1.json`;
- selection SHA256: `1a86176d8e80674b48abc4ab1cef35e7a6546402bd5eb5db3d2a2c836c8aa0f0`;
- 8 fixed 15-minute chronological windows totaling 2.0 wall-clock hours;
- all 57 eligible 15 FPS morning sessions;
- 90 unique sessions and about 1.233 GiB of hash-bound media.

The media-only review verified all 270 selected camera/timing files against their frozen hashes before post-freeze provenance analysis. The high-rate material contains real doorway-near and multi-person activity, but most fragments do not independently show a complete crossing and therefore do not provide a defensible positive recall denominator. Post-freeze metadata showed 41 / 57 high-rate sessions were started by the candidate-independent `doorway_person` trigger and 22 / 57 had at least two simultaneous tracked people on one camera, so the corpus is useful real crowd/noncrossing pressure rather than merely passage-selected footage.

The same post-freeze analysis exposed the recorder defect that retired V7 before capture. Across the morning, 109 / 113 recorder health suspensions were caused by the old `engine_throughput_low` gate. Persistent telemetry showed camera-ring exhaustion remained zero during those low-throughput periods and that the dips commonly continued after recording had already stopped. Seventeen unique live V30 confirmations recoverable from the event history mapped into unsaved intervals created by those suspensions. Those event IDs are model output, not truth, so they cannot establish precision or recall; they demonstrate that the old recorder policy was destroying the evidence needed to evaluate real crossings. V8 freezes the corrected recorder policy.

### Sep-7 evening candidate-blind observational negative

After the recorder fix was deployed, a separate candidate-blind observational window forced 15 FPS recording without staged actors. Selection and physical truth were frozen before opening manifests, `samples.jsonl`, trigger metadata, tracks, identities, or passage output:

- selection: `pipeline/validation/experiments/passage_research/frozen/sep07_evening_observational_blind_v1.json`;
- selection file SHA256: `a1cd786a7244131a847e63ca4f326a799731cd9af923fca6300121c4b56f4877`;
- embedded selection SHA256: `a19ed3d9129a2660c4c4384d5ec1f5bac2e3bbc822d24f8c2950446839beecf0`;
- frozen zero-crossing truth: `pipeline/validation/experiments/passage_research/frozen/sep07_evening_observational_independent_negative_truth_v1.json`, SHA256 `7d152ea97ef1ae3c0cdd3dd37f52f2bd85a78c0c113ef5305a550e65a06d21a1`;
- post-truth live V30 audit: `pipeline/validation/experiments/passage_research/frozen/sep07_evening_observational_live_v30_audit_v1.json`, SHA256 `fb3649fc7098f4557f0332566b64aec7eafeb09ff31158b75e9bf9135e382191`.

The truth-safe corpus contains 9 sessions and 9,017 paired 15 FPS samples. All 27 selected A/B/timing files matched their frozen byte lengths and SHA256 values. Candidate-independent 0.25 s motion screening produced 2,246 review records; all 165 low-threshold inside-camera motion episodes and both outside-camera episodes were human-reviewed with synchronized context. No person was visible, so physical crossing truth is empty.

Post-truth inspection then exposed a useful fail-closed stress case. Low-light noise on the inside camera produced 790 saved tracker observations across 18 raw track IDs while the outside camera produced zero track observations. Those false tracks generated 74 in-window passage hypotheses, 42 exit and 32 entry, and **all 74 expired** for lack of compatible opposite-camera evidence. The actual live output contained **0 confirmed events and therefore 0 false confirmed events** in this zero-crossing window.

Treat this as independent installed-camera negative evidence, not acceptance. The observational capture was not started by the controlled V8 helper, so deployment hashes were not manifest-bound at capture time. It also contains about 4.899 s of saved timing gaps, dominated by a 3.853 s startup gap, despite zero recorder writer drops. Do not tune V30 from this pass: the passage confirmation safety gate behaved correctly under the false-track pressure, and changing it would spend independent evidence without a demonstrated passage failure.

### Sep-8 morning candidate-blind observational positives

The Sep-8 morning archive was frozen before any production passage output was opened at `pipeline/validation/experiments/passage_research/frozen/sep08_morning_blind_v1.json`, SHA256 `688234cd53fa65e469ce2267b2d2c66b99423bfee664ef9a9ae1b7d9dcc34efc`. Media-only review then froze six complete natural crossings, 2 entry and 4 exit, at `pipeline/validation/experiments/passage_research/frozen/sep08_morning_observational_positive_slice_truth_v1.json`, SHA256 `54f959419ad8167beb2d39205b10a5edaae5863ca8965b2572a5b1a9ca36e478`. Each short truth window was exhaustively reviewed at 4 Hz across both cameras and contains exactly one physical crossing.

Post-truth inspection of the actual saved live V30 output matched all 6 / 6 crossings, with 2 / 2 entries and 4 / 4 exits, zero duplicate confirmed events inside the frozen windows, zero wrong directions, and zero wrong-person links. Wrong-person review used the exact live source and arrival endpoint times for each event and visually checked them against the already frozen actor; the crowded H110 exit correctly followed the tan-shirt actor rather than either person already outside. All six cases came from engine run `f895d44b2576497d8d846740be29020e`, and their six recorder manifests report zero writer drops. The bound post-truth audit is `pipeline/validation/experiments/passage_research/frozen/sep08_morning_observational_live_v30_audit_v1.json`, SHA256 `1bf8653679b4a15f93c502a2cb4a50a52aba34ba1210e3ac4c05aef256baaf95`.

Treat this as independent positive observational development evidence only. The six cases were deliberately discovered for complete visible crossings, so 6 / 6 is not a population recall estimate. The rest of the Sep-8 parent archive does not have exhaustive negative truth, so this slice cannot estimate site-wide precision or a false-event Wilson bound. It was also not captured by the controlled V9 helper and therefore lacks V9 capture-time deployment-hash binding. Formal certification still requires the frozen V9 physical controlled run and all of its statistical and exact-linkage gates.

A secondary saved-track check then replayed those same six exhaustive windows through `controlled_v30_replay.py`, the V30 adapter also used by formal controlled acceptance. It used production config SHA256 `88720f33af94aa2c78e747da1a656346dfb48ed439cf25f1cf2ebe1ada45ae27`, replay-plan SHA256 `5c17cede57399ac22516fe09deb33a74dbc773caf593a93ef0db5e8029d27236`, and PersonViT SHA256 `2349528f4c97d519a80f99ff4d8950993de7f2e37801d4c3bc8a445448b37d23`. The replay emitted exactly 6 confirmed events, matched all 6 frozen crossings, produced no extra or wrong-direction events, and kept every clock-mapping span below the frozen 250 ms limit. The bound consistency artifact is `pipeline/validation/experiments/passage_research/frozen/sep08_morning_observational_v30_replay_consistency_v1.json`, SHA256 `d24dba750406c2c8eb533c3f897dccaca2eb3842c7ece66ea22ff00df1e54abf`; the underlying replay result SHA256 is `72f2781ccb4d48510817006e6fc362bdd6c8e630e0d899ac81f3c511a81cc2c1`.

Replay/live endpoint agreement is close enough to show the secondary path is firing on the same transition evidence rather than merely obtaining the same final count. Across all six cases, replay arrival monotonic timestamps differ from live by at most 0.000433 ms; source timestamps differ by at most 68.8 ms, approximately one saved 15 FPS frame. Wall-clock endpoint differences are at most 109.5 ms because each replay window independently estimates its wall/monotonic offset. This is consistency evidence only, not a new actor-linkage claim or a statistical acceptance result.

The generic `pipeline/validation/run_production_replay.py` passage path was not used for this evidence. Its passage adapter still constructs the pre-V30 `HandoffTransitionDetector` / `PassageReconciler` stack and currently fails against the production config on retired passage-policy fields. Substituting constants would make it execute under the wrong passage semantics, so V30 passage validation must use the dedicated controlled V30 replay adapter until that legacy path is intentionally migrated.

### Jetson qualification

The deployed Jetson passed a 120 s quiet-doorway soak with V30 and the updated recorder active:

- pair rate median about 29.97 FPS against a 30 FPS target;
- no service PID or restart changes;
- no camera reader restart/reconnect and no ring exhaustion;
- engine RSS growth after stabilization about 55.8 MiB, below the 256 MiB soak gate;
- minimum available memory about 2.06 GiB;
- max temperature 58.6 C;
- max board power 10.18 W;
- recorder healthy at 2 FPS background with zero writer drops;
- no runtime failure logs.

Hot standalone PersonViT TensorRT timings after warm-up were about 5.0 ms B1, 5.5 ms B2, 14.0 ms B4, and 17.7 ms B8. This quiet soak does not replace the remaining representative sustained person-load qualification.

After deploying the V8 recorder correction, the normal Jetson deploy passed with both cameras at 30.0 FPS, recorder background at 2 FPS, 9.67 W sampled board input, and 54.8 C. A separate non-acceptance 15 FPS recorder smoke run then held 15 FPS for 50 seconds and wrote 767 paired samples with zero writer drops or recorder health faults. Seven persistent telemetry samples across that interval showed minimum processed camera rate 30.0 FPS, maximum camera-ring exhaustion 0, maximum sampled board input 10.38 W, and maximum temperature 57.4 C. The temporary override restored automatically to healthy 2 FPS background recording. This validates the corrected recorder under quiet full-rate capture; representative person-load qualification still remains after passage acceptance.

Repository verification on Sep 8, 2026: Python static analysis passed and the full configured Python suite completed with **847 passed, 1 skipped**.

## V9 installed-camera acceptance

V6 was retired before capture because it was statistically underpowered. V7 was then superseded before acceptance capture after the Sep-7 morning evidence showed its frozen recorder could suspend exactly when person-heavy inference slowed, leaving unsaved crossing intervals. V8 froze the corrected recorder, then became stale before controlled capture when later qualified shared-runtime changes altered whether a usable person observation reaches passage. V9 supersedes V8 only for deployment provenance. With zero false events, a two-sided 95% Wilson upper bound does not fall to 5% until 73 emitted events. V9 plans 100 true crossings so an 80% recall run should emit about 80 true events and clear that minimum with margin.

V9 contains 60 physical repetitions across 9 bouts. **This does not require 60 people.** The protocol uses at most two actors, and the same one or two people can perform all repetitions:

- 20 easy solo cycles producing 40 planned truths.
- 10 close-follower cycles producing 40 planned crowded truths.
- 10 simultaneous opposite-direction swaps producing 20 planned crowded truths.
- 20 crowded noncrossing repetitions across five negative patterns.

Use the tracked operator sheet next to the frozen plan for the exact repetition checklist. It is an operational aid only and must not be given to the blind reviewer before truth freeze.

### Capture

Before participants are ready, this read-only check is safe:

```powershell
pipeline/validation/experiments/passage_research/controlled_capture_recorder.ps1 preflight
```

When every participant is physically ready:

```powershell
pipeline/validation/experiments/passage_research/controlled_capture_recorder.ps1 start
```

Perform all 60 repetitions in the tracked V9 operator run sheet. Capture every repetition regardless of observed outcome. Do not inspect passage output during the run.

After the final repetition:

```powershell
pipeline/validation/experiments/passage_research/controlled_capture_recorder.ps1 stop
```

Do not start early and do not stop before all repetitions are complete. `start` binds the exact acceptance-plan ID/SHA and deployed dependency hashes into recorder state. `stop` writes those bindings into the final capture manifest. Writer drops or timing coverage gaps invalidate the capture.

### Blind truth boundary

After `stop`, use `controlled_blind_review.py` to prepare the review material. It verifies the manifest-bound hashes and copies only:

- `camera_a.mp4`
- `camera_b.mp4`
- `timing.jsonl`

The reviewer must watch the full paired footage, record actual completed repetitions from the video, label unintended crossings too, and freeze truth before any `samples.jsonl` or passage output is opened. The operator sheet is not truth evidence.

No threshold or rule may be tuned from this capture before scoring. If V9 fails and the system is changed, that capture becomes development evidence and cannot later be reused as certification.

### Scoring and pass criteria

The primary score is the actual 30 FPS production V30 output saved in the hash-bound `samples.jsonl`. The scorer checks event-history continuity, run-scoped event IDs, engine/candidate/mode stability, and scores every confirmed live event in the capture.

The required gates are:

- recall >= 80%;
- precision >= 98%;
- wrong-person events = 0;
- wrong-direction events = 0;
- at least 100 reviewed truth crossings;
- at least 73 emitted events;
- false-event Wilson upper 95% <= 5%;
- all required easy, crowded, and opposite-direction truth slices present;
- exact scripted repetition counts completed from footage review.

`controlled_v30_replay.py` provides the secondary >=15 FPS saved-track consistency check. It reuses the production `V30PassageRuntime` and mirrors the 100 ms PersonViT scheduler, but it cannot recreate unsaved 30 FPS tracker observations and is not the primary acceptance score.

After a real V9 acceptance pass, inspect capture-time telemetry and run the remaining representative sustained person-load throughput, latency, memory, power, thermal, and recording qualification on Jetson.

## Passage decisions we do not want to repeat

| Idea | Result | Revisit only if |
| --- | --- | --- |
| Static 2D pose anthropometric re-ID | Rejected as primary identity: the stricter held-out cross-camera body-measurement test was only about 3% rank-1. As an anonymous short-gap re-link cue, however, two coarse view buckets plus measurement-stability weighting and current landmark confidence reduced iLIDS same-track median geometry error from 0.1815 to 0.1084 (~40%) and p90 from 0.3790 to 0.2679. Full notes and preserved reports live in `pipeline/validation/experiments/pose_geometry_relinking/`. | Revisit only as a fused tracker-continuity cue on labelled real dropout/occlusion/handoff events; do not let pose geometry alone assert persistent identity. |
| Temporal bbox/pose cross-camera handoff association | Rejected for production. Synthetic validation could not produce a low-wrong-link operating point that transferred, and the available real recordings were not crowded enough to qualify the idea. | Revisit only with labelled real crowded dual-camera doorway footage containing multiple plausible candidates, or a genuinely new independently validated signal. |
| Learned single-track passage classifier | Removed. The tested temporal/classifier veto families either transferred below the required precision safety point or collapsed recall. Production now uses frozen V30: sparse PersonViT is an appearance/continuity signal inside a causal cross-camera handoff system, not a per-track crossing classifier. | A separately frozen formulation with genuinely new information beats V30 on independent real crossings at the same zero-wrong-person/direction safety bar. |
| Fixed real-camera handoff zones on randomized synthetic cameras | Invalid benchmark. `HandoffZone` and `doorway_position_from_image` are site-calibrated image-plane geometry; applying root `config.json` zones to `pov_holdout` cameras produced a meaningless 1/44 actor-aware smoke result. A synthetic production-passage benchmark must derive validation-only handoff zones and doorway lines from the simulated doorway plus each sampled camera projection, without using event labels, before scoring the unchanged production state machine. | The synthetic camera regime is fixed to the real installed pair, or geometry-derived per-camera calibration is part of the harness. |
| 2 FPS background footage for controlled passage acceptance | Rejected as the sole capture cadence for timing-sensitive acceptance. Sep-6 stress showed severe crossing loss when prior passage candidates were uniformly thinned to 2 FPS. Normal recording now adds a candidate-independent doorway-near trigger on both camera sides, but the frozen controlled acceptance still forces >=15 FPS from before the first frozen block through after the final frozen block so recall cannot depend on trigger timing. The helper freezes every overlapping recorder segment and media/metadata hashes; blind truth binds that manifest and the evaluator replays the complete capture universe. | A future detector is independently shown to retain the required recall on an unbiased normal-policy capture without relying on full-rate controlled recording. |
| Durable known roster as physical room-power occupancy | Rejected. A durable identity remains useful for attendance and can bridge temporary identity loss while somebody is currently visible, but it cannot prove that somebody is still physically present. Room automation now declares emptiness from current inside tracks, so a missed/unverified exit cannot leave lights or AC on forever. Camera outage still pauses automation instead of guessing empty. | A separately qualified occupancy sensor replaces the current inside-camera presence signal. |
## Maintenance rules

- Root `config.json` is the only production policy. Do not add a second passage config or mode selector.
- Change `v30_profile.py` only by promoting a separately frozen and reviewed candidate. Do not tune live production constants in place.
- Preserve causal timing and full camera-cadence observation semantics.
- Keep truth independent of model inputs and candidate outputs.
- Score one-to-one by physical actor, occurrence, and direction. Wrong person, wrong direction, duplicates, and invented crossings are false events.
- Prefer abstention over wrong association.
- Keep raw evidence, frozen plans/candidates/truth, capture manifests, and reproducible validation code. Delete disposable probes instead of growing another research diary.
