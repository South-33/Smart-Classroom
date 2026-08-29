# Engineering notes

Keep only facts here that are expensive to rediscover and easy to undo by mistake. Code structure, command lists, and file descriptions do not belong here.

Camera facts live in [`cameras.md`](cameras.md). Jetson operation and hardware limits live in [`../jetson/jetson.md`](../jetson/jetson.md).

## Production rules

### One inference owner

The production engine owns both cameras and all live models. Terminal UI, desktop UI, recorder, remote access, and telemetry use IPC. Running a second camera or model owner on the Orin has caused allocator and contention failures even when each process fits by itself.

Replay and serious validation reuse the production code under `pipeline/src/smartcampus/`. A reference implementation can screen an idea, but it does not prove production behavior.

### Fresh camera pairs, no backlog

While both cameras are healthy, production work is a fresh A+B pair. The scheduler keeps only the newest unconsumed frame from each camera. Single-camera work is allowed only after the peer reader is explicitly down.

Do not add FIFO buffering or wait across camera ticks to fill larger model batches. Keep BLAS and OMP at one thread in the engine. Small tracker matrix operations lose throughput when native libraries oversubscribe the Orin CPU.

### Track broadly, gate pose later

The live human path is:

```text
YOLO26n Detect -> SFSORT -> doorway-local YOLO26n-pose grid -> face opportunity -> deferred AdaFace
```

The inside pose gate belongs after tracking. Filtering people before the tracker reduced the rear-person overlap result on session4 from 11 of 13 exact two-person frames to 5 of 13 in the original FastTracker experiment. The earlier broad overlap-neighbor expansion reached 6 of 13 and still was not good enough; keep any rear-person expansion narrow and non-transitive.

The inside direct pose gate requires the tracked box to reach the bottom ~1% of the image (`bbox.bottom / frame_height >= 0.99`). A rear person is also eligible only when its box directly intersects the top 25% of one of those bottom-edge boxes. Side/top clipping alone is not enough, and expansion is never transitive, so a chain of boxes cannot pull the room into pose processing.

Detector side `640` is intentional. `608` lost the rear overlap track.

### Tracking is YOLO-only and fail-closed

SFSORT receives only base YOLO26n class-0 person boxes, their detector confidence, and its own prior track state. Pose keypoints, face recognition, identity labels, PAD, camera exposure state, and preview settings never enter association. Camera exposure can affect tracking only indirectly by changing the pixels YOLO sees. The tracker advances only on frames that actually went through YOLO; a slower detector does not create synthetic empty tracker updates.

Production uses two detector tiers for people. `track_high_thresh=0.30` and `new_track_thresh=0.30` govern normal association/new IDs. `track_low_thresh=0.05` is recovery evidence for an existing ID only: a `0.05-0.30` person box may rescue a track but may not start one. The root `person_confidence=0.18` still governs ordinary/auxiliary evidence; the detector adapter lowers only the person rows handed to SFSORT. If YOLO emits no person box, SmartCampus does not synthesize or coast a visible box through the gap. That is intentionally conservative against ghost occupancy.

New IDs are created only after existing tracks have completed both association passes. A would-be new box is suppressed when it overlaps an active person by IoU >= 0.50 or when at least 95% of the smaller box is contained inside the other box. This prevents YOLO full-body/partial-body duplicates from becoming competing IDs. Do not replace this with broad NMS or looser matching: during real person-person overlap, the system should prefer temporary uncertainty/new identity over carrying a known identity onto the wrong body.

### The pose grid runs on original camera pixels

Pose crops come from the 1920x1080 decoded frame, not the detector resize. The detector/tracker owns person existence and track identity; YOLO-pose only supplies landmarks for those known tracks.

Eligible boxes from both cameras are packed immediately into one fixed 640x640 grid image, with 5% context, 6 px gutters, aspect-preserving resize, and deterministic grids up to 16 people. The Jetson uses a static B1 TensorRT `yolo26n-pose.engine`. Do not delay a camera pair to fill the grid; if a pathological tick exceeds 16 pose jobs, process the next bounded grid immediately rather than queueing camera work.

YOLO-pose runs at detector confidence `0.01` because the upstream YOLO26n/SFSORT result already establishes that each tile is a person. Pose-model boxes are used only to choose the best result inside a tile and never replace the tracked person box. The downstream landmark confidence floor remains `0.45` for face geometry.

### Recognition waits for observation slack

The pose grid first produces a cheap face opportunity. Each track keeps its best pending opportunity. AdaFace drains at most one ready B2 batch when no fresher A+B pair is waiting.

AdaFace B2 is the live sweet spot. B3 and B4 improve per-face throughput but take too much hard-scene slack. B1 remains the fallback for one face.

Passive presentation-attack detection (PAD) is inserted between the pose face opportunity and AdaFace, but it does not become another camera-tick model. The qualified candidate is MiniFASNetV2 with its original 2.7x source-space crop at 80x80. Jetson compute qualification has passed at both the 918 MHz production clock and the accepted 816 MHz fallback. Production now runs PAD in `enforce` mode. A single strong spoof sample is only suspicious; identity is blocked only after two independent attack scores reach `0.995` at least 150 ms apart. Ambiguous or unavailable PAD evidence fails open to the existing identity quality gate rather than becoming a false rejection.

When PAD is enabled for validation, the ancillary priority is camera -> PAD -> AdaFace -> enrollment. Service at most one ancillary model call per scheduler opportunity, then re-enter the camera scheduler. Never chain PAD and AdaFace merely because no pair was ready before PAD started, never wait to fill a PAD batch, and never run PAD concurrently with the detector/pose CUDA work on another stream. The qualified PAD cap is B6: whatever is ready (B1-B6) runs immediately, so the cap adds no wait-to-fill behavior.

PAD uses the raw expanded camera crop, not the 112x112 aligned AdaFace image. Once a track reaches a decisive PAD state, stop preparing new PAD crops for it. A strong bona-fide sample can mark the track live immediately; one strong spoof sample is only suspicious and a second independent high-score sample is required before `spoof`. Ambiguous or unavailable evidence is never called spoof. The pre-enforcement live shadow history contained 208 MiniFAS checks with zero suspicious/spoof outcomes; the highest observed attack score was 0.994 against the 0.995 hard threshold. This supports false-reject safety on the observed live camera traffic, but it is not a claim that every phone replay attack is detected; exact-camera attack coverage should continue to be expanded.

The detector's already-produced TensorRT rows may retain `cell phone`, `laptop`, and `tv` boxes as bounded auxiliary evidence before person-only filtering. Device overlap can prioritize which PAD candidate runs first, but it is not itself a rejection rule.

PAD telemetry must keep preparation and model cost separate. `anti_spoof_prepare_ms` is per-camera crop preparation on the observation path; `anti_spoof_ms` is deferred model execution. Desktop Health owns the operator view: current live/check/fake counts, latest per-camera scores, thresholds, runtime, and aggregate timing. Trace keeps the longer per-stage timing view, while replay pair logs expose bounded score/timing evidence for validation. Persistent health history may contain only aggregate PAD health, never identity, frame pixels, or track-level history.

Preview skeleton rendering is an operator diagnostic, not part of inference. Production preview defaults are boxes on, names on, pose skeleton off. Enabling/disabling the Pose checkbox must never change pose inference or the recognition path.

SCRFD is for guided enrollment and reference evaluation. A resident live pose-to-SCRFD fallback increased tail latency without improving accepted target identity in the checked identity recording.

The live pose face geometry floor is 20 px eye separation with the current confidence, span, and nose-offset checks. Raising it to 24 or 28 px lost useful identity frames without saving meaningful compute.

### Enrollment is allowed to finish later

Hosted enrollment captures seven guided poses in the browser. The browser writes a high-quality source JPEG and a max-720px processing JPEG from the same capture canvas. The source is the provenance and rebuild copy. The smaller derivative is the normal Jetson input.

Browser guidance is latest-only: preload the guide, warm MediaPipe before enabling capture, keep preview video at the camera's negotiated rate, and target at most 30 distinct camera frames per second for MediaPipe to avoid phone heat and throttling. Sweep capture adds no pose-hold timer or inference queue, but a retained frame must meet the same `stability <= 0.05` bound used for Jetson browser-pose trust. The saved source must be the same frozen canvas the tracker evaluated; never apply an analysis result to a later live video frame.

Media preload events are hints, not enrollment gates. Name submission remains immediate; only starting capture waits for a composited camera frame and a warmed tracker. Camera permission and model download have bounded, visible failure paths, and late camera streams are stopped.

The browser down-pose target is intentionally a mild -20 to -14 degrees; the Jetson SCRFD plausibility band remains -34 to -10 degrees because the same frame can shift several degrees across MediaPipe and SCRFD runtimes.

Convex and R2 verify source media before the local identity store changes. If the processing derivative is missing, corrupt, unsupported, or fails enrollment quality, the Jetson retries once from the verified source image.

Enrollment SCRFD and AdaFace both use B2+B2+B2+B1 for seven frames. Live camera work always wins GPU scheduling. A harder doorway scene should delay enrollment rather than create camera backlog.

Suspending an identity is not deletion. `enabled=false` removes it from future matching and bumps the store revision, while keeping embeddings, provenance, and the profile image. Re-enrollment preserves that administrative state.

### Passage logic stays model-free

Production passage detection uses `HandoffTransitionDetector` and `PassageReconciler`. It reasons from track trajectories, camera role, handoff geometry, disappear and emerge timing, and cross-camera matching.

Current camera presence corrects stale roster identity: an accepted inside sighting ensures that exact name is present, while an accepted outside sighting removes only that exact name. A confirmed exit also removes its exact identity when known. Tracker loss and time off-screen never mean exit.

The durable passage roster is intentionally identity-weighted. An accepted enrolled identity may remain inside after its track disappears until an exact named exit or accepted outside sighting clears it. Anonymous crossing evidence may remain internally for late identity linkage, but it never creates durable occupancy by itself. Current anonymous room presence therefore comes only from active inside-camera tracks. Terminal, desktop diagnostics, and room automation use `durable known names + currently visible anonymous inside tracks`, without double-counting live tracks that already belong to a durable known name. Stale/missing engine or inside-camera status pauses automation.

Attendance is known-person only. Anonymous passage events are not journaled, and legacy anonymous rows are removed when the attendance store opens. Accepted `seen_inside` observations provide presence evidence between doorway events. If a known person is later accepted on the outside camera without a confirmed exit, record the outside sighting but do not invent a checkout time. Attendance exposes two different duration meanings instead of forcing one number to do both jobs. `At least in room` is the conservative total from clean matched entry/exit visits. `Likely in room` is a separate medium-confidence estimate that carries accepted inside/outside sightings and doorway state forward, but never bridges more than 30 minutes without fresh evidence. The estimate can be higher than the strict minimum, but it is never presented as confirmed time. A repeated confirmed entry while a visit is already open still makes the strict visit uncertain instead of manufacturing one exact long visit; the likely estimate may treat repeated same-side evidence as reinforcement. For historical days that predate the attendance journal, Attendance recovers confirmed named passages plus sparse accepted inside/outside identity sightings from saved recording metadata. Those recovered sightings are estimate-only and do not become strict visits or current occupancy. Review-summary v3 stores compact first/last accepted identity presence per camera, so new and backfilled recordings can answer this without reopening frame metadata; older summaries fall back to scanning JSONL only for recordings already known to contain an accepted identity. Historical recovery never decodes video or reruns inference. A person/day observation may deep-link into Recordings at the same timestamp with the person filter applied; do not create a second video viewer inside Attendance.

Room power policy has three meanings: `open` accepts durable known occupancy or a currently visible anonymous inside track; `recognized_only` requires at least one recognized occupant; `hosted_guests` latches an authorized occupied session when a recognized person is present and keeps its currently observed guests permitted until the room fully empties. Here recognized means an enabled enrolled identity; a future room-specific allowlist must replace that predicate for both power and lock access. Every mode saves the room setup before automatic shutdown and restores it when access becomes active. Expired passage events never change the ledger.

Identity may resolve after a track leaves the frame. Passage identity attaches to the saved `(slot_id, track_id, timestamp)` endpoint. Do not replace that with nearest-person or nearest-time relabeling.

### Preview, recording, and telemetry stay off the hot path

The engine publishes one annotated display preview and one clean 960x540 recording source. Clients do not redraw or reopen cameras.

Desktop recording review does not change the recorder codec or open another camera path. Physical recorder files are implementation segments, not user-facing clips: the recorder rotates files because `VideoWriter` FPS is fixed per file, shorter files are safer after crashes, and retention can delete old media granularly. The desktop stitches those segments into one logical day timeline, shows event groups as jump points, and scrubs across low-FPS background and high-FPS activity without exposing ordinary file boundaries. A real gap in saved coverage must remain a gap: playback may continue at the next segment, but the UI must say how much time was not recorded instead of silently jumping. When the recorder health gate suspends recording, annotate the closed manifest once with the root suspension reason so future playback can explain the gap after logs rotate. Do not weaken the health gate to make recordings look continuous.

The remote bridge keeps at most two saved-video decoders, one per recorded camera, and a synchronized review tick decodes A then B serially rather than in parallel. The desktop pauses live preview requests while Recordings is open. Saved Boxes/Pose/Names switches operate on stored sample metadata only and must not send overlay commands to the live engine. Rapid moment clicks are latest-first: coalesce the UI click burst before seeking and supersede stale desktop frame-pair work before it unnecessarily fetches the second camera. Keep the active A/B decode serialized and never replace this with an unbounded queue or parallel review decode. Keep review work bounded and lower priority than the engine rather than making saved media easier to play by increasing recorder cost.

Automatic recording keeps exact per-sample detector/tracker/pose/passage metadata in `samples.jsonl` and writes a compact `review_summary` index into the manifest for filtering. The summary records useful search facts such as known labels, compact first/last accepted identity presence per camera, approximate unique tracks, peak people per camera, first/last activity, and linked passage facts without duplicating the full per-frame payload. `passage.last_event` can remain present after the crossing that created it, so a review-summary copy is not automatically another passage for a later recording group. The catalog presents an entry/exit/unconfirmed passage only when the recorder explicitly linked that event ID to the group, with a passage-trigger reason used only as a compatibility fallback for older/interrupted manifests. Recording overlays display the accepted saved `decision_label` when present and otherwise identify the saved track as unknown; they never rerun recognition. Existing recordings can be backfilled offline at low priority.

The storage retention class `context` means pre-event footage: the preceding low-rate background segment that was preserved when an event began. It is an internal storage/retention detail, not a separate recording the operator has to browse. A person can legitimately appear there because it is simply earlier footage on the same logical timeline. Ordinary outside walk-bys must not start high-FPS event recording just because the outside pose model saw a person; only inside doorway-relevant pose, passage pending state, or a newly emitted passage event extends event mode.

Recording metadata is written with the exact source frame. Do not reconstruct it from `status.json`; status runs much slower than event recording.

Timing accounting has two useful boundaries:

- `batch_cycle_ms` is scheduler wait plus dispatched engine work.
- `batch_total_ms` is dispatched work through frame-lease release.

The named hot-path parts must add back to the reported wall time, with an explicit residual left visible. The same rule applies inside model timing. Do not hide residual work or add background timings into the hot-path total.

## Recorded datasets

Media under `output/dataset_recordings/` is ignored and may not exist on every machine.

| Recording | Good evidence for | Do not use it for |
| --- | --- | --- |
| `doorway_session4_20260730_180318` | overlap, tracker behavior, doorway pose gating, passage errors, hard-scene timing | primary identity quality |
| `doorway_session2_20260730_174838` | sustained identity, face alignment, pose-face thresholds, longer timing runs | passage recall without separate event labels |
| `doorway_session3_20260730_175931` | quiet throughput/resource baseline and single-person duplicate/ghost-track checks | overlap safety, identity quality, pose quality, or passage recall |

Session4 has four human-labelled crossings and a legacy A/B timing mismatch. Use `pipeline/validation/ground_truth/doorway_session4.json` instead of assuming equal frame number or media time.

For a new live tracker failure, preserve the actual camera video and cache the exact production TensorRT YOLO person rows frame-by-frame before changing tracker logic. A screen recording is useful for locating the visible transition but cannot prove whether YOLO emitted zero, one, or multiple candidates. Replay competing tracker changes on identical detector rows so detector variance cannot decide the result.

Call a metric recall, false-positive rate, or ID-switch rate only when the required ground truth exists. Observation counts are not recall.

Person-height reporting uses original-frame buckets `>400`, `250-400`, `150-250`, `100-150`, `75-100`, `50-75`, `30-50`, and `<30 px`.

## Measurements that still explain current choices

- Before SFSORT promotion, the locked FastTracker produced 11 of 13 exact two-person overlap frames on cached session4 detections; this remains historical evidence for keeping doorway filtering after tracking, not the current tracker contract.
- Earlier FastTracker/ByteTrack dropout controls could coast roughly 0.5-1.0 seconds and usually failed around 2 seconds. Production SFSORT deliberately does not emit synthetic active boxes when current YOLO evidence is absent; do not reintroduce coasting merely to hide detector holes.
- On the labelled crowded eight-person pose subset, the 640 grid reached about 98.3% visible-face PCK@5% versus about 95.6% for the RTMPose-T reference. On session2 identity replay it produced 121 accepted target frames versus 122 for RTMPose-T, with first acceptance one frame later.
- On the final static-TensorRT integrated mixed high-crowd replay, the 640 grid kept cycle p95 at about 28.1 ms where RTMPose-T had reached about 49.1 ms. The intentionally extreme two-camera crowd measured about 39.6 ms p95; pose itself was only about 12.4 ms p95 there, so that hard-limit miss is now mostly detector/tracker work rather than pose scaling.
- AdaFace device p50 was about 8.95, 10.36, 16.09, and 17.45 ms for B1 through B4. That is why live recognition stops at B2.
- MiniFAS PAD is different: the final max-B6 TensorRT profile measured p95 about 1.49/1.32/1.46/1.55/1.80 ms for B1/B2/B3/B4/B6 at 918 MHz and 1.61/1.42/1.56/1.66/1.94 ms at the accepted 816 MHz fallback. In the six-face hard-limit PAD drain, B6 cleared the full backlog in one scheduler opportunity with cycle p95 about 25.35 ms at 918 and 25.87 ms at 816, versus B4 needing two opportunities. A max-B8 profile was not kept because it gave no benefit to the canonical six-face hard workload and worsened the common B1 tail.
- The prepared YOLO B2 path removed host stacking and conversion allocations. Canonical B2 measured about 7.83 ms p50 and 8.17 ms p95 with about 0.95 ms of prepared-input work.
- The clean 960x540 recording resize is the current quality and cost compromise. Integrated resize was about 1.1 ms p50 and 1.7 ms p95 per camera. 1280x720 cost several milliseconds per camera.
- The low-priority recorder sustained about 15 FPS event capture with zero checked drops while the engine held 30 paired FPS.
- Desktop recording review was first checked on the live Jetson with 80 on-demand JPEG frames over 10 seconds from one saved camera while both live cameras stayed about 29.9 FPS. The synchronized two-camera path was then checked with boxes/labels enabled at 8 review ticks/s for 10 seconds: 80 synchronized pairs, 160 JPEG frame requests, zero errors, about 28.7 ms average and 34.6 ms p95 for each A+B pair, while both live camera `current_2s` rates stayed at or above 30.0 FPS. Keep the synchronized review cap at 8 FPS and keep A/B decode serialized.
- The clean recording resize now runs on the existing latest-only recording publisher while that worker holds one extra reference to the already-pinned camera-ring frame. Recording resolution, `INTER_AREA` pixels, 30 FPS clean-source cadence, and the 15 FPS event cap are unchanged. On the same live empty scene, A+B recording work inside `dispatch -> release` fell from about 2.57/4.00 ms p50/p95 to 0.035/0.058 ms; total `dispatch -> release` fell from about 13.56/17.43 ms to 10.42/14.03 ms. The saved time became camera wait rather than a fake increase above the physical 30 FPS cadence. Hard session4 still passed at 69.533 pairs/s with 22.059 ms cycle p95, and a warm 120-second live soak held 60 combined FPS with zero camera-ring exhaustion, restart, reconnect, or new OC3 (`43 -> 43`).
- Expanded timing accounting passed a 60-second live soak without changing production throughput or memory behavior enough to fail the existing gates.
- Moving the diagnostic batch-input digest from the inference loop to the 2 Hz status publisher reduced immediate live quiet-scene `batch_manifest_ms` p50/p95 from about 0.277/0.332 ms to 0.153/0.230 ms while both cameras held 30 FPS. Treat this as recovered scheduler headroom, not a new crowd-capacity claim.
- The prepared end-to-end pose grid input (one uint8 upload plus GPU channel/range conversion, direct `[1, 300, 57]` decode) removed the Ultralytics predict plumbing around the static B1 pose engine. On-device parity against Ultralytics postprocess passed for 1-16 tiles. Isolated one-person grid forwards at fixed 816 MHz fell from about 12.2 to about 8.3 ms (postprocess 2.6 to 0.1 ms); after deploy, live dispatch-to-release p50 fell from about 33.5 to about 12 ms on an empty scene and hard session4 replay kept cycle p95 at about 21 ms at 918 MHz with zero new OC3.
- Pose-grid construction now keeps the same 640x640 geometry and `INTER_LINEAR` pixels while resizing independent tiles through four persistent CPU workers and writing directly into a persistent pinned host grid for the prepared TensorRT upload. Serial-versus-parallel grids passed byte-for-byte parity. At 918 MHz the final production implementation measured about 7.16 ms p50 for four people and 7.20 ms for eight, down from about 10.55 and 10.78 ms before parallel grid preparation. Final hard session4 replay passed at 69.657 pairs/s with 22.119 ms cycle p95, and the following 120-second live soak held 60 combined FPS median with no new OC3 (`43 -> 43`), restart, reconnect, or ring exhaustion.
- The former production lease combined a 1728 MHz CPU ceiling with fixed 918 MHz GPU even though the CPU comparison had held GPU at 816 and the 918 GPU point was qualified separately. Two preserved live OC3 transitions aligned with event-recorder startup and multi-person pose/recognition bursts. Capping CPU at 1497.6 MHz while retaining GPU 918 and EMC 3199 completed a 15-minute live trial with OC3 `33 -> 33`, no restart, 58.5 C peak, 12.261 W maximum sampled board input, 9.23 ms final detector-call p50, and 60 combined FPS final median. The generic soak did not fully pass because active recorder RSS grew 167 MiB while filling its bounded buffer and whole-run pair-rate median was 28.37/30 FPS; neither failure was an OC/clock regression, but a normal long soak remains the promotion evidence.
- Conservative SFSORT replaced FastTracker after full-system Jetson qualification. On labelled session4 it kept passage F1 0.8571 with zero false passages while raising pipeline throughput from about 61.9 to 64.6 pairs/s and cutting tracker p95 from about 1.71 to 0.70 ms. On the 4,491-pair session2 identity replay it raised throughput from 73.17 to 75.02 pairs/s; fragmentation increased IDs from 32 to 47 and PAD checks from 37 to 62, but that was only 25 extra PAD calls across the full run and cadence overruns moved from 38 to 47. The saved Aug 24 two-person overlap replay showed zero continuous SFSORT ID migrations from the saved Phanith body onto the other body across all 796 paired frames. After removing duplicate adapter lookups, the final 4/8/16/24/30-person tracker sweep measured SFSORT p95 at 1.25/1.29/1.47/1.67/2.33 ms versus FastTracker 2.38/3.15/4.69/6.15/7.29 ms; at the 30-person hard ceiling the real-model serial core p95 fell from 23.85 to 18.64 ms. The optimized default-config session4 rerun passed at 65.79 pairs/s, and the final warm 120-second live soak held 60 combined FPS median and 29.967/30 median pair rate with 0.066 MiB engine RSS growth, no restart, reconnect, ring exhaustion, runtime failure, or new OC3 (`43 -> 43`). Keep `match_th_first=0.67`, `match_th_second=0.30`, and the 0.30/0.05 detector tiers: looser SFSORT association recovered more observations but increased strong-overlap ID switches, which conflicts with the unknown-over-wrong-name policy.
- SFSORT continuity depends on actually feeding its second-stage detections. The upstream 4.2 `update()` path skips low-score association when a frame has intermediate detections but no detection above `high_th`; SmartCampus patches that narrow case by treating the existing track pool as unmatched so the normal IoU-only second stage can run. Low-score detections still cannot create a track because creation remains behind `new_track_th=0.30`. The detector adapter also feeds person rows down to the configured `track_low_thresh` while keeping the normal `person_confidence` threshold for auxiliary phone/laptop/TV evidence. Fresh YOLO26n session4 side-640 replays found 33 intermediate-only frames on camera A and 14 on camera B. On identical saved boxes the fix moved A from 652 to 673 active observations, 631 to 644 visible-track frames, and 24 to 19 unique IDs; B moved from 185 to 187 observations, 181 to 183 visible frames, and 10 to 6 IDs, with no new abrupt frame-to-frame jumps on either camera. Keep the 0.05 low tier: an isolated real person on A fell to 0.067 for one frame, while low detections still cannot start tracks. A confidence penalty in second-stage cost was not promoted because it changed only duplicate-box choice (two A frames at the useful weight, zero B frames), did not improve identity/continuity metrics, and stronger penalties began dropping valid weak matches. The deployed Jetson build passed all three canonical workload gates; the following 120-second live soak finished at 59 combined FPS with a 29.233 pair/s final-window median, no service/camera restart or reconnect, no ring exhaustion/runtime failure/new OC3, 5.695 MiB engine RSS growth after stabilization, 56.8 C peak, and 12.241 W peak sampled board input. Do not replace this with looser match thresholds or pose-driven track survival.

- The Aug 29 live failure was not primarily detector dropout: a continuously visible body changed from the known green track to a new unknown yellow track in one preview update while its box barely moved. Exact production TensorRT session4 reproduced the mechanism at frames 402-405: YOLO remained present but emitted three overlapping person candidates for one body, and upstream SFSORT created competing IDs. Deferring new-ID creation until after both recovery passes plus the duplicate/nested spawn guard changed the exact 390-419 cache from three IDs to one. The full saved session4 caches keep the same visible-frame counts (A 644, B 183) while reducing unique IDs from 19 to 11 and 6 to 4; the real two-person pass at A frames 208-219 still retains two distinct IDs on every frame. A deployed quiet-session3 replay then exposed and closed the remaining nested-box false positive: before the containment guard one real person briefly produced two tracks because the nested box had IoU 0.443 but 99.3% containment; after deployment the same production replay produced 183 camera-A observations under exactly one unique ID, max one active track per frame, and zero tracks on empty camera B. A manual live turn/spin retest no longer reproduced the original ID loss.

Absolute benchmark numbers age. Rerun the current validation command before making a new performance claim.

## Decisions we do not want to repeat

| Idea | Result | Revisit only if |
| --- | --- | --- |
| Carrying accepted identity through person overlap or a replacement tracker ID | Removed after a live two-person overlap let the tracker keep the correct face lock on the wrong body. When boxes overlap by at least 15% of the smaller box, both names are withheld and their evidence is cleared; separation requires three fresh accepted face hits. A new tracker ID always begins unknown. | Labelled multi-person overlap evidence proves a less conservative association rule preserves the same wrong-name safety. |
| Pre-tracker doorway filtering | Rejected. Session4 exact overlap fell from 11/13 to 5/13. | A method preserves association evidence. |
| Transitive doorway-neighbor expansion | Rejected. Box chains can pull the room into pose. | A bounded method proves it cannot spread through a crowd. |
| One-frame tracker and next-YOLO overlap | Not promoted. It adds another in-flight state boundary for a synthetic-only gain. | Sustained real crowd telemetry misses target. |
| Async or pinned detector staging | Not promoted. The current B2 prepared path is already about 7.12 ms p50. A fresh 918 MHz sweep measured persistent pinned-host staging only about 0.02 ms faster end-to-end than the qualified direct reusable CUDA-slot path, and double-buffered side-stream input overlap saved only about 0.02 ms on input+inference. | Detector preparation becomes material again, or a new runtime changes transfer/launch behavior enough to produce a whole-system gain. |
| Global OpenCV thread cap for camera prep | Not promoted. Two simultaneous detector resizes can oversubscribe the six CPU cores with OpenCV's current six-thread default, and isolated sweeps favored fewer threads, but the setting is process-global and also reaches pose/recording code. The camera prep already runs outside the main inference thread, so the modest off-path gain does not justify changing every OpenCV call without a full crowded-scene qualification. | OpenCV exposes a per-call pool, or capture prep becomes a measured scheduler/power gate. |
| Direct 1080p recording from the camera ring | Rejected on the current Orin Nano. With the production `mp4v` writer, real two-camera footage sustained about 41.2 paired FPS at 960x540 but only 9.9 at 1920x1080, below the 15 FPS event target; 1280x720 reached about 18.8 paired FPS but used about 1.5 CPU cores and left little whole-system headroom. Camera A's original 1080p MJPEG can be muxed with essentially no extra encode CPU, but it measured about 27 MB per 5 seconds at 30 FPS and camera B exposes only raw YUYV, so that path is neither symmetric nor storage-efficient. Keep 960x540. | A usable hardware encoder appears, both cameras provide a qualified compressed source, or recording requirements justify a new full-system quality/power/storage trade. |
| Five or more pose-grid resize workers | Not promoted. Five workers was only marginally faster in isolated pose, but on the six-core Jetson the repeated 816 MHz hard-limit comparison made concurrent background face prep/harvest about 5 to 6 ms slower than four workers; six workers also worsened scheduler tails. Four workers keeps the better whole-system balance. | The CPU topology changes, or face/pose scheduling changes enough that a new full-pipeline comparison wins without worse tails. |
| `detect_every=2` with pose skip | Not promoted. Faster, but reduced track and face observations and increased unique IDs. | A new use case accepts that quality trade. |
| AdaFace B3/B4 live drain | Not promoted. Calls are too long for hard-scene slack. | Upstream pose cost drops enough to create measured room. |
| MiniFAS PAD B8 cap | Not promoted. B6 already drains the canonical six-face hard backlog in one no-wait call; widening the engine to B8 increased B1 tail without reducing hard-workload scheduler opportunities. | A qualified workload regularly has more than six simultaneous PAD candidates and a wider profile preserves B1/B2 latency. |
| Manual CPU affinity | Not promoted. Forensic traces showed little harmful migration. | New traces show migration correlated with latency. |
| Parallel A/B tracker thread pool | Not promoted. Tails were noisy and median did not improve. | The tracker implementation changes materially. |
| YOLO temporal B4 | Not promoted. Small compute saving for more buffering and ordering state. | A larger measured gain justifies the extra state. |
| Detector side 608 | Rejected. Rear overlap person regressed. | Detector behavior changes and the overlap dataset passes. |
| 416 pose grid | Not promoted. It was cheaper per forward but needed another forward sooner; 640 with up to 16 known tracks gave the better integrated crowd tail. | A different pose model changes the size/capacity trade. |
| Static 2D pose anthropometric re-ID | Rejected as primary identity: the stricter held-out cross-camera body-measurement test was only about 3% rank-1. As an anonymous short-gap re-link cue, however, two coarse view buckets plus measurement-stability weighting and current landmark confidence reduced iLIDS same-track median geometry error from 0.1815 to 0.1084 (~40%) and p90 from 0.3790 to 0.2679. Full notes and preserved reports live in `pipeline/validation/experiments/pose_geometry_relinking/`. | Revisit only as a fused tracker-continuity cue on labelled real dropout/occlusion/handoff events; do not let pose geometry alone assert persistent identity. |
| YOLO-pose AdaFace crop retune | Not promoted. A 15-point crop-scale/vertical-offset sweep found only tiny aggregate gains and no cross-session winner; the strongest aggregate candidate hurt the session2 low-score tail versus the canonical ArcFace geometry. | Multi-identity held-out evidence shows a consistent score/margin gain. |
| Hardware `nvjpegdec` for the ELP | Rejected on current hardware. The physical stream did not negotiate reliably. | A new camera or Jetson image changes that boundary. |
| Auto-recovery from the post-OC3 816 MHz fallback | Not promoted. Hard-limit replay did not reproduce live OC3; preserved live trips instead align with recorder startup plus multi-person pose/recognition under the former combined-max CPU/GPU profile. The 1497.6 CPU + 918 GPU balance passed an initial clock-focused live trial without a new OC3, but one short run does not validate automatic retry. The 816 MHz fallback still meets the prepared-pose-grid gates. | A long live soak confirms the new balance and a controlled trial can exercise the real trigger, or 816 MHz misses a gate. |
| Faster status serialization (orjson, payload trimming, slower cadence) | Rejected. An A/B/A experiment throttling the 0.5 s status publisher to 10 s moved hot-path percentiles only within ambient drift, while individual status writes spiked to about 64 ms with no measurable engine effect. | Status publication starts costing a measurable gate, or consumers need more than the current 2 Hz. |
| Switching trackers to hide ID flicker | Not the production fix. Some holes are genuine YOLO absence, but the Aug 29 fully-visible failure was duplicate SFSORT new-track creation, fixed at the source by recovery-before-spawn and duplicate/nested spawn suppression. SFSORT keeps the crowd CPU advantage and the identity layer still fails closed on overlap/replacement IDs. | Labelled evidence shows another tracker improves continuity and overlap safety on identical YOLO rows without adding wrong-body identity carry. |
| OpenCV V4L2 MJPEG capture | Rejected. Physical A/B cadence was lower than GStreamer. | The camera stack changes. |
| RTMPose TensorRT EP FP16 | Rejected. Landmark error tails were unacceptable. | A new runtime or export proves same-crop parity. |
| RTMPose TensorRT EP FP32 | Not promoted. Correct, no useful speed gain. | Runtime performance changes. |
| Dynamic RTMPose batching | Rejected. Latency spikes were severe. | A new runtime removes the spikes. |
| RTMPose-S Body7 | Rejected. No identity gain and slightly worse cost behavior. | New downstream evidence changes the trade. |
| RTMO-S | Rejected. Compute was already outside budget. | Model or hardware cost changes substantially. |
| Pose-to-SCRFD calibration | Rejected. Proxy landmark fit improved while independent embedding agreement got worse. | Independent identity evidence improves too. |
| Live SCRFD fallback | Rejected. No accepted target-track gain and worse tail latency. | A new failure mode produces measured identity benefit. |
| RTMPose for guided enrollment | Rejected. SCRFD kept more useful close-up faces and already fits low-priority GPU gaps. | Enrollment evidence changes materially. |
| Larger SCRFD enrollment batches | Not promoted. B2 yields to live work much sooner for little total-session cost. | Live work gets much cheaper. |
| Single-centroid enrollment gallery | Not promoted. One-subject results were not enough to justify dropping pose diversity. | Multi-identity genuine and impostor data supports it. |
| Learned passage classifier | Removed. It failed the first real replay. | A new model beats the model-free detector on labelled real crossings. |
| Current inside tracks as the sole attendance/power state | Rejected for known people. A recognized person walking off-screen or losing a tracker ID is not an exit. Known identities use the durable passage roster; anonymous people count only while a current inside track exists, so detector hallucinations cannot leave stale anonymous occupancy behind. Camera outage still pauses automation. | A separately qualified occupancy sensor replaces passage reconciliation. |
| 24 or 28 px pose eye floor | Rejected. Useful identity frames were lost. | Face model behavior changes. |
| Dynamic 816/918 MHz GPU scaling | Not promoted. Governors did not recover the fixed-918 gain and app-driven changes were too slow. | Hardware control latency changes. |
| MAXN_SUPER 1020 MHz production GPU | Rejected. The hard-limit stress added OC3 events. | A new hardware qualification passes the same stress without OC3. |
| 1280x720 recording source | Not promoted. Resize cost was several milliseconds per camera. | A cheaper qualified resize path appears. |
| Nearest-neighbor 720p recording | Rejected. It made aliasing too visible for review video. | A better low-cost resampler is available. |
| Fragmented MP4 recording | Not promoted. CPU use exceeded the recorder quota. | Hardware encoding becomes available or CPU cost drops. |
| MJPEG or software H.264 recording | Rejected. CPU and storage costs were worse than `mp4v`. | A low-cost hardware encoder is qualified. |

Old scripts that only reproduce these decisions belong in the archive for the room that owns them. They are not normal starting points and do not need active tests unless they become useful again.
