# Engineering notes

This file owns the shared runtime architecture. Domain workflows live in their owning documents. Retain receipts for reusable benchmark measurements; Git history owns retired experiments and one-off checks.

## Sources of truth

Use one owner for each kind of decision:

| Concern | Source of truth |
| --- | --- |
| Selected models and application settings | `pipeline/production/config.json` |
| Supported interfaces and typed settings | `pipeline/production/config.py` |
| Jetson software boundary | `jetson/runtime-contract.json` |
| Jetson operation and recovery | `jetson/jetson.md` |
| Camera/exposure behavior | `pipeline/production/cameras/cameras.md` |
| Passage work | `pipeline/passage/passage.md` |

Read selected settings through the config loader. Model preparation, runtime and benchmarks use this loader. Compatible model names and tunable values do not need a second policy check.

`operator` and `kiosk` are retired UI product names. `pipeline/production/config.json` is the selected production policy. TensorRT engines are device build products. Paths in the config are relative to its folder.

## Production flow

```text
Inside camera  ---\
                  +-> prepared 384x640 camera tensor
Outside camera ---/             |
                                +-> YOLO26n detect -> TrackTrack
                                |
                                +-> YOLO26n-pose on the same GPU tensor
                                             |
                                             +-> face/PAD opportunities -> AdaFace
```

The engine owns cameras, live inference, tracking state, recognition state, and the live status snapshot. The recorder, dashboard service, terminal UI, and telemetry are clients. They must not open cameras or load a second copy of the live models.

Pose receives whole-camera tensors, never person-crop tiles or mosaics. Its boxes
only associate landmarks to existing detector/TrackTrack tracks; they never replace
those boxes or create IDs. Face/PAD crops are extracted afterward from landmarks.

### Dashboard boundary

The dashboard is one React/Vite browser-compatible app served from the existing
Jetson remote service. Starlette owns routing/static files and Uvicorn owns the
HTTP server. The Jetson does not run Node, Rust/Tauri, a second frontend
process, or cross-origin API plumbing.

Operator laptops may wrap that same URL in `ui/dashboard/desktop`, a deliberately thin
Tauri window. The shell owns no API calls, auth, camera transport, application
state, or frontend assets. It exists only so `smartcampus` behaves as a native
application instead of opening the user's browser.

Live camera previews stay encode-once on the Jetson. Each slot is JPEG-encoded
at the configured preview rate (15 FPS by default) and the same encoded frames can be streamed to multiple viewers.
Browsers parse the existing framed HTTP byte stream with Fetch/ReadableStream,
so adding a viewer increases network/socket work but does not add another model
owner or JPEG encoder. Status remains a cheap serial 1 Hz request and hidden
pages stop their page-specific polling.

The viewer reconnects when a stream delivers no complete frame for five seconds;
stalled GET requests expire after ten seconds so polling can resume. The last image
is marked as reconnecting rather than silently appearing live. Compare delivered
frame gaps with engine frame counters before attributing a freeze to inference.

All live overlay switches change the same shared Jetson preview, with immediate
local switch feedback and rollback if the request fails. They are not per-viewer
renderers; recorded-footage overlays are independent viewer choices.

The live Diagnostics overlay shows source frame, admitted YOLO candidate count,
active/lost numeric IDs and two recent ID transitions for twelve seconds.
Disappearance history retains the admitted YOLO count from that observed frame;
zero means no person candidate survived detector confidence filtering and NMS,
not necessarily zero model outputs. A positive count requires checking matching
and which person the candidates represent. These
are transitions observed in published previews, not proof of physical identity;
short transitions between previews can be missed. Cyan corners and `YOLO %` mark
detector candidates; one solid white box marks each TrackTrack track. Pose only draws
landmarks. Each track badge shows `ID n | Name`, or its identity state when Names
is disabled. Badge color indicates recognition state, not another box owner.
The badge separates YOLO confidence, the last face attempt's similarity/gap/source frame,
PAD result/score/source frame and face queue stage. Legacy association-detail fields
remain optional evidence and are blank when the active tracker does not expose them. Crop
rejections describe the current crop attempt, independently of queued earlier crops.
A poor later face attempt does not erase an already confirmed name on the same
tracker ID; its score is not confidence in that retained identity.
Absent association evidence means the tracker did not expose that legacy diagnostic;
it must not be interpreted as confidence. Disabling Diagnostics hides the candidate layer. It decorates previews only,
is off after engine restart, and can be enabled through `preview.overlay.set` or
the dashboard switch. The remote preview FPS override can be set to 30 for this
inspection; the normal default remains 15. Neither changes camera capture FPS.
Diagnostics rerun no models and write no separate frame log. State is bounded:
one queued preview per camera, two recent transition messages per camera, and
only the latest active/lost ID sets. Drawing caches expire retired IDs after 15
source frames; switching Diagnostics off clears its history. Close releases
cached images and history. Normal recording retention still governs sidecars.

LCD reads the physical X11 display in the remote service, on demand. One worker
captures and encodes each screen image for all viewers; it never runs inference
or rebuilds the terminal UI. Closing LCD stops capture after its short demand lease.
The [device check](../jetson/receipts/lcd-stream-20261005.json) records readability,
capture cost and simultaneous camera/LCD delivery.
The fullscreen terminal disables X11 blanking at startup; the appliance session
also disables desktop dimming and idle suspension. Screen capture is a reader,
not a mechanism for keeping the physical display awake.

## Active rule register

This is the index of production decisions, not another configuration. The linked
owner supplies the executable values; change this register and that owner's reason
when changing a policy. Experiments do not select live behavior.

| Rule | Why it exists | Owner / diagnostic evidence |
| --- | --- | --- |
| One engine owns cameras and GPU models; clients borrow published frames | Avoid duplicate work and competing camera/model state | `engine.py`, IPC contracts; health stages and run ID |
| Newest complete pairs, bounded queues, stale-camera cutoff | Keep inference current instead of processing a growing backlog | `scheduler.py`, engine config; frame age, camera state, capture counters |
| Inside darkness gate before resize/inference | Avoid processing sensor noise and recording unusable inside pixels | [Cameras](production/cameras/cameras.md#capture-behavior); frame `detector_signal` and availability reason |
| One prepared GPU tensor for detector and pose | Avoid a second upload/resize/normalization | Production contract and `backends.py`; model batch manifest |
| Detector finishes, then same-frame pose GPU work overlaps TrackTrack CPU association; both join before recognition/publication | Use independent CPU/GPU resources without adding a frame of latency or changing identity order | `topdown_pose.py`, `ultralytics_batched.py`; `batch_model_overlap_ms`, paired replay parity |
| Detector person-confidence admission and overlap suppression before tracking | Keep low-score recovery evidence while removing duplicate detector rows | `ultralytics_batched.py`, model config; saved detector rows and source hash |
| TrackTrack high/low-score association plus track-aware initialization | Preserve physical IDs through close walking/crossing while avoiding duplicate new IDs | `tracktrack.yaml`; active/lost IDs and fixed-input tracker benchmark |
| Relaxed lost-track rebind disabled; finite 45-frame lost-track buffer | Prefer a short missing observation over confidently rebinding a stale ID to the wrong body | `tracktrack.yaml`; crossing/dropout regression and real overlap review |
| Only currently matched tracks are published; lost IDs remain recoverable until timeout | Avoid drawing stale boxes as observed people while allowing ordinary short gaps to recover the same ID | TrackTrack active/lost state; disappearance/recovery frame and detector count |
| Pose matches landmarks onto existing tracks and briefly caches them | Provide crop geometry through short pose flicker without owning continuity | `topdown_pose.py`, `yolo_pose_frame.py`; pose confidence/missingness. Pose boxes are internal matching geometry, never new tracks or displayed boxes |
| Native eye spacing, pose confidence, frontal geometry and valid alignment admit a crop | A resized crop cannot create missing face detail or reliable profile alignment | `pose_face_crop.py`, recognition config; face rejection reason, native crop/eye measurements |
| Blur, luma, clipping and contrast are measurements, not face-ID vetoes | Let PAD/AdaFace assess geometrically valid crops | Crop quality metrics in frame evidence |
| Every selected face crop gets PAD before ID, including confirmed-name rechecks; strong spoof blocks only that crop | No cached live bypass or sticky spoof ban; inconclusive scores still permit matching, unavailable crops wait for a new opportunity | Anti-spoof contract; PAD checks, scores and source frame |
| Camera work has priority; PAD/AdaFace/enrollment use measured remaining GPU time | A good face can be brief, but recognition must not make capture stale | `engine.py`, `inference_batch.py`; pending queues, admitted batches, stage timings |
| Unknown tracks try new valid crops; known tracks use sparse face rechecks | Acquire identity promptly without repeatedly processing the same known face | Face config; face checks and source match frame |
| Score threshold, runner-up separation and repeated strong matches confirm identity | Avoid accepting a single weak/ambiguous face match | `recognition.py`, face config; candidate scores/margin and decision reason |
| Confirmed names follow the same TrackTrack ID, including its lost state | Looking away or weak face samples do not prove another body | Recognition state and recorded tracker lifecycle; retirement or contradictory strong face evidence can revoke localization |
| A face identity has one local owner; enrollment revision clears old evidence | Avoid simultaneous hard claims and stale enrollment decisions | `recognition.py`; localized-elsewhere / enrollment revision. This does not improve TrackTrack's association |
| Passage consumes anonymous observations in its own bounded worker | Avoid adding another vision model or blocking camera inference | [Passage](passage/passage.md#runtime-decision-rules); model hash, queue/lag/drop and settlement reasons |
| Presence comes from usable inside vision; attendance from accepted face observations | Unavailable vision is not an empty room; outside recognition is not classroom entry | `presence.py`, `attendance.py`, server history resolver; unavailable reason and event provenance |
| Paired bottom contact within two source seconds starts high-rate event acquisition | Capture likely doorway activity cheaply, without calling it a confirmed crossing | `doorway.py`, recorder; paired-contact timestamps, trigger reasons and post-roll |
| Background/event rates, file rotation, pre/post-roll and disk retention tiers | Bound recovery loss and protect useful evidence without duplicate storage quotas | [Recording and telemetry](#recording-and-telemetry); manifests and recorder health/retention status |
| Review filters metadata; unknown/gapped coverage remains reviewable; source frames bind labels | Skip obvious inactivity without inventing truth or losing boundary context | [Recording review](passage/passage.md#recording-review); filter reasons, review coverage and benchmark audit |
| Camera-specific metering, shutter/gain bounds and settling | Balance usable exposure, motion smear and stable feedback | [Exposure policy](production/cameras/cameras.md#exposure-policy); luma, decision, limits, applied/firmware controls |
| Preview box smoothing is presentation-only and bypassed during Diagnostics/pose display | Reduce display jitter without feeding changed geometry to any model | Preview config and `preview_publish.py`; compare raw boxes in Diagnostics |
| Memory/thermal/capture faults can suspend recording; queues/caches remain bounded | Protect the appliance rather than exhausting resources to preserve footage | Resource config, recorder protection and telemetry; explicit health/suspension reason |
| Preview is encode-once; LCD capture is demand-driven; stalled streams reconnect | Multiple viewers must not steal frames or freeze inference | [Dashboard boundary](#dashboard-boundary); encoder delivery, reconnect state and journals |
| Appliance display does not idle-blank; Wi-Fi proactive roaming is disabled | Keep the fixed screen awake and avoid observed driver-induced network stalls | [Jetson service ownership](../jetson/jetson.md#service-ownership); X11 state and NetworkManager journal |

### Following a failure

| Question | Read first |
| --- | --- |
| Did capture or the network freeze? | Source frame advance, capture freshness/restarts and preview delivery; then engine/remote and NetworkManager journals |
| Did YOLO miss, or TrackTrack lose/change an ID? | Diagnostics cyan YOLO corners versus white tracked boxes and numeric ID transitions; saved `detections` and `tracker_lifecycle` on the same source frames |
| Why was a face not processed or accepted? | Native face geometry, `face_rejection_reason`, PAD checks/scores, candidate scores and `decision_reason` |
| Why did Passage emit or withhold an event? | Frozen model/profile hash, support decisions/edges and queue drops; then source-bound replay |
| Why is attendance absent? | Accepted face observation, inside/outside role, journal and recording provenance; do not infer identity from anonymous Passage |
| Why is footage absent? | Recording availability, trigger reasons, health suspension, retention deletions and exact timing coverage |

`samples.jsonl` retains decisions for saved source frames, not every 30 FPS live
frame. Background is 2 FPS, so a short detector gap may be absent from saved
samples. Health history is sampled too. Do not claim a cause from missing evidence.
Use live Diagnostics or a source-bound replay when those samples cannot settle it.
The existing service journals own errors and lifecycle changes; recordings own
person evidence, and bounded health JSONL owns system evidence. Do not add a
parallel identity ledger or rerun models just to manufacture diagnostics.

## Hot-path rules

### Always process fresh camera pairs

Process the newest camera pair with bounded queues. Do not wait across ticks to fill a batch. Optional work yields before camera freshness does. Keep BLAS/OMP at one thread unless Jetson evidence supports a change.

### Detector and pose share one production geometry

Both YOLO TensorRT engines use FP16 and the canonical 640 export size. Detection supports B1/B2; pose supports B1–B4 so ready enrollment images can join the two live cameras. The installed 1080p cameras are prepared to a 384x640 stride-aligned canvas at runtime.

Pose receives the detector's already-prepared GPU tensor. It must not upload, recolor, normalize, or resize the camera image again on the production path.

The detector builder, readiness check, CUDA graph capture and pose runner read selected geometry from the config. Model builders live beside their stage. `jetson/deploy/prepare_models.py` calls them with the selected source and engine paths. A stale build manifest triggers a rebuild; filenames do not enforce model selection.

The smaller 608 experiment regressed overlap behavior; changing production geometry needs representative evidence rather than an isolated throughput win.

### Keep frame ownership single-pass

Each camera capture owns one full-resolution source frame and one detector letterbox. Detector input conversion writes directly into the fixed CUDA-graph input buffer. Pose borrows that prepared GPU tensor when its B1/B2 shape matches, so it does not repeat camera upload or normalization.

After inference, preview takes the already-resized detector content instead of copying the 1080p source. Recording keeps the full-resolution lease only for its worker, where the requested 960x540 frame is produced into a reusable buffer. Preview and recording workers also reuse their resize storage, and small TensorRT outputs reuse CPU buffers.

Detector batch size follows the camera batch and is normally B2. Pose camera work may be B0, B1, or B2; ready enrollment images can grow that same forward to B3/B4. The engine admits only work that fits the next nominal camera deadline using measured device timings and the observed camera processing tail. Waiting camera frames or pending live recognition take priority. A queued request may finish across smaller forwards without waiting to fill a batch. Pose health shows the actual combined batch size; compare timings only when workloads match.

Status JSON construction, percentile calculation, and Jetson memory/power/thermal/clock probes stay outside the inference loop. Slow resource probes are cached because they do not need the 2 Hz status cadence.

### TrackTrack owns physical track continuity

YOLO person boxes feed TrackTrack. Pose decorates existing tracks with keypoints. Recognition may attach identity state, but identity logic must not silently become a second tracker.

Production constructs `BatchedPersonTracker` (TrackTrack only) and `PoseEnricher`.
Offline association comparisons and RTMPose live under `pipeline/production/tracking/benchmark/`,
outside the installed production package. They reuse detector preparation/decoding;
the live factory never imports or selects those implementations.

TrackTrack replaced the customized SFSORT path on 2026-10-06 after a fixed-input
bake-off on SmartCampus recordings. YOLO26n detections were cached once and the same
rows were replayed through each candidate. The stress set covers close walking,
crossings and sustained overlap; reviewed no-passage controls cover ordinary and idle
footage. SFSORT reproduced a symmetric-crossing raw-ID swap. TrackTrack preserved
physical IDs in the controlled crossing/dropout regression and was safer in inspected
real overlap cases by preferring a missing observation to attaching an established ID
to an ambiguous body. This is application evidence, not a generic best-MOT claim.

Production is tuned on Ultralytics 8.4.173 with high/low/new thresholds
0.25/0.05/0.30, match threshold 0.675 and a 45-frame buffer. The final sweep used
cached rows from the exact production TensorRT detector. Compared with 0.625,
0.675 slightly increased stress-set observation coverage while reducing the
fragmentation/churn proxy, with no control-set ghost tracks. Fixed cameras keep GMC
off. The optional relaxed lost-track rebind remains off because wrong-person
avoidance is more important than raw observation coverage.

The final exact-engine receipt covers 2,316 frames: 13 stress clips and 10 reviewed
controls. At 0.675, the stress fragmentation/churn proxy was 9 versus 15 at 0.625;
control ghost outputs were zero and tracker p95 was about 1.54 ms on the benchmark
laptop. This proxy is not labeled IDF1 and does not replace manual crossing review;
the controlled crossing/dropout regression remains the hard no-swap check.

Body ReID also remains off. On the Orin Nano, the FP16 TensorRT nano ReID encoder
cost about 7/10.5/16.8/30.8 ms for 1/2/4/8 simultaneous people. On the real
SmartCampus stress clips, always-on appearance matching produced only a modest proxy
gain: the summed excess-ID proxy moved from 9 to 7 and high-overlap duplicate-track
frames from 105 to 85, while coverage stayed essentially flat. That is not labeled
proof of fewer wrong-person swaps, and it does not justify paying the encoder cost
every frame. If future labeled failures justify appearance, test a bounded
ambiguity-triggered path separately rather than turning ReID on globally.

The prepared end-to-end detector applies the configured overlap filter to person
rows before tracking. Low-confidence recovery rows can otherwise contain duplicate
boxes that falsely make one body's association look contested.
The deployed YOLO26 detector uses the NMS-free one-to-one head. `nms: false` is an
explicit production/export contract, not an Ultralytics default: omitting it on
8.4.173 exports the raw one-to-many head and bypasses the compact detector fast path.
The engine manifest and readiness check enforce this contract. NMS-free does not
guarantee perfect detections:
small false person boxes can survive high-IoU duplicate suppression. Scores from
0.05 to 0.25 can recover existing tracks but cannot start new ones; new tracks must
clear 0.30. A nested box
alone cannot distinguish a duplicate from another overlapping person. Compare
detector heads on representative source-bound footage before changing the export;
the [Ultralytics guide](https://docs.ultralytics.com/guides/end2end-detection)
explains head selection, and loading options cannot rebuild an exported graph.

After the 8.4.173 upgrade exposed this default change, rebuilding with the explicit
contract restored the live detector to roughly 7 ms p50 total on the Orin Nano
(about 1 ms preparation, 5.2 ms TensorRT inference and 0.7 ms postprocess) while both
cameras held 30 FPS. Treat the compact output shape and manifest check as part of the
performance contract, not just an export detail.

Recognition retains evidence for the same ID while TrackTrack marks it temporarily lost,
and retires it when TrackTrack expires it. Missing faces and turning away do not clear
a confirmed name. Recognition does not veto TrackTrack continuity or filter its output
boxes again.
A genuine ID swap carries the attached name to the wrong body. A later contradictory
face can revoke it, but another usable face may never appear. Preventing swaps is
the tracker's job; recognition retention does not establish crowded tracking quality.

Live recognition and guided enrollment share the pose runner and face crop geometry. Enrollment uses validated browser MediaPipe metadata for head-angle labels: inferred mouth points in a three-landmark crop cannot independently verify those angles. Enrollment disables the live frontal-only gate because its capture sweep includes profiles.

### Attendance and presence

`status.presence` is the engine's current inside-room snapshot. Attendance owns persisted known-person history, and recording sidecars own exact-frame evidence. Clients consume those owners rather than deriving competing ledgers. Unavailable inside vision means unavailable presence, not an empty room. Passage is an anonymous crossing detector, not a second occupancy source.

Named attendance currently comes from accepted face observations. The engine writes
`seen_inside` / `seen_outside`; the attendance roster counts `seen_inside` and historical
named `entered` records. An outside sighting alone does not establish classroom entry.
Passage events are anonymous; named attendance requires accepted face observations.
A crossing event alone does not identify a person.

Source-timed recording summaries own historical movement counts. Group trigger flags
must not gate their events. Outside-only sightings appear in the roster and timeline,
but do not count as classroom attendance. Archived shadow predictions remain research
evidence and do not enter attendance totals.

Attendance history has one resolved event stream. Journal observations are primary;
recording-derived evidence may fill gaps but must not replace a journal timestamp for
the same fact. The remote server owns that precedence and exact-footage enrichment.
Dashboard clients render the returned events instead of maintaining a second merge
policy in the browser.

When investigating a late first-seen time, trace the exact recording through person
detection, face opportunity/quality, PAD, identity acceptance, crossing evidence and the
attendance consumer. A person recognized inside while leaving may have entered earlier;
the late sighting alone cannot establish when. Check retained coverage before treating
an absent recorded arrival as a missed event.

Future named crossing attribution belongs after the anonymous classifier and must use
unambiguous existing face-backed local evidence. Keep names out of model features. Do
not assign a scene-level crossing to the nearest known person by time, silently add
cross-camera identity, or mark hallway passers-by present to improve attendance recall.

### Recognition uses slack

PAD and AdaFace are not allowed to make the detector wait for stale frames. Live recognition and enrollment share measured AdaFace admission; live uses up to B2 and enrollment up to B4, reducing batches to fit camera slack. [The current 612 MHz B1-B4 measurement](../jetson/receipts/adaface-batching-20261007.json) records the production-clock throughput/latency tradeoff; startup warmup measures the device budget. Do not replace that budget with a fixed admission delay: a passing face can disappear before it gets enough recognition attempts.

Unidentified tracks keep trying from each new valid pose crop; accepted identities
are rechecked at a lower rate. Pose confidence, eye spacing in native source pixels
and alignment geometry determine face eligibility, rather than person-box bottom contact
or estimated distance. The 112-pixel aligned input does not imply 112 native pixels.
Once geometry produces a crop, lighting, blur, contrast and clipping are diagnostic
measurements, not another admission policy. They are computed once with the crop;
PAD then AdaFace reuse that source evidence. Guided enrollment ranks valid samples
for its templates but has no photometric rejection floor.
Every selected face crop gets its own PAD check before AdaFace, including periodic
confirmed-name rechecks. A strong spoof result blocks only that crop; the next crop
is checked independently. There is no cached live bypass, retry interval or hit
counter. Inconclusive scores allow identity matching; missing PAD pixels skip that
crop without classifying the person as fake. PAD accuracy still needs labeled truth.
SCRFD, hybrid recovery, scene detectors and PAD shadow modes are retired, including
their replay routes and standalone cache/migration/calibration helpers. Persisted
embedding namespace strings retain their old spelling so existing enrollment vectors
remain accessible; those names do not select a detector.
Cleared faces get the next available recognition slot before another PAD sample;
repeated ambiguous PAD results must not starve an already-cleared face.
PAD and AdaFace use the same measured batch admission; a fixed PAD allowance is
not a device timing measurement. Smaller ready batches can use shorter camera slack.
Both stages get a B1 progress attempt after 0.5 seconds without service when no
camera frame is waiting. It may overrun the predicted next deadline; this prevents
a timing spike from permanently stranding a crop. Queued camera frames still win.

Recordings preserve native face boxes and their source-frame age, decision reasons,
candidate margins, face check counts and crop/identity decision reasons from the exact
frame. Inspect those before changing identity thresholds; visible face geometry alone
does not prove accepted identity.
The [October 5 device check](../jetson/receipts/attendance-recognition-20261005.json)
records the restored historical counts and pixel-size sampling, with its accuracy limits.

Convex engine subscriptions must use the async Python iterator. The synchronous iterator holds the GIL while waiting and freezes inference.

### One GPU owner

Live model execution is serialized through the production engine. Avoid adding parallel model owners, background CUDA processes, or larger temporal batches unless a whole-system qualification shows a real win.

## Timing semantics

The dashboard metrics are wall-time accounting buckets, not CUDA kernel profiler numbers.

`yolo_inference_ms` starts after the CPU-side detector input-prep call returns. Input conversion is queued on CUDA, then TensorRT is launched asynchronously inside the captured CUDA graph. The graph runner waits for its private stream before returning, so some queued GPU conversion time lands in the YOLO inference wall bucket.

`pose_inference_ms` reuses the detector's prepared GPU tensor and waits for the pose result. It does not pay the detector upload/color/layout/normalization work again.

That means YOLO and pose inference-wall values are useful for pipeline accounting, but they are not directly comparable as pure TensorRT kernel times. They are also only comparable to each other when the batch sizes match. Use Nsight or CUDA events around the engine execution if a kernel-only comparison is needed.

For normal diagnostics, keep these boundaries:

- `batch_cycle_ms`: scheduler wait plus dispatched engine work.
- `batch_total_ms`: dispatched work through frame-lease release.
- named model substages plus an explicit residual must add back to their parent wall time.

Do not add extra `torch.cuda.synchronize()` calls just to make dashboard numbers look cleaner. Diagnostic synchronization can change the workload being measured.

## Camera and memory rules

Camera capture runs outside the inference thread. The engine consumes the newest complete pair.

Keep bounded queues and bounded caches. The 8 GiB Jetson has enough memory for the qualified stack, but repeated model owners, large retained tensors, or service restart churn can cause transient allocation failures even when steady-state memory looks acceptable.

Capture and recording writers must not block inference/capture. Ring exhaustion is a fault, not normal queueing. Recorder protection responds to engine-down, ring pressure, memory and thermal faults; throughput alone is not a protection signal.

## Recording and telemetry

Recording uses the engine's recording IPC. Metadata travels with the exact frame and must not be reconstructed from the slower `status.json` stream.

High-rate recording is candidate acquisition, not a confirmed crossing. It starts
when person boxes reach the bottom 5% of both views within two source seconds,
in either order, and retains post-roll. The engine remembers contacts from every
processed frame using capture monotonic time; slow status polling must not miss
a brief contact or reconstruct its timing. Height, horizontal position, pose and
tracker recovery do not add recording conditions. Review shares the same geometry.
Passage supplies entry/exit predictions separately. Pre-roll is existing 2 FPS
background footage; 15 FPS acquisition begins after paired contact, so it cannot
retroactively recover higher-rate approach frames.

The Jetson is also the authority for recorded wall time. Attendance events carry one epoch timestamp, while saved footage maps that timestamp to media through `timing.coverage_started_at`, source-indexed coverage intervals, and `timing.jsonl`. Cross-surface navigation is strict: Attendance links to footage only when that exact timestamp is still retained. Missing 14:16 footage must stay unavailable rather than opening a nearby 14:18 clip.

The host clock is disciplined by the operating system, not by SmartCampus. Keep the Jetson timezone at `Asia/Phnom_Penh` and systemd NTP enabled/synchronized; do not add a second application cron or clock-correction loop. Recording timestamps use the Jetson clock plus monotonic/source timing so NTP corrections do not rewrite media order.

`samples.jsonl` is evidence, not a second clock. It preserves the saved per-frame detector/tracker/pose/identity state used by review overlays and offline validation. Media alignment comes from the timing index; clients must not reconstruct wall time from encoded frame number when source timing exists.

Record the outputs already computed, without rerunning a model for diagnostics.
Native detector rows are `[x1,y1,x2,y2,confidence,class_id]` before tracking. The one
track list preserves every TrackTrack output sent to Passage and adds face evidence
where it exists. No consumer applies another duplicate-box filter after TrackTrack. Detection
coordinate conversion and JSON serialization belong to the recording worker and
run only for requested frames.

Face evidence retains candidate/runner-up scores, crop size, eye spacing, blur,
brightness, clipping, contrast, entropy and PAD scores. `match_frame_index` locates
the crop that produced the match; `face_age_frames` locates the latest materialized
crop. The session's `inference`
metadata binds the configuration hash, runtime source hash, actual tracker settings,
perception implementation hashes, model routes, and each TensorRT artifact plus its
builder-manifest hash and payload. It also records the effective face, pose-crop and
PAD policies once. It contains no enrollment vectors or credentials.
Older missing fields stay unknown; current policy must not be substituted for them.

Recording review uses source-indexed still-frame requests because the UI needs exact
wall-clock seeking, paired-camera alignment, and overlays from saved evidence. The day
catalog has a compact review view plus revision checks so paused polling does not resend
unchanged catalogs. Do not replace this with approximate encoded-video seeking unless
the replacement preserves the same exact source-timing contract.

Automatic recordings have one production root: `output/automatic_recordings`. Each session directory is self-contained: `manifest.json` is the session/catalog summary, `timing.jsonl` owns exact wall/source/media alignment, `samples.jsonl` owns saved model/tracker/identity evidence, and the paired camera media files own pixels. Keep those roles separate; do not add a second recording database or reconstruct timing from filenames/frame numbers. Run provenance in the manifest includes the effective config hash, perception-source hashes, tracker policy, and the builder-owned detector/pose TensorRT sidecar manifests so export-profile changes are auditable without duplicating their schema.

The recorder appends the already-prepared 960x540 BGR frames to one MPEG-4 encoder per camera. Fragmented MP4 commits approximately one second at a time; JSONL stores metadata, never pixels. On interrupted recording, recovery retains only the prefix present in both videos, samples and timing. An unfinished fragment can be lost. This improves recoverability, not encoder CPU cost; the [Jetson receipt](../jetson/receipts/recording-review-20261002.json) records both measurements.

Background records continuously at 2 FPS and remains available until storage pressure requires deletion. Physical files remain short: 30 seconds for background, 60 seconds for events. They bound recovery and allow selective retention; the dashboard presents continuous coverage periods on one day timeline. Rotation jitter joins adjacent files, while indexed gaps, interruptions and deleted coverage split periods. Inside low light skips raw inside pixels and inference; a cached placeholder preserves A/B timing while outside footage continues. The live preview and recorder card show this decision from the engine's signal gate. The two preceding background chunks can be promoted to event context, and event footage includes post-roll.

One disk reserve owns retention. Under pressure delete background older than 48
hours, ordinary context, recent background, ordinary events, recognized event groups,
then Passage groups. Oldest wins within each tier, and event-group priority includes
its context. The 48-hour background target is best effort, not a second quota or a
reason to exhaust the disk. Without pressure, keep all available coverage. Recognized
event priority comes from accepted observations already in the recording summary;
it creates no new identity or attendance claim. Active recordings and review leases
are protected. Independent validation audits retain their configured minimum window
except during a true low-space emergency.

Telemetry is health history only. Engine run/configuration IDs and observed source
frame indices link its sampled timings, queues, Passage worker lag/drops and exposure
decisions to recordings. Keep it free of people, identities, events and pixels.
Its status age matters: health samples are not exact-frame inference evidence.

## Validation rules

Use the smallest test that answers the question, then run the whole-system gate before calling a runtime change qualified.

For detector/tracker changes, replay identical detector rows when possible so model variance does not decide the comparison. A screen recording can locate a visible problem but cannot prove what YOLO emitted.

For performance work, compare representative live or recorded workloads and watch tails, camera freshness, memory, power, and recorder health. An isolated microbenchmark is evidence, not a promotion decision.

Call a metric recall, false-positive rate, or ID-switch rate only when the required ground truth exists.

Retained recording sources are local and ignored. Check source availability before using an old dataset; a historical filename in a document does not establish retained footage or crossing truth. Update the owning decision when representative evidence changes it.
