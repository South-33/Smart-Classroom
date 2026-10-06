# Engineering notes

This file owns the shared runtime architecture. Domain workflows live in their owning documents. Retain receipts for reusable benchmark measurements; Git history owns retired experiments and one-off checks.

## Sources of truth

Use one owner for each kind of decision:

| Concern | Source of truth |
| --- | --- |
| Production model and runtime invariants | `pipeline/src/smartcampus/pipeline_contract.py` |
| Tunable application settings | `config.json` |
| Jetson software boundary | `jetson/runtime-contract.json` |
| Jetson operation and recovery | `jetson/jetson.md` |
| Camera/exposure behavior | `docs/cameras.md` |
| Passage work | `docs/passage.md` |

Do not copy fixed production values into new scripts or docs. Import the contract in Python, or make the deployment helper read the same canonical default.

`operator` and `kiosk` are retired UI product names, not commands or compatibility aliases. Root `config.json` is the only production policy; target-local TensorRT artifacts are build products, not another configuration.

## Production flow

```text
Inside camera  ---\
                  +-> prepared 384x640 camera tensor
Outside camera ---/             |
                                +-> YOLO26n detect -> SFSORT
                                |
                                +-> YOLO26n-pose on the same GPU tensor
                                             |
                                             +-> face/PAD opportunities -> AdaFace
```

The engine owns cameras, live inference, tracking state, recognition state, and the live status snapshot. The recorder, dashboard service, terminal UI, and telemetry are clients. They must not open cameras or load a second copy of the live models.

### Dashboard boundary

The dashboard is one React/Vite browser-compatible app served from the existing
Jetson remote service. Starlette owns routing/static files and Uvicorn owns the
HTTP server. The Jetson does not run Node, Rust/Tauri, a second frontend
process, or cross-origin API plumbing.

Operator laptops may wrap that same URL in `ui/shell`, a deliberately thin
Tauri window. The shell owns no API calls, auth, camera transport, application
state, or frontend assets. It exists only so `smartcampus` behaves as a native
application instead of opening the user's browser.

Live camera previews stay encode-once on the Jetson. Each slot is JPEG-encoded
at 15 FPS and the same encoded frames can be streamed to multiple viewers.
Browsers parse the existing framed HTTP byte stream with Fetch/ReadableStream,
so adding a viewer increases network/socket work but does not add another model
owner or JPEG encoder. Status remains a cheap serial 1 Hz request and hidden
pages stop their page-specific polling.

The viewer reconnects when a stream delivers no complete frame for five seconds;
stalled GET requests expire after ten seconds so polling can resume. The last image
is marked as reconnecting rather than silently appearing live. Compare delivered
frame gaps with engine frame counters before attributing a freeze to inference.

LCD reads the physical X11 display in the remote service, on demand. One worker
captures and encodes each screen image for all viewers; it never runs inference
or rebuilds the terminal UI. Closing LCD stops capture after its short demand lease.
The [device check](../jetson/receipts/lcd-stream-20261005.json) records readability,
capture cost and simultaneous camera/LCD delivery.
The fullscreen terminal disables X11 blanking at startup; the appliance session
also disables desktop dimming and idle suspension. Screen capture is a reader,
not a mechanism for keeping the physical display awake.

## Hot-path rules

### Always process fresh camera pairs

Process the newest camera pair with bounded queues. Do not wait across ticks to fill a batch. Optional work yields before camera freshness does. Keep BLAS/OMP at one thread unless Jetson evidence supports a change.

### Detector and pose share one production geometry

Both YOLO TensorRT engines use FP16 and the canonical 640 export size. Detection supports B1/B2; pose supports B1–B4 so ready enrollment images can join the two live cameras. The installed 1080p cameras are prepared to a 384x640 stride-aligned canvas at runtime.

Pose receives the detector's already-prepared GPU tensor. It must not upload, recolor, normalize, or resize the camera image again on the production path.

`prepare_yolo_engine.py`, readiness checks, CUDA graph capture, and the pose runner all read the same canonical geometry from `pipeline_contract.py`. A detector engine built around a different export size is a readiness failure.

The smaller 608 experiment regressed overlap behavior; changing production geometry needs representative evidence rather than an isolated throughput win.

### Keep frame ownership single-pass

Each camera capture owns one full-resolution source frame and one detector letterbox. Detector input conversion writes directly into the fixed CUDA-graph input buffer. Pose borrows that prepared GPU tensor when its B1/B2 shape matches, so it does not repeat camera upload or normalization.

After inference, preview takes the already-resized detector content instead of copying the 1080p source. Recording keeps the full-resolution lease only for its worker, where the requested 960x540 frame is produced into a reusable buffer. Preview and recording workers also reuse their resize storage, and small TensorRT outputs reuse CPU buffers.

Detector batch size follows the camera batch and is normally B2. Pose camera work may be B0, B1, or B2; ready enrollment images can grow that same forward to B3/B4. The engine admits only work that fits the next nominal camera deadline using measured device timings and the observed camera processing tail. Waiting camera frames or pending live recognition take priority. A queued request may finish across smaller forwards without waiting to fill a batch. Pose health shows the actual combined batch size; compare timings only when workloads match.

Status JSON construction, percentile calculation, and Jetson memory/power/thermal/clock probes stay outside the inference loop. Slow resource probes are cached because they do not need the 2 Hz status cadence.

### SFSORT owns physical track continuity

YOLO person boxes feed SFSORT. Pose decorates existing tracks with keypoints. Recognition may attach identity state, but identity logic must not silently become a second tracker.

The prepared end-to-end detector applies the configured overlap filter to person
rows before tracking. Low-confidence recovery rows can otherwise contain duplicate
boxes that falsely make one body's association look contested.

Recognition retains evidence for the same ID while SFSORT marks it temporarily lost,
and retires it when SFSORT expires it. Missing faces or turning away do not clear a
confirmed name; ambiguous physical association still requires fresh face evidence.

Short-lived CPU appearance recovery is provisional only: `Name ?` is treated as
unknown by attendance, presence and face acquisition. It never changes tracker IDs.
It is currently disabled in `config.json` for the live identity comparison, alongside
Passage; re-enable these explicitly after the investigation.

Live recognition and guided enrollment share the pose runner and face crop geometry. Enrollment uses validated browser MediaPipe metadata for head-angle labels: inferred mouth points in a three-landmark crop cannot independently verify those angles. Enrollment disables the live frontal-only gate because its capture sweep includes profiles. Do not add a second learned Body ReID system to the live runtime.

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

PAD and AdaFace are not allowed to make the detector wait for stale frames. Live recognition and enrollment share measured AdaFace admission; live uses up to B2 and enrollment up to B4, reducing batches to fit camera slack. [The B1–B4 hardware comparison](../jetson/receipts/enrollment-batching-20261002.json) records the throughput/latency tradeoff; startup warmup measures the device budget. Do not replace that budget with a fixed admission delay: a passing face can disappear before it gets enough recognition attempts.

Unidentified tracks keep trying from each new valid pose crop; accepted identities
are rechecked at a lower rate. Pose confidence, eye spacing in native source pixels
and alignment geometry determine face eligibility, rather than person-box bottom contact
or estimated distance. The 112-pixel aligned input does not imply 112 native pixels.
Once geometry produces a crop, lighting, blur, contrast and clipping are diagnostic
measurements, not another admission policy. They are computed once with the crop;
PAD then AdaFace reuse that source evidence. Guided enrollment ranks valid samples
for its templates but has no photometric rejection floor.
PAD has one behavior: two independent strong spoof samples withhold face ID;
ambiguous or unavailable evidence stays inconclusive. This confirmation rule limits
one-sample rejection, but its real false-positive rate still needs labeled PAD truth.
SCRFD, hybrid recovery, scene detectors and PAD shadow modes are retired, including
their replay routes and standalone cache/migration/calibration helpers. Persisted
embedding namespace strings retain their old spelling so existing enrollment vectors
remain accessible; those names do not select a detector.
Cleared faces get the next available recognition slot before another PAD sample;
repeated ambiguous PAD results must not starve an already-cleared face.
PAD and AdaFace use the same measured batch admission; a fixed PAD allowance is
not a device timing measurement. Smaller ready batches can use shorter camera slack.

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
track list preserves every tracker input sent to Passage, including duplicates
excluded from face recognition, and adds face evidence where it exists. Detection
coordinate conversion and JSON serialization belong to the recording worker and
run only for requested frames.

Face evidence retains candidate/runner-up scores, crop size, eye spacing, blur,
brightness, clipping, contrast, entropy and PAD scores. `match_frame_index` locates
the crop that produced the match; `face_age_frames` locates the latest materialized
crop. The session's `inference`
metadata binds the configuration hash, engine hash, model routes and effective face,
pose-crop and PAD policies once. It contains no enrollment vectors or credentials.
Older missing fields stay unknown; current policy must not be substituted for them.

Recording review uses source-indexed still-frame requests because the UI needs exact
wall-clock seeking, paired-camera alignment, and overlays from saved evidence. The day
catalog has a compact review view plus revision checks so paused polling does not resend
unchanged catalogs. Do not replace this with approximate encoded-video seeking unless
the replacement preserves the same exact source-timing contract.

Automatic recordings have one production root: `output/automatic_recordings`. Each session directory is self-contained: `manifest.json` is the session/catalog summary, `timing.jsonl` owns exact wall/source/media alignment, `samples.jsonl` owns saved model/tracker/identity evidence, and the paired camera media files own pixels. Keep those roles separate; do not add a second recording database or reconstruct timing from filenames/frame numbers.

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
