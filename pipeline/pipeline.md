# Pipeline

This document owns the live pipeline and its engineering decisions. [Passage](passage/passage.md) owns model development and review. [Jetson](../jetson/jetson.md) owns deployment, services, and device measurements. [Dashboard](../ui/dashboard/dashboard.md) owns UI, API, and transport behavior.

Stages live directly under `pipeline/`. `runtime/` owns the shared engine, scheduler, IPC, and config. Each stage owns its `test/`, temporary `experiment/<question>/`, durable `data/`, and ignored `output/`. Test discovery follows the files without a folder registry.

## Selected settings

`runtime/config.json` selects models, camera settings, recognition rules, and recording policy (read through `runtime/config.py`; paths relative to `pipeline/runtime/`). Policy dataclasses own defaults, types, and validation—add a setting once there and put a value in JSON only when deployment needs to select it. AdaFace, shared-frame pose, and MiniFAS 80×80 are implementation facts, not selectable backends. Stage builders own TensorRT engines and `.engine.json` manifests; `jetson/deploy/prepare_models.py` rebuilds when stale.

## Production flow

```text
Inside and outside cameras
  -> capture and decode
  -> one prepared camera tensor
  -> person detection
  -> tracking on CPU + same-frame pose on GPU
  -> acquire or recheck face identity: eligibility -> PAD -> AdaFace
     -> retain eligible anonymous evidence for known and unknown people
  -> Passage, presence, and attendance
  -> preview, recording, and status
```

One engine owns cameras, models, and live state. Recorder, dashboard, terminal, and telemetry are clients only. Target 30 FPS per camera using the newest complete pair and bounded queues (never wait to fill a batch). Fresh ancillary work yields to camera inference; work with no progress for **0.5 s** gets one bounded turn so recognition and enrollment cannot starve. Keep BLAS/OMP at 1 thread unless Jetson evidence justifies otherwise.

## Cameras, input preparation, and frame ownership

- **Capture**: two physical cameras capture outside the inference thread. Camera A decodes MJPEG directly to BGR; Camera B stays in native 1920×1080 YUYV and derives exact detector, exposure, and recognition/PAD views without always-on full-frame BGR conversion (recording materializes BGR only for requested frames; falls back to BGR if negotiation fails). Inside darkness checks run before resize/inference; unavailable vision means unknown presence, not an empty room. See [Cameras](cameras/cameras.md) and [native-YUYV receipt](../jetson/receipts/outside-native-yuyv-20261012.json).
- **One prepared tensor**: 1080p images map to 384×640 via exact 3:1 integer centers (`(3*x+1, 3*y+1)`): Camera A uses `INTER_NEAREST_EXACT` on the regular letterbox path (plain `INTER_NEAREST` selects the wrong pixels), Camera B converts only the 230,400 surviving pixels via a hash-addressed native BT.601 helper ([receipt](../jetson/receipts/outside-native-yuyv-detector-direct-accepted-20261014.json)). Detector upload uses reusable pinned staging and graph-owned GPU storage; its CUDA graph performs BGR/layout/normalization ([conversion receipt](../jetson/receipts/detector-conversion-accepted-20261018.json)). Pose borrows that normalized tensor directly.
- **Frame leases**: each camera ring has 5 slots and permits at most **2 outstanding leases** ([multilease accepted](../jetson/receipts/camera-multilease-native-20261009.json), [rejected pre-native](../jetson/receipts/camera-multilease-20261009.json)) so a newer frame can prepare while the prior frame is downstream. Release leases on both success and failure (if recording resize produces an independent copy, release before IPC serialization; if aliasing camera memory, hold through publication). Ring exhaustion is a fault. Keep physical delivery (`capture_freshness.current_delivered_fps`), prepared (`capture.current_2s`), and processed FPS separate.
- **Rejected**: 608-size detector (regressed overlap), separate fixed-1080p wrapper, VIC-only conversion ([VIC receipt](../jetson/receipts/recording-vic-upper-bound-20261012.json)).

## Detection

- **Current**: YOLO26n FP16 TensorRT (`nms: false` passed explicitly on export so compact `[x1, y1, x2, y2, conf, class_id]` head is preserved). Production `.engine` files load directly via `pipeline/runtime/tensorrt_graph.py:load_direct_tensorrt_yolo` + `YoloCudaGraphs` with zero `ultralytics` or `matplotlib` import on Jetson (`-593 MiB` RSS, `0.0` max abs diff); `ultralytics` remains a lazy fallback for `.pt` weights.
- **Cross-batch prefetch**: after the current batch finishes, the engine may launch the detector CUDA graph for one already-dispatchable next camera pair while CPU publication/exposure runs ([accepted](../jetson/receipts/detector-cross-batch-prefetch-accepted-20261014.json)). Prefetched results are reused only on exact slot/frame key match; mismatches are discarded and counted as waste. An earlier post-pose prefetch launch was rejected ([receipt](../jetson/receipts/earlier-detector-prefetch-rejected-20261018.json)).

## Tracking

 - **Current**: **Hybrid-TrackTrack++** (`tracking/hybrid_tracktrack.yaml`) runs in a same-process C++17 native library built via `pipeline/runtime/native_build.py` behind one `ctypes` call per camera update (zero live `scipy` dependency; [native base](../jetson/receipts/tracktrack-native-20261009.json)). It adds OC-SORT `ORU` + `OCR` and a 449-float `12->32->1` C++17 `CostMLP` (`tracking/cost_mlp_v2.json`, trained strictly on `passage/training/general_world.py` via `tracking/training/train_cost_mlp.py` and benchmarked with `tracking/benchmark/synthetic_tracker_bench.py`). On Jetson ARM64 it matches Laptop bit-for-bit (`+3.03 HOTA`, `+3.66 IDF1`, `-24.3% IDSW`, `0.094 ms/f` on 24 unseen 3D worlds; `0.287 ms/f` mean / `0.322 ms/f` p95 for 30 simultaneous people vs `0.239 ms/f` baseline), cuts real-footage track IDs by `-23.7%` and `<5f` fragments by `-48.8%` across 50 crowded camera sequences, and cuts end-to-end Passage FPs by `-33%`. Baseline `tracking/tracktrack.yaml` stays in place for parity tests and historical receipts.
- **Ambiguity export**: native tracker exports match cost, competing row/column margin, and mutual-nearest status from the original association matrix (before iterative rival removal) so recognition defers collection and starts a new evidence epoch after ambiguous continuity.
- **Confirmed-name rule**: a confirmed name follows its physical track ID across short lost states; turning away does not clear it, and a new tracker ID never inherits identity by spatial proximity.
- **Rejected**: SFSORT (swapped IDs), always-on body ReID (7–31 ms/frame), 2-process A/B TrackTrack ([receipt](../jetson/receipts/tracktrack-parallelism-20261009.json)), Python Kalman batching ([receipt](../jetson/receipts/tracktrack-kalman-batching-20261009.json)), Kalman covariance override ([receipt](../jetson/receipts/kalman-review-20261008.json)), global motion compensation (fixed cameras).

## Pose and face crops

- **Pose**: YOLO26n-pose FP16 TensorRT borrows the normalized detector tensor and associates landmarks with existing tracks (never creates person boxes or IDs). Ready enrollment images can share a call (up to 4 total). For camera-only calls, detector completion launches the pose CUDA graph immediately from the detections-ready callback while TrackTrack runs on CPU ([overlap](../jetson/receipts/same-frame-tracker-pose-overlap-20261007.json), [prelaunch](../jetson/receipts/pose-prelaunch-accepted-20261013.json)). Turning off preview Pose overlay does not disable inference.
- **Face crops**: two-phase lazy harvesting computes pose geometry and candidate score before pixel materialization; only admitted/replacing queue slots copy the source ROI and prepare PAD pixels. Within a track's slot, an eligible frontal view outranks a larger side view; PAD-approved outranks ambiguous. Dense pose-face geometry uses a native C++ batch path for B4+ ([receipt](../jetson/receipts/native-pose-geometry-dense-acceptance-20261012.json)), scalar for B1–B3. SCRFD and separate face detectors are retired (old embedding namespace strings remain only to read saved vectors).

## PAD, identity, and automatic half enrollment

- **Live PAD + AdaFace**: MiniFASNetV2 PAD (cached TRT context; per-batch CUDA graph rejected: [receipt](../jetson/receipts/pad-cudagraph-20261012.json)) checks crops before AdaFace (direct contiguous uint8 BCHW build in checkpoint color order, blocking output copy: [input](../jetson/receipts/adaface-input-prep-20261012.json), [output](../jetson/receipts/adaface-output-wait-20261011.json)). Confirmed tracks request a source-timed face recheck every **6 s**: a strong match reinforces the lock; a strong contradiction revokes it to unknown (one recheck never relabels directly).
- **Scheduling & fairness**: cleared faces take the next identity slot before another PAD crop. Live AdaFace caps at B2 (enrollment up to B4 when deadline admission fits; [612 MHz historical batching](../jetson/receipts/adaface-batching-20261007.json)). After **0.5 s** without progress, overdue PAD uses MiniFAS B2 when two faces are ready ([accepted](../jetson/receipts/pad-overdue-b2-accepted-20261014.json); [async prelaunch rejected](../jetson/receipts/pad-prelaunch-rejected-20261014.json)). Enrollment also gets one bounded item after 0.5 s without progress.
- **Automatic face collection**: `face_gallery.mode=capture` retains bounded anonymous evidence for everyone (known and unknown) in `data/runtime/candidate_faces.sqlite3` (5 faces/encounter, >=0.35 s spacing, `burst_interval_seconds=0.10 s` for the first two crops or an unseen `center`/`left`/`right` view). Founding first two faces remain fixed; unseen views can replace redundant duplicates in `saved[2:]`. Confirmed tracks continue collection until `center`/`left`/`right` views are covered or capped, then return to 6 s rechecks.

### Candidate review and promotion

[current-plan.md](../current-plan.md) owns the four person states, product contract, and current **frozen-v5** status. Web enrollment stays outside this loop; human review labels are evaluation truth only and never route live identities.

- **Quality gate**: `recognition/candidate_profiles.py:sample_quality` checks inner face rows `44:96`, cols `32:80`—both left and right halves must pass sharpness and lighting floors. Admission, grouping, review readiness, and naming share this gate; `health.face_gallery.quality_rejections` counts defects without storing rejected pixels.
- **Frozen-v5 lifecycle**: `recognition/staged_half_candidate_v5.json` is active (`v1`–`v4` remain for provenance via `--candidate`). Locking preserves immutable founding references (`preserve_founding_on_lock: true`) and enriches at most one supporting reference per view when direct cosine to founding roots `>= 0.54`. Both locked half and full-enrolled profiles support two-strong-crop consensus rescue (`>= 0.60` best, `>= 0.54` each, `0.06` rival margin). Registry changes rebuild anonymous state so named full identities supersede their old half profile. Half IDs never enter attendance or live track display.
- **Commands & receipts**:
  - Shadow/lifecycle replay: `python -m pipeline.recognition.staged_half_eval`
  - Freeze native Jetson window: `python -m pipeline.recognition.freeze_half_sample --start <ISO+offset> --end <ISO+offset> --output <new-dir>`
  - Offline gallery comparison & holdout: `python -m pipeline.recognition.pilot_gallery_eval compare ...` / `registry data/runtime/enrollment_registry.json`
  - Receipts: [capture quality](../jetson/receipts/face-capture-quality-20261016.json), [Oct 15 pilot](../jetson/receipts/face-profile-pilot-20261015.json).

## Enrollment

- **Guided phone enrollment**: requires 4 images—auto-captured neutral frontal + chin-up + moderate left + moderate right (3 visible progress dots = up/left/right; legacy 3-view and 7-view sessions remain readable). Close-up selfies with no detected body use packaged CPU YuNet (zero or multiple faces fail). See [Enrollment](../ui/enrollment/enrollment.md#student-flow) and [phone alignment check](../jetson/receipts/phone-enrollment-20261031.json).
- **Retention**: published enrollments keep uploaded originals and derivatives (keep bucket lifecycle retention on `enrollment/`).
- **Convex transport**: always use the **async** Python Convex iterator—the synchronous iterator holds the GIL while waiting and stalls inference.

## Passage, attendance, and presence

- **Passage**: consumes anonymous observations in a bounded worker ([Passage](passage/passage.md)). Names stay out of model features and settlement. After a crossing confirms, the engine attaches an accepted face identity only from the exact camera-local endpoint track that supplied causal support (one named endpoint suffices if the other has no identity; two named endpoints must agree; nearby tracks never name a crossing).
  - Fusion preserves the winning TrackPair endpoints or lifecycle-backed SceneCrossing tracks (slot, role, local track ID, evidence time). Count-only and flow-only support cannot identify a person. A match or conflict stays settled until the event leaves the bounded history; an unresolved event can still receive late recognition.
- **Attendance vs. presence**:
  - `status.presence` = current usable inside tracks (unavailable is unknown, not empty).
  - **Named attendance** = confirmed Passage crossings with a known student identity (journal takes precedence over recording recovery). Accepted face sightings remain openable supporting evidence but never increment attendance or the calendar.
  - **Unnamed attendance** = confirmed Passage crossings with no resolved identity in the journal or retained copies, deduplicated by stable Passage event ID (not generic unknown tracks).
  - Movement totals combine confirmed journal and archived crossings by stable ID. Day boundaries use the recording coverage start plus the signed source offset, including across midnight; only the playback seek position is clamped. Legacy sidecars support both the event ring and single last event.
  - Manual passage identity corrections live in the attendance journal keyed by stable passage event ID. Confirmed corrections count in the day and month views even after footage expires; original manifests stay immutable.
  - `attendance/store.py:read_attendance_day` resolves journal + recording evidence; `read_attendance_journal_day` reads SQLite journal + corrections only (no archive scan) for shared/stakeholder reads.

## Recording and telemetry

- **Architecture**: `smartcampus-recorder.service` reads paired 960×540 MessagePack v2 IPC ([IPC receipt](../jetson/receipts/recording-msgpack-ipc-20261012.json), [dense box](../jetson/receipts/recorder-dense-box-projection-20261030.json), [prerequest](../jetson/receipts/recorder-prerequest-accepted-20261013.json); [direct IPC rejected](../jetson/receipts/recording-direct-ipc-rejected-20261013.json)) and writes fragmented MPEG-4 Q3 videos via software FFmpeg (1 codec thread; x264 and H.264 ultrafast rejected: [resource trials](../jetson/receipts/recording-resource-policy-20261011.json), [codec trials](../jetson/receipts/recording-codec-20261008.json), [storage](../jetson/receipts/recording-storage-20261008.json)). One bounded durability worker handles async `fsync` per 1s checkpoint ([durability](../jetson/receipts/recorder-durability-overlap-accepted-20261014.json)).
- **Lookback memory**: read pairing fields now and keep the original IPC bytes for dense evidence. Expand selected frames with `for_writer()` before reading tracks or subframes. Closing a clip wakes the writer and drains admitted pairs, even if the queue is full ([isolated Jetson measurements](../jetson/receipts/pipeline-throughput-20261213.json)).
- **Indexed gaps**: check source times and dispatch increments before attributing a gap to the writer. In [two pilot clips](../jetson/receipts/recorder-gallery-timing-20261213.json) all nine coincided with gallery refreshes. Replay groups equal-shape reference comparisons and reuses source-verified quality/vector preparation, never prior routing decisions. Live impact remains unverified.
- **Status continuity**: the 0.5s heartbeat does not wait for SQLite writes or gallery rebuilds. One writer coalesces wakeups, not records; shutdown resolves the final Passage batch before flushing. For gaps compare `pipeline.publication_max_ms` (process peaks), `pipeline.face_gallery.lifecycle_refresh_at` (Unix seconds) and `lifecycle_refresh_ms` with the engine journal's slow-stage warnings ([audit and local test](../jetson/receipts/engine-status-isolation-20261213.json)).
- **8-second lookback & triggers**: the recorder holds 120 paired frames at 15 FPS (122-pair limit, ~362 MiB for raw pixels) in RAM, then writes **2 FPS** background or **15 FPS** events in 60s segments ([lead-up](../jetson/receipts/recording-lead-up-20261107.json), [lookback cost](../jetson/receipts/recording-lookback-cost-20261108.json)). 15 FPS triggers:
  1. `paired_bottom_contact` (within 5 source seconds) or `passage_confirmed` (new confirmed Passage event).
  2. `useful_face_capture` (bounded high-rate background window: 8s lookback + 3s after queued PAD-live quality-eligible candidate admission, latched across later rejections/retirements; [receipt](../jetson/receipts/recording-useful-face-evidence-20261105.json)).
  A sighting alone is not a confirmed crossing. At over 2s since the last status, the recorder can continue until status age reaches 5s only if already healthy and recently receiving same-run paired dispatches. Late status cannot retrigger contacts or attach stale passage identities. Missing status, stopped engine, missing paired evidence during a delay, critical health or disk pressure still suspend recording.
  Scheduled validation audits are disabled in production (`validation_audit_duration_seconds: 0`).
- **Shutdown**: stop requests persist through caller timeouts, send EOF to both encoders before waiting, and retain draining writers until closed (never start a second writer behind a timed-out one; [I/O evidence](../jetson/receipts/recorder-io-attribution-20261012.json)). Interrupted-session recovery keeps only the prefix present in both videos, samples, and timing.
- **Archive & retention (`pipeline/recording/data`)**: each session stores `manifest.json`, `timing.jsonl`, `samples.jsonl.gz` (compacted and atomically gzipped on close by the retention worker), and paired MP4s. All footage stays uncut for **48 hours**; after 48h, unreviewed empty background (`has_people == False`, no passage/known/useful-face) auto-expires. Disk floor is **24 GiB** (early cleanup at 25.5 GiB, refill target 27 GiB; [working space](../jetson/receipts/recording-working-space-20261008.json), [long load](../jetson/receipts/recording-long-load-20261008.json)). Under pressure, unprotected sessions evict in strict semantic order: empty background (0) → background with people (1) → context (2) → event (3) → recognized sighting / `useful_face_capture` (4) → anonymous Passage (5) → enrolled Passage (6). Saved review labels/leases are never auto-deleted.
- **Timing & timezone**: Jetson owns wall time (`Asia/Phnom_Penh`, `UTC+07:00`); `recording/timing.py` owns parsed timing/sample lookup. Never reconstruct time from filenames or encoded FPS. `source_frame_sizes` is observation geometry; `saved_video_size: null` means no extra resize after 960×540 IPC.
- **Dashboard & terminal boundary**: `smartcampus-media.service` encodes H.264/fMP4 camera previews and on-demand 4 FPS JPEG LCD capture; each stream publishes latest processed capture time and latched last-person detection time for terminal sleep/wake.

## Timing semantics & validation rules

- `batch_cycle_ms` = scheduler wait + dispatched work; `batch_total_ms` = dispatched work through frame-lease release; `batch_model_overlap_ms` = CPU/GPU overlap. Elapsed times include waits and overlap—never sum overlapping stage walls or add device-wide sync just to clean up dashboard numbers.
- **GC & CUDA waits**: synchronous camera/tracker/geometry bindings borrow typed addresses from live NumPy arrays to avoid pointer cycles ([cycle removal](../jetson/receipts/native-buffer-cycle-removal-20261018.json)). Keep default Python GC and default CUDA host-wait scheduling ([heap freeze rejected](../jetson/receipts/startup-heap-freeze-rejected-20261018.json), [blocking wait rejected](../jetson/receipts/cuda-blocking-wait-rejected-20261018.json)).
- **Validation**: test behavior, buffer release, geometry, retained evidence, and recovery. Jetson performance claims require matched Jetson evidence ([Jetson compute benchmark](../jetson/jetson.md#compute-benchmark); [historical Oct 7 repeat](../jetson/receipts/benchmark-repeat-20261007.json), [Oct 12 repeat](../jetson/receipts/whole-appliance-optimization-20261012.json), [camera CPU](../jetson/receipts/camera-total-cpu-20261008.json), [measurement cost](../jetson/receipts/benchmark-measurement-cost-20261008.json)). Never call a metric recall/FPR/ID-switch without the required ground-truth labels.
