# Engineering notes

This file describes the current production architecture and the rules that keep it stable. It is not an experiment log. Old benchmark details and rejected prototypes belong in Git history.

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

## Hot-path rules

### Always process fresh camera pairs

The pipeline is freshness-first. Do not build a frame backlog to improve batching. If downstream work cannot keep up, optional work yields before camera freshness does.

### Detector and pose share one production geometry

Both YOLO TensorRT engines are built as FP16, dynamic B1/B2 engines with the canonical 640 export size. The installed 1080p cameras are prepared to a 384x640 stride-aligned canvas at runtime.

Pose receives the detector's already-prepared GPU tensor. It must not upload, recolor, normalize, or resize the camera image again on the production path.

`prepare_yolo_engine.py`, readiness checks, CUDA graph capture, and the pose runner all read the same canonical geometry from `pipeline_contract.py`. A detector engine built around a different export size is a readiness failure.

### Keep frame ownership single-pass

Each camera capture owns one full-resolution source frame and one detector letterbox. Detector input conversion writes directly into the fixed CUDA-graph input buffer. Pose borrows that prepared GPU tensor when its B1/B2 shape matches, so it does not repeat camera upload or normalization.

After inference, preview takes the already-resized detector content instead of copying the 1080p source. Recording keeps the full-resolution lease only for its worker, where the requested 960x540 frame is produced into a reusable buffer. Preview and recording workers also reuse their resize storage, and small TensorRT outputs reuse CPU buffers.

Detector batch size follows the camera batch and is normally B2. Pose only runs for camera frames with tracked people, so it may be B0, B1, or B2. The health UI exposes both batch sizes; compare model timings only when the workloads match.

Status JSON construction, percentile calculation, and Jetson memory/power/thermal/clock probes stay outside the inference loop. Slow resource probes are cached because they do not need the 2 Hz status cadence.

### SFSORT owns physical track continuity

YOLO person boxes feed SFSORT. Pose decorates existing tracks with keypoints. Recognition may attach identity state, but identity logic must not silently become a second tracker.

Short-lived CPU appearance recovery is provisional only. Hard identity requires the normal face/association rules.

### Attendance and Passage

Named attendance currently comes from accepted face observations. The engine writes
`seen_inside` / `seen_outside`; the attendance roster counts `seen_inside` and historical
named `entered` records. An outside sighting alone does not establish classroom entry.
Passage events are anonymous, and the configured Passage runtime is observational in
shadow. There is currently no engine path that turns its crossing events into named
attendance entries; changing only `shadow` does not add that integration.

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

PAD and AdaFace are not allowed to make the detector wait for stale frames. Deferred recognition runs only when the scheduler has room. Enrollment can finish asynchronously.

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

The recorder has its own strict service limits and must stay weaker than inference.

## Recording and telemetry

Recording uses the engine's recording IPC. Metadata travels with the exact frame and must not be reconstructed from the slower `status.json` stream.

The Jetson is also the authority for recorded wall time. Attendance events carry one epoch timestamp, while saved footage maps that timestamp to media through `timing.coverage_started_at`, source-indexed coverage intervals, and `timing.jsonl`. Cross-surface navigation is strict: Attendance links to footage only when that exact timestamp is still retained. Missing 14:16 footage must stay unavailable rather than opening a nearby 14:18 clip.

The host clock is disciplined by the operating system, not by SmartCampus. Keep the Jetson timezone at `Asia/Phnom_Penh` and systemd NTP enabled/synchronized; do not add a second application cron or clock-correction loop. Recording timestamps use the Jetson clock plus monotonic/source timing so NTP corrections do not rewrite media order.

`samples.jsonl` is evidence, not a second clock. It preserves the saved per-frame detector/tracker/pose/identity state used by review overlays and offline validation. Media alignment comes from the timing index; clients must not reconstruct wall time from encoded frame number when source timing exists.

Recording review uses source-indexed still-frame requests because the UI needs exact
wall-clock seeking, paired-camera alignment, and overlays from saved evidence. The day
catalog has a compact review view plus revision checks so paused polling does not resend
unchanged catalogs. Do not replace this with approximate encoded-video seeking unless
the replacement preserves the same exact source-timing contract.

Automatic recordings have one production root: `output/automatic_recordings`. Each session directory is self-contained: `manifest.json` is the session/catalog summary, `timing.jsonl` owns exact wall/source/media alignment, `samples.jsonl` owns saved model/tracker/identity evidence, and the paired camera media files own pixels. Keep those roles separate; do not add a second recording database or reconstruct timing from filenames/frame numbers.

Background is only a bounded pre-roll ring: 2 FPS, 30-second chunks, newest two completed chunks plus the active writer. When an event starts, retained pre-roll is promoted to `context`; event footage records at the event rate in 60-second chunks with post-roll. Under storage pressure, delete by evidence value rather than age alone: remaining background first, ordinary context next, ordinary events after that, and Passage-linked event groups last; oldest wins inside a value tier. A Passage-linked group includes its promoted context so the lead-in is not discarded before the crossing clip. Active sessions and review leases are untouchable. Recent validation audits remain independently protected for their configured minimum window, but may be reclaimed in a true low-space emergency.

Telemetry is health history only. It must not become another event, identity, frame, or image store.

## Validation rules

Use the smallest test that answers the question, then run the whole-system gate before calling a runtime change qualified.

For detector/tracker changes, replay identical detector rows when possible so model variance does not decide the comparison. A screen recording can locate a visible problem but cannot prove what YOLO emitted.

For performance work, compare representative live or recorded workloads and watch tails, camera freshness, memory, power, and recorder health. An isolated microbenchmark is evidence, not a promotion decision.

Call a metric recall, false-positive rate, or ID-switch rate only when the required ground truth exists.

## Recorded datasets

Media under `output/dataset_recordings/` is local and ignored by Git.

| Recording | Main use |
| --- | --- |
| `doorway_session4_20260730_180318` | overlap, tracker behavior, doorway pose, hard-scene timing |
| `doorway_session2_20260730_174838` | sustained identity, face alignment, longer timing |
| `doorway_session3_20260730_175931` | quiet throughput and duplicate/ghost-track checks |

Session4 uses labelled crossing truth from `pipeline/validation/ground_truth/doorway_session4.json`; do not infer crossing truth from frame numbers alone.

## Stable decisions

These have enough evidence behind them that they should not be reopened casually:

| Area | Current decision |
| --- | --- |
| Detector size | 640 max-side production geometry. The 608 experiment regressed overlap behavior. |
| Tracking | SFSORT remains the camera-local association owner. |
| Pose | Reuse the detector tensor. Do not add another camera-image preprocessing path. |
| Live face detection | Pose landmarks are the normal live face geometry. SCRFD is for guided enrollment. |
| Body identity | No second learned Body ReID system in the live runtime. |
| Recording | Keep 960x540 `mp4v` until a qualified low-cost hardware encoder exists. |
| Camera capture | Keep the qualified backend/profile rather than switching capture APIs for isolated wins. |
| GPU scheduling | B1/B2 immediate work beats larger buffered batches for this freshness-first pipeline. |
| Performance tuning | Promote only whole-system wins. Small isolated wins that worsen tails or complexity stay out. |

If one of these assumptions changes materially, rerun current validation and document the new evidence. Do not carry old benchmark numbers forward as if they were a permanent contract.
