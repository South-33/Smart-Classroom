# Pipeline

This document owns the live pipeline and its engineering decisions. [Passage](passage/passage.md) owns model development and review. [Jetson](../jetson/jetson.md) owns deployment, services and device measurements. [Dashboard](../ui/dashboard/dashboard.md) owns its UI, API and transport behavior.

Stages live directly under `pipeline/`. `runtime/` owns the shared engine,
scheduler, IPC and configuration. Each stage owns its `test/`, temporary code
trials in `experiment/<question>/`, durable `data/` and ignored generated
`output/`. Test discovery follows the files; a stage change needs no folder registry.

## Selected settings

`runtime/config.json` selects the models, camera settings, recognition rules and recording policy. Read it through `runtime/config.py`. Paths are relative to the config folder. Model builders, startup and benchmarks use the same selection. A compatible model change does not need a second list of approved names.

Policy dataclasses own defaults, types and validation; the shared loader reads
their fields directly. Add a setting once there and put a value in JSON only
when the deployment needs to select it. AdaFace, shared-frame pose and MiniFAS's
80×80 input are implementation facts, not selectable backends. Startup loads and
validates once; the scheduler dispatches fresh frames without a second rate cap.

Stage builders own TensorRT artifacts and their build manifests. `jetson/deploy/prepare_models.py` calls those builders. A stale manifest causes a rebuild. Source weights are inputs; device engines are build products.

## Production flow

```text
Inside and outside cameras
  -> capture and decode
  -> one prepared camera tensor
  -> person detection
  -> tracking on CPU + same-frame pose on GPU
  -> acquire or recheck face identity: eligibility -> PAD -> AdaFace
     -> retain eligible anonymous evidence for known and unknown people
  -> Passage, presence and attendance
  -> preview, recording and status
```

One engine owns cameras, models and live state. The recorder, dashboard, terminal and telemetry read its published frames or status. They do not open cameras or load another live model.

Target 30 FPS on each camera. Use the newest complete pair and bounded queues. Do not wait to fill a batch. Fresh ancillary work yields to camera inference; work that has made no progress for 0.5 seconds gets one bounded turn so recognition and enrollment cannot starve. Keep BLAS/OMP at one thread unless Jetson evidence supports a change.

This document owns current behavior, rationale, measured cost, useful alternatives and open pipeline questions. Device measurements and harness limits belong in [Jetson](../jetson/jetson.md); Passage model work belongs in its own document.

## Cameras and exposure

- **Current:** two physical cameras capture outside the inference thread. Camera A decodes MJPEG directly to BGR. Qualified Camera B stays in native 1920x1080 YUYV and derives exact detector, exposure and recognition/PAD views without an always-on full-frame BGR conversion; recording materializes full color only for requested frames. The raw opener falls back to the previous BGR path if negotiation fails. Inside darkness checks run before resize and inference. Exposure uses each camera's own metering, shutter/gain bounds and settling rules. Camera A exposure uses the current recognition-owned face bbox when available; it does not solve another face or reuse stale face geometry. See [Cameras](cameras/cameras.md) and the [native-YUYV receipt](../jetson/receipts/outside-native-yuyv-20261012.json).
- **Why:** fresh frames matter more than a growing backlog. Very dark inside pixels do not give usable person evidence. Unavailable vision means unknown presence, not an empty room.
- **Measured cost:** quiet live health checks have shown about 30.5 captured FPS per camera. This does not establish processed FPS under full load. The [pose-face reuse check](../jetson/receipts/benchmark-pose-reuse-20261007.json) reduced profiled pose-face geometry from 12 to 10 calls per tracking batch and inference-thread CPU from about 39.8 to 38.3 ms per tracking batch. Its short unprofiled run moved normal processed rate only from about 18.1 to 18.4 FPS per camera and is not an accepted capacity comparison because coverage was incomplete and source changed. Use the device benchmark for capture rate, decode load, frame age and exposure cost.
- **Other attempts:** camera-specific tests and measurements stay in the camera document. Do not copy them here.

## Input preparation and frame ownership

- **Current:** capture holds one native frame and one detector letterbox. The installed 1080p images become a 384x640 canvas. Detector upload uses reusable pinned CPU staging and graph-owned raw GPU storage. Its existing CUDA graph performs the same BGR/layout conversion and normalization before TensorRT. Pose borrows the completed normalized tensor; it does not upload, recolor, normalize or resize it again. Unsupported shapes/dtypes retain the existing conversion path.
- **Why:** one preparation path removes repeated work and keeps detector and pose geometry consistent.
- **Measured cost:** measure CPU preparation, GPU conversion and model execution separately where possible. Detector graph timing now includes captured conversion; compare complete preparation/inference costs when work moves between intervals. [Exact conversion capture](../jetson/receipts/detector-conversion-accepted-20261018.json) saved about 0.21-0.25 ms caller CPU per tested call with exact normalized inputs and raw outputs. The fresh A/B/A controls exposed substantial drift; no large or sustained FPS gain is established.
- **Latest loaded check:** reusable pinned B2 staging keeps detector input exact and reduced isolated completed input conversion from 2.12 to 1.45 ms. The qualified 1920x1080 BGR -> 640x384 letterbox now also uses the exact 3:1 geometry directly: `INTER_LINEAR` lands on integer source centers `(3*x+1, 3*y+1)`, so one OpenCV nearest `warpAffine` into the existing content ROI produces byte-identical pixels without generic bilinear work. In the first matched full Jetson run, mean `input_prepare` wall time fell from 4.45 to 2.00 ms in busy and 4.68 to 1.84 ms in overload; caller CPU fell from 3.74 to about 1.41-1.45 ms. An independent full repeat kept preparation at 1.85/1.83 ms in busy/overload, completed all 176 enrollment images, wrote 1,381 recording pairs with zero drops and eight sealed sessions, and reached 29.14/23.44 FPS per camera with 29.89 FPS recovery. This is retained primarily as exact CPU work removal, not as a large FPS claim. See [detector preparation evidence](../jetson/receipts/detector-warp-accepted-20261013.json).
- **Camera B direct YUYV conversion:** the outside-camera path now converts only the 230,400 pixels that survive its exact 3:1 detector mapping, using OpenCV's integer BT.601 YUV422 coefficients/rounding in a hash-addressed native helper. It no longer converts 360x1920 pixels and then discards two thirds of the columns. The Jetson microcheck was byte-exact and reduced this operation from 4.39 to 0.95 ms median. In the deterministic matched full run, Camera B preparation fell from 6.07 to 1.64 ms in busy and 5.66 to 1.63 ms in overload. Busy throughput was flat; overload moved 23.13 -> 23.27 FPS (+0.62%), while Camera B overload frame age improved from about 32.0/59.4 ms mean/p95 to 25.0/54.8 ms and combined visible overload losses fell 399 -> 386. Both runs completed the exact 21-request / 176-image enrollment workload, recorded with zero drops and sealed all sessions. No recorder or recognition-throughput benefit is claimed. See [Camera B detector conversion evidence](../jetson/receipts/outside-native-yuyv-detector-direct-accepted-20261014.json).
- **Rates:** keep physical camera delivery, unique source images, prepared frames and processed frames separate. The capture worker's `capture.current_2s` counts frames after input preparation; physical delivery comes from `capture_freshness.current_delivered_fps`.
- **Frame ownership:** each camera reader permits two outstanding leased views in a five-slot ring. A newer frame can prepare while the prior frame remains downstream. When both leases remain held, preparation waits for release even while the camera process keeps delivering. Model/preview/recording work can therefore lower *prepared* FPS without lowering *physical* FPS. Investigate lease duration before assigning a prepared-rate loss to the sensor, GPU or tracker alone.
- **Other attempts:** the smaller 608-size trial regressed overlap behavior. Its isolated speed gain did not justify changing production geometry. An earlier fixed-1080p native preparation layer was exact but did not earn a repeatable appliance gain; the retained specialization is narrower and stays inside OpenCV's existing preparation owner. Retained dense face geometry is described under Face crops.

Source-box projection reuses exact letterbox geometry for recurring camera sizes.
[Jetson CPU comparison](../jetson/receipts/pipeline-branch-review-20261008.json)
measured 5.54 to 4.11 microseconds per box with identical coordinates.

Preview uses the already-resized detector content. Recording keeps the native-frame lease until its worker produces the requested recording image. Workers reuse resize storage; small TensorRT outputs reuse CPU buffers. Release frame leases on success and failure. Ring exhaustion is a fault.

When recording resize produces an independent image, its native camera lease
can be released before IPC serialization. If the recording image still aliases
camera memory, hold that lease through publication. Tests verify exact pixels,
lease release ordering, and cleanup after a failed writer. The full physical
benchmark must establish whether this saves processing time under load.

## Detection

- **Current:** YOLO26n detection uses FP16 TensorRT and one or two camera images per call. Production `.engine` files load directly via `pipeline/runtime/tensorrt_graph.py:load_direct_tensorrt_yolo` with a lazy fallback `IExecutionContext` and `YoloCudaGraphs`—zero `ultralytics` or `matplotlib` import on the Jetson (`-593 MiB` engine parent RSS, `0.0` max abs diff vs Ultralytics); `ultralytics` stays a lazy fallback for `.pt` weights. Person rows pass the selected confidence and overlap filter before tracking. Native rows are `[x1,y1,x2,y2,confidence,class_id]`.
- **Why:** retain the selected detector while measuring the complete workload. A compact output avoids decoding the larger raw prediction head.
- **Measured cost:** after the Ultralytics 8.4.173 export fix, an earlier quiet Jetson check measured about 7 ms median total: about 1 ms preparation, 5.2 ms inference and 0.7 ms postprocess. This is historical quiet-load evidence, not the new full-load baseline.
- **Cross-batch overlap:** after the current model batch finishes, the engine may launch the existing detector CUDA graph for one already-dispatchable next camera pair while current-batch CPU publication/exposure work completes. The scheduler still chooses the newest pair at real dispatch; prefetched results are reused only when both slot/frame keys match exactly, otherwise the one pending result is finished, counted as waste and discarded. No second detector, extra frame queue, threshold, model input, or scheduler selection rule is introduced. The exact final loaded repeat reached about 27.43 FPS/camera in overload versus 25.89 for the matched control, with capture misses falling 92 -> 43, scheduler replacements 137 -> 102, zero recorder drops, and about 91% useful overload prefetches. Recognition fairness remains a separate monitored constraint rather than an FPS correction. See [detector prefetch evidence](../jetson/receipts/detector-cross-batch-prefetch-accepted-20261014.json).
- **Other attempts:** omitting `nms: false` selected raw output after the dependency update. Both detection and pose builders now pass it explicitly. Loading options cannot change an already-exported head.

An [earlier detector launch](../jetson/receipts/earlier-detector-prefetch-rejected-20261018.json)
after pose joined improved busy throughput in one screen but left overload
throughput and recognition queue age unimproved. Keep the existing launch point;
the extra shared-batch callback did not earn its complexity.

Compact output does not guarantee correct detection. Overlap filtering can remove duplicate rows, but a nested box alone does not prove whether two boxes describe one person or overlapping people. Use exact source-frame outputs to investigate misses or duplicate tracks.

## Tracking

The Kalman covariance override was rejected after a full matched comparison:
about 0.30 FPS/camera gained under overload did not justify maintaining different
upstream floating-point math. Keep the accepted TrackTrack implementation; see
[the review](../jetson/receipts/kalman-review-20261008.json).

- **Current:** TrackTrack owns physical track continuity. Only matched tracks are published. Lost tracks can recover until their configured timeout. Pose attaches landmarks; recognition attaches names. Neither creates another tracking system.
- **Why:** the fixed-input comparison favored missing an ambiguous observation over attaching an established ID to the wrong body. The selected thresholds live in `tracking/tracktrack.yaml`.
- **Measured cost:** the earlier exact-detector comparison covered 2,316 frames from 13 stress clips and 10 reviewed controls. The stress fragmentation/churn proxy was 9 at match threshold 0.675 versus 15 at 0.625. Controls had no ghost outputs. Tracker p95 was about 1.54 ms on the laptop. This is not Jetson cost or labeled IDF1.
- **Other attempts:** customized SFSORT reproduced a raw-ID swap during a symmetric crossing. Always-on body ReID reduced the excess-ID proxy from 9 to 7 and high-overlap duplicate frames from 105 to 85, with little coverage change. Its Jetson encoder cost was about 7/10.5/16.8/30.8 ms for 1/2/4/8 people. That evidence did not justify its continuous cost. Two spawned TrackTrack processes nearly halved isolated 30-person pair wall time (24.44 to 12.34 ms), but the complete device reached 98-99% CPU, used about 0.75 GiB more memory, slowed normal/busy/overload processing and dropped recording pairs; [the process-parallel trial](../jetson/receipts/tracktrack-parallelism-20261009.json) is rejected. An exact-order batched Kalman correction cut the isolated 30-track correction kernel from 2.42 to 0.58 ms on Jetson, but [the Python whole-tracker prototype](../jetson/receipts/tracktrack-kalman-batching-20261009.json) was slower on the 2,316-frame mixed-density replay and would duplicate upstream TrackTrack logic. A later short full-appliance diagnostic reduced busy/overload tracker CPU by about 9%/11% but improved throughput only about 0.59/0.24 FPS per camera, so it is not integrated. A smaller OpenCV-LU Kalman seam kept measured tracker outputs exact but improved isolated dense Jetson tracker CPU by only about 4%; it is also rejected. Relaxed lost-track rebind remains off.
- **Native TrackTrack accepted:** the selected motion-only TrackTrack update core runs in a same-process C++17 library built through the shared hash-addressed `pipeline/runtime/native_build.py` helper behind one `ctypes` call per camera update (no live `scipy` dependency; Passage `TrackPair` uses an exact in-repo Hungarian solver). It matched all `2,316` frozen detector-row frames exactly on Windows and Jetson, cutting 30-person tracker CPU from `11.48` to `0.22 ms` (~`52x`). Tracking is sub-millisecond (`~0.38 / 0.46 ms` p50 busy/overload), so do not add A/B tracker parallelism. See [the acceptance receipt](../jetson/receipts/tracktrack-native-20261009.json) and [the feasibility research](../jetson/receipts/tracktrack-native-feasibility-20261009.json).

Recognition acquires an unknown track's identity, then rechecks confirmed tracks
at the source-time interval described below. Ordinary continuity retains the name
between checks. Both acquisition and rechecks can feed anonymous face collection;
there is no per-frame recognition loop for confirmed tracks.

The native tracker exports match cost, competing row/column margin and mutual
nearest status from the original association matrix. Iterative removal of rivals
must not make a later match appear unambiguous. Existing recognition logic uses
these fields to defer collection and start a new evidence epoch after ambiguous
continuity; assignments and tracked/lost ordering are unchanged. The October 21
Jetson replay of 1,798 recorded frames kept those outputs exact and added about
0.01 ms median per update. Its receipt is in `tracking/output`; recorded cadence
does not reproduce every live association or establish physical identity accuracy.

Fixed cameras do not need global motion compensation. Offline tracker comparisons stay in `tracking/benchmark`; the live factory does not import them. Reusable copied source clips live in `benchmark/data`, while generated caches, reports and review sheets live in `benchmark/output`. Replay identical detector rows when comparing trackers.

A confirmed name follows its physical track ID, including short lost states. Missing faces or turning away do not clear it. A real ID swap can carry a name to the wrong person. Recognition retention does not prove tracking accuracy.

## Pose

Health reports pose model-call time, excluding idle updates and detector result
decoding. Call counts distinguish a quiet interval from a cheaper model call.
Pose runs for camera images with person detections and ready enrollment images;
turning off the preview's Pose overlay does not disable inference.
There are no detector-spacing, pose-schedule or confirmation switches. Their
only accepted values described the fixed path and added config work.

- **Current:** YOLO26n-pose uses FP16 TensorRT on whole-camera tensors. Pose boxes associate landmarks with existing tracks. They do not replace detector boxes, create IDs or appear as another person box. Ready enrollment images can share a call, up to four total images. For camera-only calls, detector completion now launches the pose CUDA graph immediately from the detections-ready callback; the existing pose worker owns graph completion, output copy and decode while same-frame TrackTrack runs on CPU. Enrollment keeps its worker-side preparation because those uploads are useful overlap.
- **Why:** sharing the detector tensor removes another camera preparation path, and launching pose before the worker handoff removes a measured GPU-idle gap without adding a frame of delay or changing model inputs. Pose and TrackTrack still both finish before recognition and publication.
- **Measured cost:** [same-frame overlap evidence](../jetson/receipts/same-frame-tracker-pose-overlap-20261007.json) records the original accepted overlap. The later [pose-prelaunch acceptance](../jetson/receipts/pose-prelaunch-accepted-20261013.json) keeps that design but moves the camera-only CUDA-graph launch earlier. Against the accepted recorder baseline, the matched seven-phase run kept normal/busy processing effectively flat or better at 29.99/29.07 FPS per camera and raised overload 22.13 -> 23.07 FPS (+4.23%). Overload pose wall fell 9.79 -> 7.11 ms and tracking+pose 31.06 -> 27.69 ms; all 176 enrollment images completed, event recording reached 14.73 FPS with zero drops, and all eight recording sessions sealed. [Pose matching](../jetson/receipts/benchmark-pose-matching-20261007.json) still owns the separate box-association optimization.
- **Other attempts:** omitting the compact-head export option disabled CUDA graphs and left startup batch costs empty. The selected engine was rebuilt. A supported path without CUDA graphs now also measures startup costs, so enrollment does not depend on graph support alone.

Brief landmark caching follows the selected config. The engine admits enrollment images using measured pose cost and a recent CPU reserve. Empty scenes still update that reserve; an old busy-scene estimate must not block future work indefinitely.

Scoring only IoU-eligible pose associations kept 800 randomized outputs exact,
but extra indexing slowed small scenes and fully overlapping boxes. Sparse B30
saved only about 0.038 ms per camera. Keep the existing matrix path; see the
[rejected CPU trials](../jetson/receipts/remaining-cpu-rejected-20261018.json).

One NumPy conversion produces immutable Python landmark tuples. The [conversion check](../jetson/receipts/benchmark-keypoint-tuples-20261008.json) preserved 804 exact and source-ownership cases, reducing isolated Jetson process CPU from 15.30 to 4.23 microseconds. The complete workload passed with unchanged settings and no established throughput gain.

## Face crops

- **Current:** pose landmarks locate native face pixels and produce an aligned 112x112 crop. Native eye spacing, landmark confidence, frontal geometry and valid alignment decide whether a live crop is usable. A resized crop cannot create missing detail.
- **Deferred alignment:** copy the full inverse-warp footprint of the 112x112 input, including interpolation neighbors. The smaller landmark box remains a view for diagnostics; it is not the alignment footprint. The October 15 correction removed artificial black borders (7,842/12,544 pixels in the controlled reproduction) and made direct and deferred consumers use the same crop owner. Keep original measured eye/nose points separate from inferred landmarks; inferred points cannot establish head-view coverage.
- **Why:** use one geometry path for live recognition and guided enrollment. Image measurements describe recognition evidence; anonymous collection applies the stricter capture policy below before retaining it for future enrollment.
- **Measured cost:** [face geometry evidence](../jetson/receipts/benchmark-face-geometry-20261007.json) preserves 2,400 exact-output comparisons. Removing repeated point copies and normalization reduced isolated Jetson CPU time from about 0.252 to 0.210 ms/call. The complete workload finished all requested work; small FPS differences do not establish a throughput gain. The benchmark traces crop calls, rejection counts and CPU time separately from pose inference.
- **Geometry implementation:** live batches of four or more eligible tracks use the qualified C++/OpenCV batch with the default geometry model. Smaller batches, enrollment, custom landmark calibration, unsupported inputs and unavailable native libraries use the scalar OpenCV path. Both preserve boxes, scores, landmarks, transforms and rejection reasons. Startup builds/loads the source-hashed helper before camera processing.
- **Dense-load evidence:** the [matched native geometry check](../jetson/receipts/native-pose-geometry-dense-acceptance-20261012.json) improved short-screen busy/overload rates from about 27.01/18.61 to 28.73/22.09 FPS per camera. Overload model-batch caller CPU fell from 18.63 to 11.93 ms. It also beat the simpler scalar batching alternative. The earlier implementation did not earn its cost; this restricted dense path did.
- **Native batch ownership:** valid dense geometries keep views into the native result arrays until queue admission instead of copying source landmarks, predicted landmarks and transforms for every candidate. Accepted work then owns only its 5x2 landmarks plus the already-required translated transform. The exact Jetson probe kept every geometry field/rejection equal and reduced native B20/13 mean CPU from about 0.622 to 0.585 ms and B30/30 from 1.154 to 1.064 ms. This is a small leaf CPU/allocation reduction with no whole-appliance FPS claim; see [native view reuse](../jetson/receipts/native-pose-geometry-view-reuse-20261014.json).
- **Native input batching:** one float32 conversion prepares the three selected landmarks for the complete batch. Mixed or unsupported point widths retain scalar fallback. [Exact batch-input evidence](../jetson/receipts/native-face-input-batch-20261018.json) preserves 3,920 track comparisons and reduced isolated B30 caller CPU from 0.811 to 0.745 ms with fewer arrays; this is not a standalone FPS gain.
- **Candidate and rejection are different:** a traced `face_crop` call means one track was *checked*, not that one aligned face or embedding was produced. In the 30-person synthetic overload, ten tracks per camera have zero nose/eye confidence. The same existing three-point confidence gate now rejects those tracks before allocating landmarks or fitting geometry; qualifying results are unchanged, and good tracks are still evaluated every processed frame. The selected three-point-only tuple conversion preserved 1,000 randomized geometry outputs and reduced per-attempt CPU; the complete `face-landmark-selection-20261008` Jetson run finished 96/96 enrollment images, all recording/viewer work, and showed only a small, non-decisive FPS gain. Keep cheap checks before expensive operations, not new frame cadence rules.
- **Latest qualified result:** `face-gate-20261008` preserved all requested work and reduced overload check wall time from 0.426 to 0.376 ms (with processed FPS effectively unchanged at 6.82). OpenCV's three-point solver then removed its unneeded refinement iterations; 300 face landmarks, boxes and aligned pixel crops matched exactly on Jetson. The complete `face-affine-refine-recheck-20261008` run preserved all work, recorded 1,007 pairs without drops, completed 96/96 enrollments and reached 7.02 overloaded processed FPS per camera. This is a small speed gain, not proof of the 30-FPS target. The initial affine run failed a remote test-client shutdown check and was not counted; its separate evidence stays on the device.
- **Other attempts:** SCRFD, hybrid recovery and separate scene face detectors are retired. Existing embedding namespace strings retain their old spelling so saved vectors remain readable; those strings do not select a detector.

Native crop diagnostics share one histogram and use compact exact Laplacian
pixels. Decimal-boundary fallback preserves published values. The same Jetson
comparison measured 0.587 to 0.216 ms at 112x112 and 0.976 to 0.360 ms at 192x192.
These are isolated CPU costs, not added FPS. Full-workload rates still miss 30 FPS.

Enrollment permits its profile capture sweep and uses validated browser MediaPipe metadata for head-angle labels. Inferred mouth points from a three-landmark crop cannot independently validate those angles. Enrollment ranks valid samples without a lighting or blur rejection floor.

## PAD and identity

- **Current:** MiniFASNetV2 PAD checks selected crops before AdaFace identity matching. Threshold, runner-up separation and repeated strong matches confirm a new identity. Confirmed tracks keep their name through ordinary TrackTrack continuity, then request a source-timed face recheck every six seconds. A strong matching face reinforces the lock; a strong contradictory identity revokes it and returns the track to unknown. A single recheck never relabels a track directly.
- **PAD runtime:** the cached TensorRT context/binding path remains selected. A per-batch CUDA-graph trial roughly halved caller CPU for individual PAD calls, but PAD's loaded duty cycle made that only about 0.13% of one core across the busy phase and did not establish a throughput gain. The extra graph/context lifetime is not retained; see [PAD CUDA-graph evidence](../jetson/receipts/pad-cudagraph-20261012.json).
- **Why:** tracker continuity avoids redundant recognition on every frame, while sparse re-verification can still catch an ID switch. Every recheck uses fresh PAD and face evidence; a new tracker ID never inherits identity by spatial proximity.
- **Confirmation:** a strong, separated match to another identity clears pending confirmation votes. Weak or ambiguous matches add no vote. Locked identity rechecks keep their existing contradiction/reverification behavior.
- **Measured cost:** [AdaFace batch measurements](../jetson/receipts/adaface-batching-20261007.json) compare one to four faces at 612 MHz. Startup measures the device budget. [Attendance and recognition evidence](../jetson/receipts/attendance-recognition-20261005.json) records historical pixel sampling and its accuracy limits. PAD accuracy still needs labeled truth.
- **Output ownership:** AdaFace returns fresh CPU tensors through blocking copies; these finish its GPU stream without a second wait. The [device check](../jetson/receipts/adaface-output-wait-20261011.json) preserved exact outputs at batches 1/2/4. The isolated saving was about 0.01 ms per call, with no established pipeline FPS gain. PAD still waits for its asynchronous output copy.
- **Input ownership:** AdaFace now builds its final contiguous uint8 BCHW batch directly from aligned BGR crops in the checkpoint color order instead of first stacking BGR and then copying the full batch again for RGB. The [Jetson check](../jetson/receipts/adaface-input-prep-20261012.json) preserved exact TensorRT inputs, embeddings and norms at batches 1/2/4. Loaded face-ID thread CPU fell about 20% in busy/overload screens while recognition completions were maintained or improved; busy FPS was not a repeatable gain.
- **Automatic face collection:** `face_gallery.mode=capture` retains one bounded anonymous collection for everyone, including accepted and near-matching enrolled people, in `data/runtime/candidate_faces.sqlite3`. It reuses exact aligned face PNGs and their native AdaFace embeddings. The first two source faces in a recognition epoch remain fixed; later faces must agree with both, then fill or improve an observed view. The selected policy permits five retained faces per encounter, with at least 0.35 source seconds between admissions. Named recognition scores do not control collection or grouping. A confirmed track continues fresh PAD/face checks at the existing collection interval until useful center, left and right views are complete or the per-encounter cap is reached, then returns to ordinary six-second rechecks. The store owns that progress; rejected or old-epoch samples cannot finish it, and deleted encounters or exhausted protected capacity do not request extra checks. A new epoch requests its own initial samples. This can add bounded-rate resident model work for known visitors, without another model owner or queue.
- **Other attempts:** PAD shadow routes and separate calibration/cache helpers are retired. Fixed time allowances cannot replace measured device costs.

Cleared faces get the next identity slot before another PAD sample. Live identity uses at most two ready faces per call; enrollment can use up to four when time permits. The AdaFace owner sets the measured four-crop Jetson limit. Fresh PAD and identity work uses measured slack; after 0.5 seconds without progress, overdue PAD can use the already-qualified MiniFAS B2 path when two faces are ready instead of forcing B1. On the deterministic Oct 14 full run this raised overload PAD completions from 52 to 82 while oldest recognition-queue mean/p95 fell from about 5.42/8.48 s to 4.26/6.99 s; processed FPS moved 23.27 to 23.19 and recording drops stayed zero. The change is selected for freshness, not throughput. A larger async PAD-prelaunch trial was rejected because its small overlap gain worsened those queue tails. Evidence: [overdue PAD B2](../jetson/receipts/pad-overdue-b2-accepted-20261014.json) and [PAD prelaunch rejection](../jetson/receipts/pad-prelaunch-rejected-20261014.json).

Live face harvesting is two-phase. Pose geometry and candidate score are computed before pixel materialization; the existing per-stream pending-face queue then decides whether a track can be admitted or whether it improves the same-track candidate. Only an admitted/replacing candidate copies the source ROI and prepares PAD pixels. Full queues, fairness rotation, PAD/AdaFace policy and crop materialization are unchanged. This removes work that the queue would immediately discard rather than reducing recognition eligibility. On the matched `lazy-harvest-*-v7-20261010` Jetson pair, overload recognition preparation fell from about 20.6 to 13.2 ms and processed throughput rose from about 11.0 to 12.7 FPS per camera; the candidate had zero recording drops versus one in the reference. The short pair did not complete loaded enrollment and does not establish the 30-FPS target.

Within one track's queue slot, a frontal opportunity that meets the existing
native size/eye-span/confidence floors outranks a larger side view. Other pairs
retain geometric size/confidence order; PAD-approved evidence has priority over
ambiguous evidence. This is selection before pixel metering, not a new admission
gate or a calibrated 3D pose. Final image quality, PAD and identity checks remain
required. Different tracks keep their first-come slots and existing service order.

The seven-phase Jetson run `20261010T021730.066298Z` completed coverage and restored services with 1,208 recording pairs written, zero dropped, and OC3 unchanged at 82. Processed busy/overload rates were 20.78/13.39 FPS per camera; neither establishes a gain against an unmatched earlier run. In overload, 120 tracks were eligible, 94 admitted, 56 completed PAD and 55 completed identity work. These are recognition-service counters, not identity accuracy. Detector wall mean was 19.50/24.32 ms and preview-overlay mean 6.75/14.89 ms in busy/overload (overlapping stage timings, not additive). Prioritize matched loaded evidence over microbenchmarks; do not weaken queue policy, cadence, or visual output to raise reported FPS.

Enrollment uses the same bounded-progress rule. A request that has made no progress for 0.5 seconds gets one item before pending live faces, then successful work restarts the delay. Continuous face work must not block enrollment forever.

A face identity has one local owner. An enrollment revision clears stale match evidence. This rule does not improve physical tracking. Record candidate scores, margins, PAD scores, crop source frames and decision reasons; a visible face alone does not prove accepted identity.

### Candidate review and promotion

[current-plan.md](../current-plan.md) owns the four person states, product contract, and current frozen-v4 status. Web enrollment stays outside this loop; human review labels are evaluation truth only and never route live identities.

- **Capture & quality gate**: `CandidateFaceStore.record_candidate` packs exact aligned face pixels, native embeddings, source/run/track epochs, landmarks, and quality metrics for both live inference and replay. `recognition/candidate_profiles.py:sample_quality` enforces capture floors on the inner face region (rows `44:96`, cols `32:80`): both left and right halves must pass sharpness and lighting bounds. Admission, grouping, review readiness, and naming share this eligibility gate; `health.face_gallery.quality_rejections` counts defect reasons without storing rejected pixels. Pending face ranking prioritizes missing `center`/`left`/`right` views once `"center"` is covered (`needed_capture_views`), `burst_interval_seconds` (`0.10 s`) shortens spacing only for the first two crops or a newly unseen view, unseen views can replace redundant duplicate views in `saved[2:]` at `max_captures_per_encounter`, and context scene JPEGs encode at quality `80`.
- **Frozen-v5 lifecycle**: `recognition/staged_half_candidate_v5.json` is the active shadow/lifecycle contract (`v4`/`v3`/`v2`/`v1` remain available via `--candidate` for provenance). Locking a provisional profile preserves its immutable founding references (`preserve_founding_on_lock: true`) and enriches locked profiles with at most one supporting reference per view (`center`/`left`/`right`) only when direct cosine to the founding roots is `>= 0.54` on `lock_half` or strict `clear_half_match`. Both locked half profiles and full-enrolled profiles support two-strong-crop consensus rescue (`>= 0.60` best, `>= 0.54` each, `0.06` rival margin). A registry change invalidates and rebuilds anonymous state so newly named full identities supersede their old half profile. Half IDs never enter attendance or live track display.
- **Retention & durability**: The background writer reuses prepared vectors/quality when embedding bytes, quality JSON, and face box are unchanged. Retention protects state-defining roots and reviewed evidence first, retiring oldest unreviewed single-encounter provisional profiles before dropping new captures.
- **Evaluation & freeze commands**:
  - Shadow/lifecycle replay: `python -m pipeline.recognition.staged_half_eval` (routes all retained captures against the frozen enrollment registry before optional truth scoring; read-only).
  - Freeze native Jetson window: `python -m pipeline.recognition.freeze_half_sample --start <ISO+offset> --end <ISO+offset> --output <new-dir>` (read-only consistent SQLite backup + point-in-time registry/status hashes).
  - Offline gallery comparison & registry holdout: `python -m pipeline.recognition.pilot_gallery_eval compare ...` and `registry data/runtime/enrollment_registry.json`.
- **Receipts**: [capture quality audit](../jetson/receipts/face-capture-quality-20261016.json) and [October 15 pilot receipt](../jetson/receipts/face-profile-pilot-20261015.json).

## Enrollment

Published enrollment keeps the uploaded source images and processing derivatives.
Completion requires verified source media; there is no automatic purge setting
or cleanup callback after publication. Bucket lifecycle rules must retain the
`enrollment/` prefix too: the October 16 investigation found and disabled a
one-day deletion rule that conflicted with application retention. Seven exact
originals were restored; 35 originals and their derivatives remain unavailable.
Keep their existing embeddings and historical provenance; new captures cannot
replace missing historical bytes under the old hashes.

**October 30 student UX decision:** New guided phone enrollment requires
an automatically captured neutral frontal image plus chin-up, moderate left,
and moderate right images (four total). The three visible progress dots mean
up/left/right, not front/left/right. The worker derives center, left, right
and global templates from those sources and recognizes both older three-view
and seven-view sessions when finishing legacy uploads. No
weaker recognition thresholds or changes to old identity records are implied.
See [Enrollment](../ui/enrollment/enrollment.md#student-flow)
for the movement-first rationale, evidence limits and private local benchmark.

- **Current:** guided enrollment prepares images and finishes crop geometry on its worker. Close-up selfies with no detected body use the packaged CPU YuNet detector and five observed face landmarks; zero/multiple faces fail. Multiple detected people still fail. The engine services its one pending GPU request between camera batches using resident pose and AdaFace models. Requests can finish across smaller calls. Identity templates save through the existing registry. The [phone alignment check](../jetson/receipts/phone-enrollment-20261031.json) covers seven retained sources and their 720px derivatives; it does not establish loaded capacity or recognition accuracy.
- **Trace ownership:** the benchmark trace child observes enrollment queue admission, partial claims and request terminals through a disabled-by-default queue observer. Normal production admission and scheduling are unchanged. Each bounded benchmark enrollment request has an ID that is carried by its pose/AdaFace GPU jobs and model-call rows. Its terminal request row is emitted after the local registry save returns, so produced work is distinct from committed embeddings. This does not establish per-image identity accuracy or cloud enrollment transport.
- **Why:** reuse models and preparation rather than opening a second GPU process. Keep CPU-only preparation off the camera inference thread.
- **Measured cost:** both [fixed reference runs](../jetson/receipts/benchmark-repeat-20261007.json) and the pose-matching candidate completed all 96 requested images, including combined face phases, with no crop rejections or timeouts. The candidate processed about 17.8 normal, 11.0 busy and 6.0 overload FPS per camera. Enrollment completion does not establish the loaded 30-FPS target.
- **Other attempts:** earlier runs found missing pose startup costs, a CPU reserve that stayed at its busy-scene value and enrollment blocked by continuous live faces. Startup costs, reserve updates and one-item fairness now address those causes. Short phases can still end before enrollment finishes; preserve that result rather than counting a later completion in the earlier phase.

After 0.5 seconds without progress, enrollment gets one bounded item before pending live faces even if a camera pair is ready. Each completed item restarts the delay. The device benchmark must check completed enrollment and camera freshness together.

Convex subscriptions use the async Python iterator. Its synchronous iterator can hold the GIL while waiting and stop inference. Local synthetic enrollment does not measure cloud download, claims or subscription transport.

## Passage

- **Current:** Passage consumes anonymous observations in a bounded worker and emits crossing predictions. It adds no camera or vision model owner.
- **Why:** crossing classification has its own training and review needs; it must not block current camera work.
- **Measured cost:** its worker status reports lag, queue drops and model identity. The device benchmark measures its simultaneous load. Accuracy replay is a separate job.
- **Real replay:** fixed recording windows apply anonymous tracks, lifecycle and source times through the same production batch application and Passage runtime. Saved pairs run synchronously; live queue drops are excluded. Review scores cover complete labeled intervals only; empty initial history and clipped endings limit interpretation.
- **Other attempts:** see [Passage](passage/passage.md) for model decisions, tested alternatives and open questions. Train and calibrate on synthetic data only; real recordings are review and evaluation evidence.

Names stay out of model features and Passage settlement. After a crossing is
confirmed, the engine may attach an accepted face identity only from the exact
camera-local endpoint track that supplied that crossing's causal support. One
named endpoint is sufficient when the other camera has no usable identity; two
named endpoints must agree. A nearby person on another track never names the
crossing. This post-decision join changes attendance classification, not Passage
scores, thresholds, direction or event count.

## Attendance and presence

- **Current:** `status.presence` describes usable inside vision now. Attendance
  truth is a confirmed Passage crossing with a known student identity, automatic
  or operator-corrected. The journal persists those named crossings. Accepted
  face sightings remain saved evidence and can be opened in the dashboard, but
  a sighting by itself does not increment attendance or the calendar. Recording
  sidecars preserve exact-frame evidence.
- **Why:** keep current occupancy, historical identity and anonymous crossings distinct. Unavailable vision is unknown, not an empty room.
- **Measured cost:** the benchmark runs real local journal writes and API queries with isolated synthetic identities. It does not measure cloud transport.
- **Other attempts:** archived shadow predictions remain research evidence and do not enter attendance totals. Historical named `entered` journal records remain supported.

Journal crossings take precedence. Recording evidence can fill missing facts
but cannot replace a journal timestamp for the same fact. Sightings are merged
as supporting evidence, not attendance truth. Dashboard clients display that
resolved stream rather than applying another merge rule. A person recognized
while leaving may have entered earlier; a late sighting cannot establish that
arrival time. Missing retained footage remains unknown.

Unnamed attendance is activity evidence, not a person identity. Review-summary
intervals are written per physical recorder file, but the recording library
coalesces same-camera intervals across file rotations and short lulls into
logical activity periods. Thirty seconds without unnamed evidence starts a new
period. This absorbs storage boundaries and detector/tracker churn without
claiming that two adjacent unnamed observations belong to the same physical
person. Different cameras are never joined.

## Recording and telemetry

Writer shutdown is independent of frame-queue capacity. A stop request persists
through a caller timeout, drains accepted pairs and blocks further submissions.
Automatic recording retains a draining writer and its session metadata until
closure succeeds; it must not start another writer behind a timed-out one.
The October 27 fix removed an abandoned encoder pair while the engine stayed
running. Its exact interrupted-session files were preserved before recovery in
`recording/output/stop-timeout-20261027`. This does not resolve arbitrary storage
stalls or establish loaded capacity. The recorder's 64-task ceiling includes
FFmpeg control threads in addition to its single codec thread.

A separate recorder reads paired IPC, encodes one MPEG-4 video per camera and
saves exact-frame metadata. Its policy comes from the production config through
the same reader used by startup and device checks. Incompatible transient IPC
fails closed and is recreated when its owner restarts.

The publisher uses MessagePack v2 and batches dense box projection while
preserving exact saved observations. See the [IPC measurement](../jetson/receipts/recording-msgpack-ipc-20261012.json)
and [dense-box verification](../jetson/receipts/recorder-dense-box-projection-20261030.json).
It primes one paired source request up to one camera frame before each anchored
acquisition deadline and retains the token until served. Expired replies trigger
a fresh request. [Source-request measurements](../jetson/receipts/recorder-prerequest-accepted-20261013.json)
are historical; current written cadence, gaps, drops and stop reasons must remain
visible. Target FPS does not prove saved FPS.

Direct writes into recording IPC and a VIC-only conversion path are rejected:
neither earned another buffer or conversion owner. See the [direct-IPC trial](../jetson/receipts/recording-direct-ipc-rejected-20261013.json)
and [VIC upper bound](../jetson/receipts/recording-vic-upper-bound-20261012.json).

The recorder acquires paired clean frames at up to 15 FPS into one bounded
five-second RAM window. Paired bottom contact within two source seconds keeps
that lookback at full rate. The window budgets two seconds for approach, two
for pairing and one for status delivery. It protects the final approach that
was still at 2 FPS in reviewed exits. The engine remembers processed contact
times. The recorder uses them as an acquisition hint.

After that short decision delay, one writer saves background at 2 FPS or events
at 15 FPS, in 60-second files with post-roll. Frames are encoded once; there is
no continuous high-rate disk copy followed by transcoding. Full-rate saving
reuses every acquired pair rather than sampling it a second time. Source clocks
remain authoritative despite delayed writing. An earlier background file can
still be linked as wider context, without copying its pixels. Inside darkness
uses a cached placeholder while outside footage continues.

At 960x540 the buffer holds at most 77 pairs (about 228 MiB of pixels, plus
metadata and the writer queue). Normal shutdown drains it with a bounded writer
wait. On an engine outage, drain already acquired pairs if the previous health
decision and current disk space permit. Resource suspension releases the
buffer and counts discarded pairs. The newest RAM window is vulnerable to a
recorder crash. Independent audits use the same writer and their own schedule.
Native face capture keeps its own source pixels and cadence.
The [lead-up receipt](../jetson/receipts/recording-lead-up-20261107.json) links
the reviewed timing examples and the loaded writer check.
The [matched compute check](../jetson/receipts/recording-lookback-cost-20261108.json)
found about 90–95 MiB of extra quiet recorder memory with both horizons peaking
near 448 MiB under load. The two five-second runs bracketed the three-second
control on busy and overload throughput. Keep the existing raw snapshots.

The recorder uses idle CPU/I/O scheduling and software FFmpeg 7 MPEG-4 Q3.
This Jetson has no usable hardware encoder. x264 used about 3.6 times the storage
for about 12% encoder CPU savings; keep Q3. Raising priority did not earn a
whole-device gain. See the [resource trials](../jetson/receipts/recording-resource-policy-20261011.json).
Both source availability and encoder backpressure limit cadence; an empty queue
does not rule out a blocked encoder pipe. Shutdown sends EOF to both encoders
before waiting, with each deadline measured from EOF. See the [I/O evidence](../jetson/receipts/recorder-io-attribution-20261012.json).

One bounded durability worker handles blocking `fsync` after the writer flushes
its one-second checkpoint. Only one checkpoint may be pending; failures fail
the session, and stop waits for completion. See the [durability measurement](../jetson/receipts/recorder-durability-overlap-accepted-20261014.json).

Low-rate background (`2 FPS`) helps diagnose missed triggers. Both paired bottom contact within two source seconds (`paired_bottom_contact`) and any newly confirmed Passage event in `status["passage"]["events"]` (`passage_confirmed`) trigger `15 FPS` event recording and drain the 5-second lookback buffer. Scheduled validation audits are disabled in production (`validation_audit_duration_seconds: 0`) so Jetson CPU and NVMe focus on real entries/exits and enrolled people. See [Passage](passage/passage.md).

A candidate face that queues into the native gallery also keeps one bounded
high-rate **background** window for that tracker epoch, using the same
five-second lookback and three seconds after the recorder observes the queue
admission. Queue admission requires live PAD, capture-quality eligibility
and unambiguous track association. Recognition latches that queued source
frame/epoch across later rejected crops and copies it into the existing bounded
recent-retirement record, so the recorder's 250 ms status poll cannot miss the
trigger merely because a later quality/PAD decision overwrote `face_capture` or
the tracker retired. This is review evidence only. It does not create an event
group, change Passage rules, route identity, or turn a tracker ID into permanent
identity. The high-rate background manifest records
`sampling_reasons: ["useful_face_capture"]`; if a real paired Passage follows,
the existing pre-roll linkage can still promote that segment to event context.
Repeated queued faces in the same tracker epoch do not extend the window.

The trigger is deliberately narrower than one-sided bottom contact or generic
recognition activity. In the Oct 30-Nov 4 retained archive, 819 background
sessions already showed one-sided bottom contact, and 1,640 distinct background
tracker epochs showed some face-recognition work. By contrast, only 88 tracker
epochs exposed a PAD-live, capture-quality-eligible face in retained background
metadata. Their +/-3-second windows merge to about 8.56 minutes across those
days. The November 5 incremental review exposed the limitation of reading only
the latest transient decision: 64 review encounters produced only six 15 FPS
recording contexts, with five carrying the useful-face reason, because a queued
capture could disappear from status before the next poll. The durable
queued-source latch fixes that observation race without broadening the trigger.
Historical 2 FPS metadata remains an incomplete opportunity count, so the
earlier volume estimate is not a runtime-recall measurement.
See [the recording evidence receipt](../jetson/receipts/recording-useful-face-evidence-20261105.json).

Retention protects active sessions, valid review leases and source footage with saved labels, deferred cases, retractions or frozen truth. It reads the canonical saved review rather than maintaining another list. Empty review drafts do not pin footage; unreadable saved state stays protected until repaired. Retention status reports saved-review bytes/count. Never clear labels or source pixels just to make a benchmark fit.

Treat recent footage as one logical DVR, not as background/event files. All footage—including empty background—stays uncut for the 48-hour security/review window (`continuous_review_seconds` and `empty_background_max_age_seconds` = `48h`); after 48 hours, unreviewed empty background sessions (`has_people == False`, no passage/known/useful-face evidence) auto-expire so empty corridors never clog the disk. When disk approaches the 24-GiB floor (+ 3-GiB working room), unprotected sessions evict in strict semantic priority: empty background (0), background with people (1), context (2), event (3), recognized sighting / `useful_face_capture` half-enrollment evidence (4), anonymous Passage (5), then enrolled Passage (6, including sessions with both `passage_events` and `known_presence`). Saved review labels are never auto-deleted. Stop acquisition when room cannot be recovered safely.

The archive lives at `pipeline/recording/data`. The recorder, dashboard, attendance recovery and Passage review share that owner path, and normal Jetson sync protects it from deletion. Each session contains:

- `manifest.json`: session summary, selected settings and source/model records.
- `timing.jsonl`: wall time, source time and media frame alignment.
- `samples.jsonl.gz` (written as `samples.jsonl`, compacted by `DualPreviewRecorder._compact_sample_tracks`, and atomically gzip-compressed immediately on session close by the background retention worker): saved detector, tracker, pose, PAD and identity observations.
- Paired camera videos: pixels.

Do not add another recording database or reconstruct time from filenames when source timing exists. Do not copy current settings into old missing metadata. Attendance persists independently of footage deletion. Catalog and calendar caches are derived data.

Fragmented MP4 commits about one second at a time. Interrupted-session recovery keeps only the prefix present in both videos, samples and timing. A final unfinished fragment can be lost. Exact frame review uses the timing index; approximate encoded-video seeking must not replace it silently.

`recording/timing.py` owns parsed timing and sample lookup. Review backfill and attendance recovery build one sample-time lookup per file, then use it for each saved sample. The viewer caches that index using file size and modification time. Seeking still uses the nearest source observation, with encoded order breaking ties and unsaved video tails excluded.

Paired recording frames retain capture timestamps, dispatch IDs and measured
camera skew. A shared dispatch is not hardware-synchronized exposure. Transfers
keep these source records unchanged; laptop download time is not capture time.
Playback and Passage review use the same timing reader. Neither browser arrival
order nor encoded FPS replaces source timing.

The Jetson owns recorded wall time. Keep its `Asia/Phnom_Penh` timezone and operating-system NTP. Attendance and recording day boundaries are explicitly the campus day at UTC+07:00, so Python, SQLite queries and browsers in other timezones resolve the same date. Monotonic source timing preserves media order across clock corrections. Attendance opens footage only when its exact timestamp remains covered; a nearby clip is not a substitute.

`attendance/store.py:read_attendance_day` owns the resolved day query. It reads journal and recording evidence and applies journal precedence without resolving optional footage for every observation. A missing archive does not erase journal history; incomplete or unavailable sources remain explicit.

`attendance/store.py:read_attendance_journal_day` owns the cheaper primary-
evidence view for read-only stakeholder traffic. It reads the indexed SQLite
journal and confirmed manual corrections only; it deliberately does not scan the
recording archive. Both dashboard profiles resolve one exact retained recording
only when a viewer opens that moment, so ordinary attendance page loads cannot
turn into archive-wide footage-link work.

The recording day catalog and attendance calendar reuse cached manifests on
ordinary dashboard polls. Once per minute, when requested, they recheck file
fingerprints so separate review-summary backfills cannot remain stale forever.
Library-owned operator corrections still invalidate caches immediately.

Recording review summaries do not maintain a second generic unknown-track
attendance projection. The Unnamed attendance view contains only confirmed
Passage crossings that still have no identity after automatic endpoint
resolution and operator corrections. The recording library deduplicates the
same stable Passage event across background/context/event copies and links the
best retained footage. The dashboard recording calendar uses unioned saved
coverage seconds from the same manifest index; overlapping retention classes
are not double-counted.

Manual passage identity corrections also belong to the attendance journal. The recording browser writes one correction keyed by the stable passage event ID and applies it when reading recording or attendance evidence. A confirmed correction keeps enough passage facts to remain useful after footage retention removes the clip. Unconfirmed passages stay review-only and do not become attendance. Recording manifests keep the original automatic evidence; new operator edits are not copied across event/context manifests.

The [storage measurement](../jetson/receipts/recording-storage-20261008.json) found about 165 GiB of closed recordings, 93% video. Retained background from the prior 24 hours occupied about 22 GiB. Historical background averaged about 20.8 MiB per recorded minute and events 83.3 MiB/minute; these mixed-scene retained figures are not a live write-rate guarantee. Measure encoder cost and useful visual detail before reducing coverage or adding quotas. Metadata-only cleanup cannot address the main cost. Keep enough working space above the reserve for a complete benchmark; duplicate cleanup is temporary relief.

[Codec trials](../jetson/receipts/recording-codec-20261008.json) use the production fragmented writer. H.264 ultrafast CRF28 reduced isolated current-size event encoding CPU about 16%, with about equal paired bytes and lower pixel PSNR. Both codecs recovered matching camera/sample/timing prefixes at 2 and 15 FPS; H.264 lost more unfinished frames in the 2-FPS check. Small-person regions had more pixel error. Keep MPEG-4 Q3; these re-encoded samples do not establish native quality or whole-device gains. Two complete source sessions are SHA-256 verified on the laptop under `recording/data`; the receipt owns their hashes. Preserve these reference inputs.

The recorder checks current free space with each status poll. Below the 24-GiB floor, recording pauses. One selected 3-GiB working allowance puts the early cleanup trigger at 25.5 GiB and the refill target at 27 GiB. Cleanup uses the existing worker and evidence order; unreadable free space stops deletion. Valid review claims are checked again before deletion, and recent research audits yield only below the hard floor. A measured 15.5-minute background window wrote about 24.4 MiB/minute; this is one quiet low-light scene, not a peak guarantee. See [working-space evidence](../jetson/receipts/recording-working-space-20261008.json). This allowance provides about an hour at that rate before early cleanup, while cleanup took about five seconds. Watch noisier or continuous-event scenes; refill failures and protected data remain visible rather than being silently discarded.

The [longer event check](../jetson/receipts/recording-long-load-20261008.json) completed 100 enrollment images and 2,526 saved pairs, with zero drops or failed sessions and restored services. All nine sessions decoded with matching camera, sample, timing and manifest counts. Minimum sampled free space was 26.97 GiB. Peak synthetic event writing was about 234 MiB per wall minute; half the working allowance lasts about 6.6 minutes at that observed rate. Current disk checks wake cleanup before the floor. Keep the allowance and useful event detail; five minutes of synthetic load cannot establish a maximum rate. The first check exposed a shutdown encoder fault, now fixed through the recorder service settings. Its raw evidence is retained and its rebuilt report identifies the failure.

`source_frame_sizes` describes observation geometry. Read actual encoded dimensions from the video. `saved_video_size: null` means the writer did no extra resize after recording IPC; it does not claim native camera resolution.

Memory, temperature, engine failure and camera-ring pressure can suspend recording. Queues and caches stay bounded on the 8 GiB Jetson. Telemetry stores bounded system health, run/config IDs and source frame counters. It stores no people, identities, events or pixels. Sampled health is not exact-frame evidence.

## Dashboard boundary

The dashboard reads engine IPC and resolved attendance/recording APIs. Preview is JPEG-encoded once per camera; multiple viewers reuse those bytes. Screen capture runs only on demand. See [Dashboard](../ui/dashboard/dashboard.md) for transport, overlays, reconnect behavior and the desktop wrapper.

Each stream publishes its latest processed capture time and a latched last-person
detection time. The terminal uses outside detections for display sleep/wake;
brief boxes survive slower status polls without another detector or camera read.

Measure delivered preview rate and gaps while the pipeline runs. Loopback clients measure local encoding and socket work, not external network delivery.

## Timing semantics

Dashboard and benchmark elapsed times include waiting. They are not pure CUDA kernel times. Detector timing can include previously queued conversion; pose borrows the prepared tensor. Compare batch sizes and workload before comparing models.

- `batch_cycle_ms`: scheduler wait plus dispatched work.
- `batch_total_ms`: dispatched work through frame-lease release.
- `batch_model_overlap_ms`: CPU/GPU overlap; overlapping stage times cannot be added to total elapsed time.

Use CUDA events or NVIDIA profilers for a kernel-only question. Do not add device-wide synchronization just to make a dashboard number look cleaner. Resource probes, JSON construction and percentiles stay outside the inference loop; slow memory, power, clock and temperature probes are cached.

Full Python GC can pause the engine for about 116–138 ms; the compute harness
records these collections separately, with their trigger stack. Synchronous
camera, tracker and geometry bindings now borrow typed addresses from arrays
held alive through each call, avoiding cyclic NumPy/ctypes owners. The short
allocation diagnostic fell from 78,625 unreachable objects to 165, with zero
remaining pointer cycles. Two full repeats completed all work with zero recorder
drops and about 26.82 FPS/camera in overload, versus the preceding 26.19 control;
this supports work removal, not a sustained 30 FPS or accuracy claim. Full
collections still took about 120 ms. See [buffer ownership evidence](../jetson/receipts/native-buffer-cycle-removal-20261018.json).

Keep the original GC lifecycle. Broad startup-heap freezing reduced pauses below
12 ms but lost about 3% overload throughput in matched tests; see the
[heap-freeze rejection](../jetson/receipts/startup-heap-freeze-rejected-20261018.json).

Keep CUDA's default host-wait scheduling. Forcing primary-context blocking waits
verified the requested mode but left loaded caller/process CPU and throughput
within the observed controls. The [blocking-wait screen](../jetson/receipts/cuda-blocking-wait-rejected-20261018.json)
did not earn another context-policy path.

The [October 12 appliance repeat](../jetson/receipts/whole-appliance-optimization-20261012.json) reached about 29.83 / 27.16 / 18.49 FPS per camera in normal / busy / overload in a four-phase 15-second screen. It omits the default enrollment-only, enrollment and recovery phases. Native TrackTrack has removed the earlier Python tracker CPU bottleneck. Remaining limits include detector/pose native waits, Camera A decode and event recording; the [host-wait diagnostic](../jetson/receipts/detector-host-wait-detail-20261012.json) separates caller CPU, blocking and runnable delay without proving which driver or lock causes all remaining waits. Use current matched evidence to choose work. Do not trade away source geometry, identity behavior, enrollment, recording or client delivery for a faster synthetic rate.

The complete October 8 device reference also separates the remaining plumbing:
median status-window **batch exposure** was about 2.9/6.1/17.0 ms per pair
in normal/busy/overload, versus roughly 0.09 ms for preview submission and
0.08 ms for recording submission. Asynchronous preview overlays and recording
resize/IPC do not belong in that synchronous submit cost, but recording can
retain native camera leases. Physical camera delivery stayed near 30 FPS while
prepared and processed rates collapsed under load. Improve tracking/recognition
and exposure CPU first; measure lease duration and reader-to-YOLO timing before
any further ring design. The original [multi-lease ring trial](../jetson/receipts/camera-multilease-20261009.json) raised prepared FPS to about 30 in dense phases but hurt busy/overload throughput while Python TrackTrack still dominated CPU, so it was correctly rejected for that runtime. After the accepted native TrackTrack core removed that CPU bottleneck, a bounded five-slot/two-lease design was re-tested and [accepted](../jetson/receipts/camera-multilease-native-20261009.json): the exact-source full workload completed all requested work with zero recording drops; normal/enrollment reached about `30.02/29.77` mean FPS, busy/overload improved from about `22.87/16.64` to `25.27/18.00`, and recovery improved to about `29.36`. Production therefore keeps at most two protected frame leases so one newer frame can prepare while the prior frame is still downstream; do not widen the ring or lease count without new evidence. The benchmark also injects synthetic scenes after
real capture: its `scene_input` stage is benchmark work, not an independent
production decoding cost. Never sum concurrent model stage walls as a batch.

Camera `read_ms` includes sensor wait. Capture process CPU now counts all
native decoder/converter threads and reports the included calling-thread
share per delivered frame. The [camera measurement](../jetson/receipts/camera-total-cpu-20261008.json)
keeps these separate from ring publication and parent resize/pad. A smaller
caller share may only mean work moved to native threads, not saved CPU. The
[matched instrumentation comparison](../jetson/receipts/benchmark-measurement-cost-20261008.json)
found a roughly 2.25 FPS/camera normal-scene tracing cost, while synthetic
texture also changes JPEG encoding demand. Neither permits subtracting CPU
time from raw FPS or bypassing the full loaded workload.

## Validation rules

Use the smallest useful check. Test behavior, buffer release, geometry, retained evidence and service recovery. Broaden checks when a shared interface changes. Ordinary deployment does not require a benchmark score.

A Jetson performance claim needs matching Jetson evidence. [Jetson's compute benchmark](../jetson/jetson.md#compute-benchmark) owns the current reference and measurement rules. The [October 7 repeat](../jetson/receipts/benchmark-repeat-20261007.json) is historical evidence, not the selected runtime baseline. Loaded 30 FPS remains unmet. Report requested and completed work, capture and processed FPS, freshness, memory, power, recording health and measurement limits. Isolated costs cannot be summed and called a complete device workload.

Dashboard hot path measures camera-batch work. Full cycle measures time between
camera dispatches, including fresh-frame waits and bounded recognition/enrollment
work. Background capture, preparation, recording and clients also share device
resources. Hot-path headroom alone is not free CPU/GPU capacity.

Use source-frame model outputs to investigate detection or identity. A screen recording can locate a visible fault but cannot prove detector output. Call a metric recall, false-positive rate or ID-switch rate only when the needed labels exist. Check that historical footage still exists before using an old dataset.
