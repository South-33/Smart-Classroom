# Development

## Local setup

Use Python 3.10 or newer and pnpm:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
.\.venv\Scripts\python.exe -m pip install -e ".[prototype,desktop,test]"
pnpm --dir web install
.\dev.ps1 doctor
```

JetPack needs NVIDIA-compatible PyTorch and ONNX Runtime builds; do not replace
the Jetson environment with the laptop install.

## Everyday commands

```powershell
.\dev.ps1 test
.\dev.ps1 test tests/test_edge_contracts.py -q
.\dev.ps1 desktop
.\dev.ps1 web-build
.\dev.ps1 jetson plan
.\dev.ps1 jetson deploy
.\dev.ps1 jetson deploy -RestartClients
.\dev.ps1 jetson check
.\dev.ps1 jetson desktop logs
.\dev.ps1 jetson health
```

`smartcampus.desktop` is now a compatibility entry point for the lightweight
operator client. It does not run an in-process camera/model pipeline.

## Production boundaries

- `src/smartcampus/edge/engine.py` owns orchestration and recovery.
- `edge/scheduler.py` owns latest-only paired cadence.
- `camera_reader_process.py` and `linux_camera_capture.py` own physical capture;
  `frame_lease.py` transfers a read-only shared-memory slot without a parent
  frame copy.
- `backends/ultralytics_batched.py` owns shared detector inference.
- `edge/recognition.py` owns per-stream identity state.
- `edge/motion.py` owns the optional learned local pose-sequence challenger;
  `edge/passage.py` owns the active camera-plane endpoint detector, timestamped
  two-camera reconciliation, and conservative occupancy state.
- `hosted_enrollment.py` owns the Convex/R2 protocol; `edge/enrollment.py`
  supplies its narrow production adapter.
- `preview_ipc.py` owns raw-frame and atomic-status IPC.
- `edge/operator.py` and `tools/run_kiosk_display.py` are clients only.
- `config.py` owns camera/model leaf validation; `edge/config.py` owns the
  versioned production envelope.

Keep GPU calls on the engine's persistent owner. Do not introduce a second
SCRFD/AdaFace stack for enrollment, a frame-history queue, JPEG preview
round-trips, per-frame logs, or GUI imports in the engine.

The capture ring is intentionally latest-only: the five-slot writer never
waits for inference or preview, reports `ring_no_free_slots` if all slots are
temporarily protected, and drops only an unpublished write. Scheduler teardown
and explicit camera-down transitions must release any unconsumed leased packet
so a startup race cannot pin a reader. Preview keeps a rate-limited copy rather
than holding a camera lease until its worker deadline. Status publication is a
coalescing background task; rolling metric snapshots are refreshed periodically
because telemetry must not sit on the inference thread.

## Configuration

`config.json` is the portable, versioned production schema. The Jetson generator
creates ignored `.codex/jetson_production_config.json` with target-built
TensorRT paths and physical camera profiles. Deploys preserve device-local UVC
controls and explicit exposure calibration values.

The retired experiment schema is accepted only by
`tools/migrate_production_config.py` as a one-time source. Production engine
startup rejects unknown top-level sections and unsupported versions.

Machine-specific SSH information belongs only in ignored
`.codex/jetson.env`, templated by `jetson/env.example`.

## Test policy

Keep unit tests for boundaries whose failure is expensive or subtle:

- config validation;
- scheduler pairing/latest-only behavior;
- shared-memory atomicity;
- identity ranking and immutable registry swaps;
- exposure stale-frame rejection;
- enrollment state transitions;
- control-message validation.

Use fake boundaries only for contracts. Real cameras and CUDA need the separate
Jetson checks and soak monitor. Avoid getter tests, deleted-feature tests, large
UI snapshots, and tests coupled to private implementation structure.

## Web enrollment

`web/` is the authoritative enrollment frontend.

```powershell
pnpm --dir web dev
pnpm --dir web build
```

Browser code uploads curated source images and metadata. Canonical SCRFD/AdaFace
embeddings are computed on the Jetson with the same already-loaded stack used
for live recognition.

## Passage development

For raw detector evaluation, stop the engine and run
`python tools/record_dual_camera.py` on the Jetson operator desktop. The recorder
keeps camera capture independent, bounds both writer queues, records queue
overflow explicitly, and writes per-frame monotonic timestamps plus
`sync.json`. Never force one physical camera to wait for the other.

Serve the repository with `python -m http.server 8080`, then open
`http://localhost:8080/tools/video_labeler.html`. Select `cam_A`, `cam_B`, and
`sync.json` together. The labeler uses exact capture alignment when present and
duration-normalized alignment for legacy takes; exported JSON records the
method.

Replay the raw pair through the exact pose/tracker boundary:

```powershell
python tools/evaluate_raw_passage_recording.py <session> `
  --ground-truth data/evaluation/passage/<take>.json `
  --output output/passage/<take>
```

For a Jetson performance replay that includes the production face path, use
`tools/benchmark_active_full_pipeline.py` with two recorded clips. It measures
the same YOLO pose/tracker, SCRFD/quality gates, shared AdaFace owner, and
matcher order as the engine, but intentionally omits camera decode, preview,
status publication, passage reconciliation, and identity ground truth; those
must be reported separately in a live soak.

The Jetson config generator defaults the runtime detector side to 608. The
validated 640 comparator remains available with
`--detector-max-side 640`; 608 preserved the labelled 4/4 handoff replay while
cutting the production-order median cycle by about 5%. Cross-camera SCRFD
batching is not enabled because the deployed SCRFD ONNX input is fixed
batch-1; changing that requires a new engine plus detection/landmark parity
and long-soak validation. The accepted tuning target is the production 1920x1080
landscape input; portrait liveness replay remains a quality check rather than a
speed claim. The deployed setting also passed the warm 120-second live-stack
soak with stable RSS, no restarts or runtime failures, and unchanged OC3.

The 2026-08-02 resource-flow pass accepted the leased five-slot handoff and
background status publisher after a final 120-second live soak: 57.0 combined
median FPS, 100% paired batching, zero ring exhaustion, zero reader restarts,
23.408 ms initial/final detector p50, -0.746 MiB stable engine RSS growth, and
58.2 C peak temperature with OC3 unchanged. A direct fixed-shape YOLO
host/device-buffer prototype preserved real-frame detections but was slower
end-to-end, so it remains rejected rather than becoming an unverified fast
path.

The follow-up scheduler A/B measured a 1.00 diagnostic ceiling and a 0.98
production margin for 120 seconds each. The accepted 0.98 run reached 58
combined median batches/s (29 per camera), 100% paired batches, zero ring or
reader failures, stable RSS, sub-60 C temperatures, and unchanged OC3. A
face-heavy 570-pair replay found no repeatable end-to-end gain from overlapping
the two SCRFD calls, so that concurrency experiment was removed. AdaFace's
warmed batch-1 through batch-4 CUDA input buffers are reused instead; direct output
comparison was bit-identical. The batch-4 cap was also validated on distinct
face crops and under the live Jetson memory budget.

The active replay harness refuses to run while `smartcampus-engine.service` is
active. This prevents a second model owner from exhausting unified memory and
keeps a failed benchmark from being confused with pipeline performance.

For heavy-scene face-path work, keep the production engine stopped and use the
experimental probes explicitly:

```powershell
python tools/benchmark_adaface_batch_sizes.py <clip> `
  --config .codex/jetson_production_config.json --batch-size 4 `
  --warmup 20 --iterations 300 --output output/adaface-batch-4.json

python tools/compare_pose_face_crop.py <camera-a-clip> <camera-b-clip> `
  --config .codex/jetson_production_config.json `
  --calibration-json <fitted-calibration.json> `
  --pose-max-nose-offset-ratio 0.22 `
  --pose-max-calibration-disagreement-ratio 0.30
```

For identity A/B replay, add `--registry <enrollment-registry.json>
--target-label <label>`. The active benchmark selects the compatible registry
store, records accepted/candidate label counts, and retains a bounded per-track
identity timeline. Run SCRFD and pose-only as separate fresh processes against
the same clips; an accepted target label is a registry decision, not independent
identity ground truth.

For a detector-only, frame-aligned comparison, use
`tools/benchmark_detector_face_paths.py`. It runs YOLO pose once per native
frame, creates one SCRFD candidate batch and one calibrated pose-crop batch
from those exact detections, embeds both batches, and records every match even
when the quality gate rejects the crop. It does not use ByteTrack, temporal
memory, or cross-frame deduplication. The report separates crop availability,
quality-pass coverage, registry-accepted-as-target matches, match/target-score
and margin distributions, path-only detections, rejection reasons, and per-frame
batch sizes. Registry acceptance is still not video ground truth; use separately
annotated target/other material before treating the high-quality registry
outcome as accuracy.

```powershell
python tools/benchmark_detector_face_paths.py <video>... `
  --config .codex/jetson_production_config.json `
  --registry <enrollment-registry.json> --target-label Phanith `
  --sample-fps 0 --calibration-json <fitted-calibration.json> `
  --pose-max-nose-offset-ratio 0.22 `
  --pose-max-calibration-disagreement-ratio 0.30
```

When clips use different camera profiles, pass one calibration stream index per
video with `--calibration-stream-indices 0 1 ...`. With a single enrolled label,
the report's second-identity score and margin are unsupported and remain null;
the report calls its headline `registry_accepted_as_target` outcome rather than
correctness. Ultralytics boxes and pose keypoints are paired by their original
result index before person filtering or batch compaction, and a box/keypoint
count mismatch fails the run. Candidate records also carry a heuristic
face-center containment diagnostic for overlapping-person attribution; it is
not exhaustive, and absence of an ambiguity flag does not prove that the
selected SCRFD face belongs to the source person.

The AdaFace probe runs one batch size per fresh process and compares batched
embeddings with batch-1 references. The pose comparison uses SCRFD as a
diagnostic proxy, reports camera-specific calibration when present, and must
be paired with human landmark labels plus genuine/impostor/liveness outcomes
before the hybrid path can replace the production SCRFD default. The active
replay's `--face-path hybrid` mode remains the offline qualification tool. The
production-capable path is selected only by `recognition.face_path_mode` in the
ignored Jetson production config; keep it at `scrfd` until production-order
A/B, independent identity/liveness labels, and Jetson smoke/soak gates pass.
In `pose_first_hybrid`, the existing pose pre-gate still rejects clearly
unusable views, pose candidates go through the existing quality gate, and
SCRFD fallback is allowed only for pose-crop or quality failure—not for an
identity score or temporal-state retry.

The 2026-08-02 Phanith doorway/liveness A/B found equal registry-accepted
Phanith outcomes on the entry windows and on all ten supplemental positive
clips where either path succeeded. Pose-only retained 94.8% of SCRFD's
registry-accepted frame snapshots and improved median paired throughput by
about 7% across the twelve
supplemental videos. This is sufficient evidence to prefer pose-first for a
doorway entry candidate, but not to delete SCRFD: the calibration is still
SCRFD-derived and the set lacks independent impostor/liveness ground truth.
Keep any fallback narrowly scoped to plausible frontal recovery, and repeat
the A/B after the RGB `-rgb-v1` enrollment rebuild.

The Jetson front door reports each deploy phase duration and can reload the
detached kiosk/operator clients with `jetson deploy -RestartClients`. The normal
health command reports service PIDs, restart counts, resident memory, IPC, and
the operator process; it exits nonzero when an expected service is inactive.

Long runs keep a bounded deterministic timing reservoir (20,000 samples by
default); lower or raise that limit with `--max-retained-samples` when the
percentile sampling tradeoff is understood.

The legacy synthetic Conv1D model failed the first real take and is not part of
the production path. `HandoffTransitionDetector` is the active candidate: it
converts stable starts/ends in per-camera image-plane handoff zones into
evidence, then `PassageReconciler` requires compatible evidence from the
opposite camera. A known person recognized by the inside camera is also added
to the roster as a presence fallback; that fallback does not invent a crossing
event. Synthetic generation remains augmentation only. The current policy is
enabled for the LCD attendance display, with the first real take measuring 4/4
events and zero false events; collect held-out sessions before treating it as a
formal attendance accuracy claim.

## Documentation ownership

- `README.md`: architecture, pipeline, performance, acceptance.
- `camera.md`: physical cameras and exposure.
- `jetson/README.md`: Jetson deployment, hardware, and operations.
- `docs/development.md`: local workflow and ownership.

Update one owner instead of duplicating instructions.

## Repository layout

Keep the tree navigable by separating source, active assets, generated state,
and history:

- `src/smartcampus/` is the production Python package; `src/smartcampus/edge/`
  contains orchestration and IPC clients.
- `tools/` contains generic diagnostics, calibration, evaluation, and soak
  entry points. Jetson deployment and hardware tooling lives under `jetson/`.
  Retired experiments stay in a clearly named domain archive rather than in
  the production package.
- `models/person/` and `models/face/` contain active detector/pose weights and
  active AdaFace checkpoints. `models/archive/` is for retired weights kept for
  reproducible comparisons.
- `data/models/` is reserved for generated/runtime model artifacts such as the
  passage ONNX file; it is not the home for active face or person checkpoints.
- `data/scenes/` and `data/evaluation/` are local fixtures; `data/runtime/` is
  mutable device state. None belongs in a normal source commit or deploy.
- `output/` contains generated reports and `output/archive/` contains old
  runs. Retired tool probes are under `tools/archive/`; do not create a global
  catch-all archive.
- `.codex/` is ignored machine-local state only (SSH facts, generated Jetson
  config, and environment snapshots). Reusable scripts and documentation must
  live in tracked `tools/` or `docs/` so any harness can use them.

The active web enrollment client is `web/`. The former experimental
`student-app/` is no longer in the working tree; Git history is the reference
for that retired prototype, and production code must not depend on it.
