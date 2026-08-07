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

### Research enrollment scan

The temporary continuous-scan experiment is hosted at
`/research-enrollment`. It is intentionally separate from normal enrollment:
Convex uses `researchEnrollmentSessions`, `researchEnrollmentFrames`, and
`researchEnrollmentBenchmarks`; R2 objects use the
`research-enrollment/<session>/` prefix; and the Jetson worker publishes only a
benchmark report. It must never call the production identity replacement or
local registry commit paths.

The browser calibrates a neutral pose, smooths relative yaw/pitch/roll, requires
a short stable hold with hysteresis, and retains only strong pose-diverse frames.
A browser pose label is trusted only when one-face tracking, calibration,
framing, lighting, sharpness, stability, hold, and relative-pose checks all
pass. The Jetson still runs SCRFD and rejects clear pose contradictions, using
a deliberately loose pitch opposition check because phone height and individual
face geometry can bias absolute pitch.

Research processing runs only after a production enrollment poll has no work
and borrows the same persistent low-priority SCRFD/AdaFace owner. Reports record
R2 frame references and embedding digests rather than raw pixels or vectors.
They compare current-seven-plus-centroid, frontal-heavy, even-pose,
highest-quality, moderate-pose, wide-pose, global-centroid, and pose-cluster
centroid candidates. These are enrollment-side diagnostics only; no candidate
may be promoted until it is reviewed and tested against separately captured
real doorway footage.

Deployment and verification remain the standard sequence: deploy Convex only when its production functions/schema changed, build locally, commit and push `main` so the connected GitHub integration performs the Vercel production deployment, then update and verify the Jetson when edge code changed.

```powershell
pnpm --dir web run convex:deploy
pnpm --dir web build
git push origin main
.\dev.ps1 jetson deploy
.\dev.ps1 jetson check
.\dev.ps1 jetson health
```

After a real scan completes, download its benchmark JSON from the research
route. Do not create a synthetic completed session to stand in for user capture.

The engine status exposes the active backend plus any non-empty inactive
backends, so a retained legacy namespace cannot be mistaken for compatible
live identities.

On the Jetson, the hosted puller borrows that persistent embedder through the
engine's one-slot low-priority queue. The engine services at most one
enrollment detect/embed request between live batches, so enrollment does not
create a second model stack, stop the camera owner, or skip live frames. The
inference-admission lock spans the staged enrollment transaction and the
rename/delete controls; a control action may wait for an enrollment commit, but
it cannot be overwritten by an older staged registry. Uploaded JPEG dimensions
are checked before OpenCV allocates a decoded frame (8,192-pixel maximum side
and 20 MP maximum), while corrupt or failed sessions leave the previous local
registry usable.

The upload manifest includes a SHA-256 and byte length for every JPEG. Convex
R2 read-back verification must mark the session `verified` before the worker
can publish a completed enrollment; `retained` metadata from older sessions is
not proof that an object still exists. The original R2 images are the source
of truth for checkpoint swaps, while local/cloud embeddings are derived,
backend-versioned stores. Each new store is built beside the active one and
must carry its checkpoint/color/preprocessing manifest plus source provenance.
Within one backend, a completed full enrollment replaces the label's previous
vector snapshot; the worker never merges old vectors into a new verified session.
Never mix namespaces, copy pixels into diagnostics, or use a missing-media
audit as permission to delete the last working store.

For the physical LCD only, a successful enrollment also writes a bounded,
derived frontal thumbnail beside the local registry. It is atomically replaced
on re-enrollment and best-effort removed on identity deletion; the retained R2
JPEGs remain the source media for future model rebuilds.

Use the migration tool's source audit before a checkpoint change:

```powershell
python jetson/tools/migrate_adaface_webface12m.py --audit-sources
```

The guarded Convex retirement workflow is dry-run-first and refuses the
configured active backend, unverified source media, incomplete label
allowlists, and cleanup unless persisted release evidence proves that the
replacement is active, cold-start smoke-tested, rollback-tested, and past its
retention deadline. `IDENTITY_CLEANUP_ENABLED=true` is still required in the
deployment environment. `purged` source media is not recoverable evidence for
a model replacement; source-image purge is a separate policy and remains
disabled unless explicitly enabled.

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
matcher order as the engine. The tracker -> recognition preparation -> shared
AdaFace batch -> matcher sequence is implemented once in
`src/smartcampus/edge/batch_processing.py`; both the live engine and replay call
that function. The replay intentionally omits camera decode, preview, status
publication, passage reconciliation, and identity ground truth; those must be
reported separately in a live soak.

The live status and replay report also expose a model-batch contract: adapter
name, A/B stream order, tracker rates, production-config digest, adapter and
shared-seam source digests, lifecycle/reset policy, and the explicitly omitted
live edges. Profile traces add a pixel-free input manifest (frame shape,
format, source frame index, timestamp, and input digest). A missing contract,
unexpected adapter, or incompatible stream mapping fails the replay instead of
being treated as performance evidence. This keeps the benchmark as an overlay
on production-owned execution rather than a second implementation.

For a repeatable second-pass bottleneck audit, use
`tools/profile_pipeline_workloads.py` with the workload manifest template in
`tools/profile_workloads.example.json`:

```powershell
python tools/profile_pipeline_workloads.py `
  --manifest tools/profile_workloads.example.json `
  --config .codex/jetson_production_config.json `
  --registry data/runtime/enrollment_registry.json `
  --output-dir output/pipeline_profile `
  --face-paths production `
  --runs-per-workload 1 `
  --warmup-pairs 30 --max-pairs 600
```

The orchestrator runs each workload in a fresh process through the active
benchmark, stops and restores the engine service safely, and writes one
comparison JSON plus per-run JSON, stdout/stderr, and bounded JSONL pair traces.
`--sample-fps 0` means native-rate replay; it intentionally processes every
decoded frame and does not silently turn zero into one frame per second. Each
profile report records YOLO/ByteTrack, recognition, face-path, quality, AdaFace,
matching, replay-read, batch/count, identity-state, CPU-per-core, RSS/swap,
CUDA allocator, GPU/EMC clock, thermal, optional tegrastats, and bounded journal
evidence. Missing platform telemetry is null/unsupported rather than zero.
`production` is the safe default face-path selector: it reads the deployed
production config and maps `scrfd` or `pose_first_hybrid` to the corresponding
runtime path. Use explicit `pose` or `three-point-scrfd` only for an intentional
offline experiment; those are not silently treated as production behavior.
Raw `tegrastats` capture is opt-in with `--tegrastats`: it adds useful device
utilization text but can contend with inference, so compare precise throughput
using the standard profile without it and use the tegrastats run for resource
correlation. The benchmark uses the reversible production performance lease by
default and holds its activity boost to match the service unit; use
`--no-performance-lease` only for an intentional DVFS comparison. AdaFace
initialization also performs one blank SCRFD detector warm-up so a TensorRT
workspace cannot be allocated for the first person after a long quiet period.

The profiler is diagnostic evidence, not a live-stack replacement: replay has
no camera-reader queues, exposure controller, preview serialization, passage
reconciliation, or UI publication. Low-rate resource samples correlate with
slow pairs but do not prove exact per-stage GPU utilization. Keep the replay
trace bounded and compare the same input/config/model/registry hashes. Each
successful report also records the shared `pipeline_execution_contract`, source
hashes, git state, and model/config hashes; a comparison with a missing or
different contract is not evidence for a production decision. Run at least one
easy quiet workload and one hard face-bearing workload; repeat runs when
deciding whether a change is real. A fixed FPS gain is not a minimum bar:
small throughput changes can still be worth keeping when they reduce memory or
tail latency, remove contention, improve determinism/diagnostics, or make the
system safer and easier to maintain, provided quality and stability do not
meaningfully regress and the total benefit outweighs added complexity.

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
